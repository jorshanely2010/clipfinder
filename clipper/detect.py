"""Moment detection.

Three independent signals are blended into one score per candidate moment:

* ``heatmap``        - YouTube's "most replayed" curve (0..1 per segment);
* ``transcript_llm`` - an OpenAI-compatible chat model reading the transcript;
* ``heuristics``     - deterministic features: laughter, exclamations,
                       intensity words and speech density.

Missing signals are dropped and the remaining weights renormalised, so the
clipper works with no API key and with videos that have no heatmap.
"""

from __future__ import annotations

import json
import math
import re
import string
from dataclasses import dataclass, field

import httpx

from .config import Config
from .errors import LLMError, LLMQuotaError
from .transcript import LAUGHTER_RE, Transcript

HeatPoint = tuple[float, float, float]

INTENSITY_WORDS = {
    "insane", "crazy", "unbelievable", "incredible", "shocking", "wild",
    "never", "always", "literally", "actually", "secret", "nobody",
    "everyone", "worst", "best", "huge", "massive", "broke", "died",
    "killed", "won", "lost", "truth", "wrong", "free", "money",
}

_TRANSCRIPT_BUDGET = 14_000  # characters sent to the model


@dataclass(slots=True)
class Candidate:
    start: float
    end: float
    score: float = 0.0
    rationale: str = ""
    signals: dict[str, float | None] = field(default_factory=dict)
    origin: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


# --------------------------------------------------------------------------- #
# heatmap
# --------------------------------------------------------------------------- #
def parse_heatmap(raw: object) -> list[HeatPoint]:
    """Normalise yt-dlp's heatmap (list of {start_time,end_time,value}) to 0..1."""
    if not isinstance(raw, list):
        return []
    points: list[HeatPoint] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item["start_time"])
            end = float(item["end_time"])
            value = float(item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        points.append((start, end, value))
    if not points:
        return []
    peak = max(p[2] for p in points)
    if peak > 1.0:
        points = [(s, e, v / peak) for s, e, v in points]
    return sorted(points)


def mean_heat(points: list[HeatPoint], start: float, end: float) -> float | None:
    weights = []
    for p_start, p_end, value in points:
        overlap = min(p_end, end) - max(p_start, start)
        if overlap > 0:
            weights.append((overlap, value))
    total = sum(w for w, _ in weights)
    if total <= 0:
        return None
    return sum(w * v for w, v in weights) / total


def heatmap_candidates(
    points: list[HeatPoint], duration: float, cfg: Config, top_n: int = 5, window: float | None = None
) -> list[Candidate]:
    if not points or duration <= 0:
        return []
    win = window or min(cfg.effective_max_seconds, max(cfg.min_clip_seconds, 22.0))
    ranked = sorted(points, key=lambda p: p[2], reverse=True)
    picked: list[Candidate] = []
    for start, end, value in ranked:
        if value <= 0:
            continue
        centre = (start + end) / 2
        if any(abs(centre - (c.start + c.end) / 2) < win * 0.8 for c in picked):
            continue
        s = max(0.0, min(centre - win / 2, duration - win))
        e = min(duration, s + win)
        if e - s < cfg.min_clip_seconds and duration >= cfg.min_clip_seconds:
            continue
        picked.append(
            Candidate(
                start=round(s, 2),
                end=round(e, 2),
                signals={"heatmap": round(value, 3)},
                origin="heatmap",
            )
        )
        if len(picked) >= top_n:
            break
    return picked


# --------------------------------------------------------------------------- #
# heuristics
# --------------------------------------------------------------------------- #
def heuristic_score(text: str, duration: float) -> float:
    """Deterministic 0..1 score for how "clipable" a passage sounds."""
    if not text.strip() or duration <= 0:
        return 0.0
    stripped = [w.strip(string.punctuation).lower() for w in text.split()]
    words = [w for w in stripped if w]
    if not words:
        return 0.0

    laughter = len(LAUGHTER_RE.findall(text))
    exclamations = min(text.count("!"), 3)
    questions = min(text.count("?"), 2)
    intensity = min(sum(1 for w in words if w in INTENSITY_WORDS), 3)
    rate = len(words) / duration
    density = min(max((rate - 1.5) / 2.5, 0.0), 1.0)

    score = (
        0.04
        + min(laughter, 2) * 0.30
        + exclamations * 0.08
        + questions * 0.04
        + intensity * 0.10
        + density * 0.15
    )
    return round(min(score, 0.98), 3)


def heuristic_candidates(
    transcript: Transcript, cfg: Config, top_n: int = 6, window: float | None = None
) -> list[Candidate]:
    if not transcript:
        return []
    duration = transcript.duration
    win = window or min(cfg.effective_max_seconds, max(cfg.min_clip_seconds, 22.0))
    if duration <= win:
        starts = [0.0]
    else:
        # Three-quarter steps keep adjacent windows below the de-dupe overlap
        # threshold, so short videos still offer enough distinct candidates.
        step = max(2.0, win * 0.75)
        starts = [i * step for i in range(int((duration - win) / step) + 1)]
        starts.append(max(0.0, duration - win))

    scored: list[Candidate] = []
    for start in starts:
        end = min(start + win, duration)
        text = transcript.text_between(start, end)
        if len(text.split()) < 5:
            continue
        value = heuristic_score(text, end - start)
        scored.append(Candidate(start=round(start, 2), end=round(end, 2), score=value, origin="heuristics"))
    scored.sort(key=lambda c: c.score, reverse=True)

    picked: list[Candidate] = []
    for cand in scored:
        if any(overlap_fraction(cand.start, cand.end, c.start, c.end) > 0.3 for c in picked):
            continue
        cand.rationale = _describe_heuristics(transcript.text_between(cand.start, cand.end))
        picked.append(cand)
        if len(picked) >= top_n:
            break
    return picked


def _describe_heuristics(text: str) -> str:
    bits: list[str] = []
    if LAUGHTER_RE.search(text):
        bits.append("Audible laughter and a light beat")
    if text.count("!") >= 2:
        bits.append("High-energy delivery")
    if "?" in text:
        bits.append("Built around a question")
    if any(w.strip(string.punctuation).lower() in INTENSITY_WORDS for w in text.split()):
        bits.append("Punchy, emphatic wording")
    return "; ".join(bits) or "Dense speech with clear sentence breaks"


# --------------------------------------------------------------------------- #
# LLM signal
# --------------------------------------------------------------------------- #
def build_prompt(transcript: Transcript, cfg: Config) -> list[dict]:
    max_s = int(round(cfg.effective_max_seconds))
    min_s = int(round(cfg.min_clip_seconds))
    system = (
        "You are an editor for short vertical videos (TikTok, Reels, Shorts). "
        "You receive a timestamped transcript and pick the moments most likely to perform: "
        "strong hooks, punchlines, laughter, emotional peaks, surprising claims, quotable lines. "
        "Each clip must make sense on its own, start at the beginning of a thought and end after the payoff. "
        f"Return at most {cfg.clips_per_video} moments, each between {min_s} and {max_s} seconds long. "
        'Answer with JSON only, shaped like: {"moments": [{"start": 12.5, "end": 34.0, '
        '"score": 0.87, "rationale": "one short sentence"}]}'
    )
    segments = transcript.segments
    total_chars = sum(len(s.text) for s in segments)
    stride = max(1, math.ceil(total_chars / _TRANSCRIPT_BUDGET))
    lines = [
        f"{seg.start:.2f}-{seg.end:.2f}: {seg.text}"
        for i, seg in enumerate(segments)
        if i % stride == 0
    ]
    user = (
        f"Video duration: {transcript.duration:.1f} seconds.\n"
        "Transcript (start-end: text):\n" + "\n".join(lines)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_llm_candidates(raw: str, cfg: Config) -> list[Candidate]:
    payload = _loads_jsonish(raw)
    if isinstance(payload, dict):
        if "start" in payload and "end" in payload:  # a single bare moment
            items: object = [payload]
        else:
            items = []
            for key in ("moments", "clips", "results", "highlights"):
                if isinstance(payload.get(key), list):
                    items = payload[key]
                    break
    else:
        items = payload
    if not isinstance(items, list):
        raise LLMError("The model did not return a list of moments.")

    out: list[Candidate] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start"))
            end = float(item.get("end"))
        except (TypeError, ValueError):
            continue
        if start < 0 or end <= start:
            continue
        try:
            score = float(item.get("score", 0.6))
        except (TypeError, ValueError):
            score = 0.6
        score = min(max(score, 0.0), 1.0)
        if end - start > cfg.effective_max_seconds:
            end = start + cfg.effective_max_seconds
        elif end - start < cfg.min_clip_seconds:
            end = start + cfg.min_clip_seconds
        rationale = str(item.get("rationale") or "").strip()[:280]
        out.append(
            Candidate(
                start=round(start, 2),
                end=round(end, 2),
                score=round(score, 3),
                rationale=rationale,
                signals={"transcript_llm": round(score, 3)},
                origin="llm",
            )
        )
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def _loads_jsonish(text: str) -> object:
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    # Start at the first JSON opener in the text: for a bare list that is '[',
    # not the '{' of its first element.
    indices = [text.find(opener) for opener in ("{", "[")]
    indices = [index for index in indices if index >= 0]
    if not indices:
        raise LLMError("The model response did not contain JSON.")
    body = text[min(indices) :]
    for end in range(len(body), 0, -1):
        if body[end - 1] not in "}]":
            continue
        try:
            return json.loads(body[:end])
        except json.JSONDecodeError:
            continue
    raise LLMError("The model response did not contain JSON.")


def request_candidates(transcript: Transcript, cfg: Config) -> list[Candidate]:
    """Ask an OpenAI-compatible chat endpoint for candidate moments."""
    if not cfg.llm_enabled:
        return []
    url = f"{cfg.llm_base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {cfg.llm_api_key}", "Content-Type": "application/json"}
    payload = {
        "model": cfg.llm_model,
        "messages": build_prompt(transcript, cfg),
        "temperature": 0.2,
    }
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=cfg.llm_timeout)
    except httpx.HTTPError as exc:
        raise LLMError(f"Could not reach the LLM endpoint: {exc}") from exc

    if response.status_code in (401, 403, 429):
        raise LLMQuotaError()
    if response.status_code >= 400:
        raise LLMError(f"LLM endpoint returned HTTP {response.status_code}: {response.text[:300]}")

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError("The LLM endpoint returned an unexpected response shape.") from exc
    return parse_llm_candidates(content, cfg)


# --------------------------------------------------------------------------- #
# blending / selection
# --------------------------------------------------------------------------- #
def blend(signals: dict[str, float | None], weights: dict[str, float]) -> float:
    """Weighted mean over the signals that are present (renormalised)."""
    numerator = 0.0
    denominator = 0.0
    for name, weight in weights.items():
        value = signals.get(name)
        if value is None or weight <= 0:
            continue
        numerator += weight * min(max(value, 0.0), 1.0)
        denominator += weight
    if denominator == 0:
        return 0.0
    return round(min(max(numerator / denominator, 0.0), 1.0), 4)


def overlap_fraction(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    shortest = min(a_end - a_start, b_end - b_start)
    if shortest <= 0:
        return 0.0
    return intersection / shortest


def llm_at(llm_candidates: list[Candidate], start: float, end: float) -> float | None:
    best: float | None = None
    for cand in llm_candidates:
        overlap = overlap_fraction(start, end, cand.start, cand.end)
        if overlap <= 0:
            continue
        weight = min(overlap, 1.0)
        best = max(best or 0.0, cand.score * weight)
    return best


def combine(
    candidates: list[Candidate],
    heat: list[HeatPoint],
    transcript: Transcript,
    cfg: Config,
    llm_candidates: list[Candidate] | None = None,
) -> list[Candidate]:
    """Attach heatmap / LLM / heuristic signals and blend them into one score."""
    weights = {
        "heatmap": cfg.heatmap_weight,
        "transcript_llm": cfg.llm_weight,
        "heuristics": cfg.heuristic_weight,
    }
    llm_candidates = llm_candidates or []
    out: list[Candidate] = []

    for cand in candidates:
        start, end = cand.start, cand.end
        text = transcript.text_between(start, end) if transcript else ""
        signals: dict[str, float | None] = {
            "heatmap": _round_or_none(mean_heat(heat, start, end)),
            "transcript_llm": _round_or_none(llm_at(llm_candidates, start, end)),
            "heuristics": _round_or_none(heuristic_score(text, end - start)) if text else None,
        }
        # A candidate born from the model keeps its own score even if the
        # overlap maths discounted it.
        if cand.origin == "llm" and signals["transcript_llm"] is None:
            signals["transcript_llm"] = cand.signals.get("transcript_llm")

        blended = blend(signals, weights)
        rationale = cand.rationale.strip() or _auto_rationale(signals)
        out.append(
            Candidate(
                start=round(start, 2),
                end=round(end, 2),
                score=blended,
                rationale=rationale[:280],
                signals=signals,
                origin=cand.origin,
            )
        )
    return out


def _round_or_none(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def _auto_rationale(signals: dict[str, float | None]) -> str:
    bits: list[str] = []
    heat = signals.get("heatmap")
    if heat is not None and heat >= 0.5:
        bits.append("sits on a most-replayed peak")
    llm = signals.get("transcript_llm")
    if llm is not None and llm >= 0.5:
        bits.append("reads as a self-contained hook")
    heur = signals.get("heuristics")
    if heur is not None and heur >= 0.4:
        bits.append("high-energy delivery")
    return "; ".join(bits[:2]) or "blended signal placement"


def dedupe(candidates: list[Candidate], overlap_threshold: float = 0.4) -> list[Candidate]:
    kept: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: c.score, reverse=True):
        if any(
            overlap_fraction(cand.start, cand.end, other.start, other.end) > overlap_threshold
            for other in kept
        ):
            continue
        kept.append(cand)
    return kept


def select(candidates: list[Candidate], cfg: Config) -> list[Candidate]:
    """Best N, deduped, with 1-per-minute spacing relaxed only if needed."""
    pool = dedupe([c for c in candidates if c.duration > 0], cfg.dedupe_overlap)
    for spacing in (cfg.min_spacing_seconds, cfg.min_spacing_seconds / 2, 0.0):
        chosen: list[Candidate] = []
        for cand in pool:
            if spacing and any(abs(cand.start - c.start) < spacing for c in chosen):
                continue
            chosen.append(cand)
            if len(chosen) >= cfg.clips_per_video:
                break
        if len(chosen) >= cfg.clips_per_video or spacing == 0.0:
            return chosen[: cfg.clips_per_video]
    return []
