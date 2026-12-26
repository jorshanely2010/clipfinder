"""Clip-boundary selection.

A good clip starts where a thought starts and ends after the payoff. Given a
candidate window we:

1. snap the start back to the beginning of the sentence it lands in (bounded),
   falling back to a word start or the end of a silence;
2. snap the end forward to the end of the sentence holding the payoff, adding a
   short tail when the passage contains laughter;
3. enforce the duration window by trimming the front only (never the punchline)
   or, when too short, by extending to the next sentence end.

All snapping targets come from caption/word/silence edges, so a clip never
starts or ends inside a sentence when the source gives us a usable edge.
"""

from __future__ import annotations

from dataclasses import dataclass

from .transcript import LAUGHTER_RE, Sentence


@dataclass(slots=True)
class BoundaryConfig:
    min_seconds: float
    max_seconds: float
    start_sentence_snap: float = 6.0  # how far back to reach for the sentence start
    end_sentence_snap: float = 8.0  # how far forward to reach for the sentence end
    word_snap: float = 1.5
    silence_snap: float = 2.5
    laughter_tail: float = 1.2
    pad: float = 0.15


def _sentence_index(sentences: list[Sentence], t: float) -> int | None:
    if not sentences:
        return None
    for i, sentence in enumerate(sentences):
        if sentence.start <= t <= sentence.end:
            return i
    # Nearest sentence by distance to its span.
    return min(
        range(len(sentences)),
        key=lambda i: min(abs(sentences[i].start - t), abs(sentences[i].end - t)),
    )


def _snap_start_forward(t: float, sentences: list[Sentence], words, limit: float) -> float | None:
    targets = [s.start for s in sentences] + [w[0] for w in words]
    candidates = [x for x in targets if t <= x <= t + limit]
    return min(candidates) if candidates else None


def _snap_start_backward(t: float, sentences: list[Sentence], words, limit: float) -> float | None:
    sentence_targets = [s.start for s in sentences if t - limit <= s.start <= t]
    if sentence_targets:
        return max(sentence_targets)
    word_targets = [w[0] for w in words if t - limit <= w[0] <= t]
    return max(word_targets) if word_targets else None


def _snap_end_forward(t: float, sentences: list[Sentence], words, limit: float) -> float | None:
    sentence_targets = [s.end for s in sentences if t <= s.end <= t + limit]
    if sentence_targets:
        return min(sentence_targets)
    word_targets = [w[1] for w in words if t <= w[1] <= t + limit]
    return min(word_targets) if word_targets else None


def _silence_end_after(t: float, silences, limit: float) -> float | None:
    ends = [end for start, end in silences if t <= end <= t + limit]
    return min(ends) if ends else None


def _silence_start_after(t: float, silences, limit: float) -> float | None:
    starts = [start for start, _end in silences if t <= start <= t + limit]
    return min(starts) if starts else None


def choose_boundaries(
    start: float,
    end: float,
    sentences: list[Sentence],
    words: list[tuple[float, float, str]],
    silences: list[tuple[float, float]],
    cfg: BoundaryConfig,
    source_duration: float | None = None,
) -> tuple[float, float, list[str]]:
    """Return (start, end, notes) snapped to natural edges and length limits."""
    notes: list[str] = []
    if end <= start:
        end = start + cfg.min_seconds
    if source_duration:
        end = min(end, source_duration)

    # 1. Start: prefer the sentence start at or before the candidate.
    index = _sentence_index(sentences, start)
    if index is not None and 0 <= start - sentences[index].start <= cfg.start_sentence_snap:
        start = sentences[index].start
        notes.append("start aligned to sentence")
    else:
        snapped = _snap_start_backward(start, sentences, words, cfg.word_snap)
        if snapped is None:
            snapped = _silence_end_after(start, silences, cfg.silence_snap)
        if snapped is not None:
            start = snapped
            notes.append("start snapped to nearest edge")

    # 2. End: prefer the end of the sentence holding the payoff.
    index = _sentence_index(sentences, end)
    snapped_end = None
    if index is not None:
        sentence = sentences[index]
        if 0 <= sentence.end - end <= cfg.end_sentence_snap:
            snapped_end = sentence.end
            notes.append("end aligned to sentence")
            # laughter/punchline tail: if the payoff sentence laughs, give it
            # room, but never past the start of the next sentence.
            if LAUGHTER_RE.search(sentence.text):
                tail_end = snapped_end + cfg.laughter_tail
                if index + 1 < len(sentences):
                    snapped_end = max(snapped_end, min(tail_end, sentences[index + 1].start))
                else:
                    snapped_end = tail_end
                notes.append("laughter tail added")
    if snapped_end is None:
        snapped_end = _snap_end_forward(end, sentences, words, cfg.word_snap)
        snapped_end = snapped_end or _silence_start_after(end, silences, cfg.silence_snap)
        if snapped_end is not None:
            notes.append("end snapped to nearest edge")
        else:
            snapped_end = end
    end = snapped_end

    # Padding after the last word, but never past the source.
    if cfg.pad > 0:
        end += cfg.pad
    if source_duration:
        end = min(end, source_duration)

    # 3. Duration window: trim from the front only.
    if end - start > cfg.max_seconds:
        target = end - cfg.max_seconds
        snapped_start = _snap_start_forward(target, sentences, words, max(1.5, cfg.word_snap))
        if snapped_start is not None and cfg.min_seconds <= end - snapped_start <= cfg.max_seconds:
            start = snapped_start
            notes.append("front trimmed to keep sentence start")
        else:
            start = target
            notes.append("front trimmed to fit the length cap")

    # 4. Too short: extend to the next full sentence when possible.
    if end - start < cfg.min_seconds:
        target = start + cfg.min_seconds
        extended = _snap_end_forward(target, sentences, words, cfg.end_sentence_snap)
        extended = extended or _silence_start_after(target, silences, cfg.silence_snap)
        end = max(end, extended or target)
        if source_duration:
            end = min(end, source_duration)
        notes.append("extended to reach minimum length")

    # 5. Hard invariants.
    if end - start > cfg.max_seconds:
        start = max(start, end - cfg.max_seconds)
    if end - start < cfg.min_seconds:
        end = start + cfg.min_seconds
        if source_duration:
            end = min(end, source_duration)
            start = max(0.0, min(start, end - cfg.min_seconds))
    start = max(0.0, start)
    return round(start, 2), round(end, 2), notes


def boundary_config(cfg) -> BoundaryConfig:
    return BoundaryConfig(min_seconds=cfg.min_clip_seconds, max_seconds=cfg.effective_max_seconds)
