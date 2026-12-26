"""Transcript acquisition and parsing.

Order of preference for a transcript:
  1. a sidecar .vtt/.srt next to the media file (also what yt-dlp downloads);
  2. speech-to-text with faster-whisper, if installed.

Both paths return cue-level `Segment`s. Word timings are only available from
speech-to-text; the boundary picker degrades gracefully without them.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .errors import NoTranscriptError

_TS_RE = re.compile(r"(?:(\d{1,3}):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})")
_TAG_RE = re.compile(r"<[^>]+>")
_TIMING_SPLIT_RE = re.compile(r"\s*-->\s*")
_TERMINAL_RE = re.compile(r"[.!?\u2026](?:[\"'\u201d\u2019)\]]*)$")
LAUGHTER_RE = re.compile(
    r"\b(?:ha){2,}h?\b|\bhaha+\b|\blol\b|\blmao\b|\[laughter\]|\[laughs?\]", re.IGNORECASE
)


@dataclass(slots=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class Sentence:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    words: list[tuple[float, float, str]] = field(default_factory=list)
    source: str = "none"

    def __bool__(self) -> bool:
        return bool(self.segments)

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    def text_between(self, start: float, end: float) -> str:
        parts = [
            seg.text
            for seg in self.segments
            if seg.end > start and seg.start < end and seg.text.strip()
        ]
        return " ".join(parts).strip()

    def sentences(self, max_seconds: float = 20.0, max_segments: int = 4) -> list[Sentence]:
        return sentence_spans(self.segments, max_seconds=max_seconds, max_segments=max_segments)


def _parse_timestamp(value: str) -> float | None:
    match = _TS_RE.search(value)
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int(match.group(4).ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _clean_text(raw: str) -> str:
    text = _TAG_RE.sub("", raw)
    text = html.unescape(text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _parse_timed_blocks(text: str) -> list[Segment]:
    """Parse VTT/SRT bodies: blocks of optional cue id, timing line, text."""
    cues: list[Segment] = []
    block: list[str] = []

    def flush() -> None:
        if not block:
            return
        timing_index = next((i for i, line in enumerate(block) if "-->" in line), None)
        if timing_index is not None:
            bounds = _TIMING_SPLIT_RE.split(block[timing_index], maxsplit=1)
            if len(bounds) == 2:
                start = _parse_timestamp(bounds[0])
                # strip cue settings such as "align:start position:0%"
                end = _parse_timestamp(bounds[1])
                if start is not None and end is not None:
                    body = _clean_text(" ".join(block[timing_index + 1 :]))
                    if body and end > start:
                        cues.append(Segment(start, end, body))
        block.clear()

    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.strip() == "":
            flush()
            continue
        if line.strip().upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION", "KIND:", "LANGUAGE:")):
            if line.strip().upper().startswith(("NOTE", "STYLE", "REGION")):
                # those blocks run until the next blank line
                flush()
            continue
        block.append(line)
    flush()
    return _dedupe_cues(cues)


def _dedupe_cues(cues: list[Segment]) -> list[Segment]:
    """Collapse the rolling duplicates YouTube auto-captions emit."""
    out: list[Segment] = []
    for cue in cues:
        if out:
            prev = out[-1]
            if cue.text == prev.text:
                prev.end = max(prev.end, cue.end)
                continue
            if cue.text.startswith(prev.text) and len(cue.text) > len(prev.text):
                prev.text = cue.text
                prev.end = max(prev.end, cue.end)
                continue
            if prev.text.startswith(cue.text) and len(prev.text) > len(cue.text):
                prev.end = max(prev.end, cue.end)
                continue
        out.append(Segment(cue.start, cue.end, cue.text))
    return out


def parse_vtt(text: str) -> list[Segment]:
    return _parse_timed_blocks(text)


def parse_srt(text: str) -> list[Segment]:
    return _parse_timed_blocks(text)


def parse_caption_file(path: Path) -> list[Segment]:
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return _parse_timed_blocks(raw)


def find_caption_files(media_path: Path, extra: Path | None = None) -> list[Path]:
    """Sidecar captions beside the media file, e.g. source.en.vtt."""
    media_path = Path(media_path)
    found: list[Path] = []
    if extra and Path(extra).exists():
        found.append(Path(extra))
    for pattern in (f"{media_path.stem}*.vtt", f"{media_path.stem}*.srt"):
        for candidate in sorted(media_path.parent.glob(pattern)):
            if candidate not in found:
                found.append(candidate)
    return found


def sentence_spans(
    segments: list[Segment], max_seconds: float = 20.0, max_segments: int = 4
) -> list[Sentence]:
    """Group cues into sentence-sized spans ending on terminal punctuation.

    Spans always begin and end on cue edges, so snapping to them can never cut
    inside a caption cue (which is the closest thing captions give us to a
    word boundary).
    """
    spans: list[Sentence] = []
    start: float | None = None
    end = 0.0
    words: list[str] = []

    for seg in segments:
        if not seg.text.strip():
            continue
        if start is None:
            start = seg.start
        words.append(seg.text.strip())
        end = seg.end
        too_long = (end - start) >= max_seconds or len(words) >= max_segments
        if _TERMINAL_RE.search(seg.text.strip()) or too_long:
            spans.append(Sentence(start, end, " ".join(words)))
            start, words = None, []

    if start is not None and words:
        spans.append(Sentence(start, end, " ".join(words)))
    return spans


def save_transcript(transcript: Transcript, path: Path) -> Path:
    """Cache a transcript next to the job so re-cuts can re-burn captions."""
    payload = {
        "source": transcript.source,
        "segments": [[seg.start, seg.end, seg.text] for seg in transcript.segments],
        "words": [[start, end, text] for start, end, text in transcript.words],
    }
    path = Path(path)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def load_transcript_file(path: Path) -> Transcript:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments = [Segment(float(s), float(e), str(t)) for s, e, t in data.get("segments", [])]
    words = [(float(s), float(e), str(t)) for s, e, t in data.get("words", [])]
    return Transcript(segments=segments, words=words, source=str(data.get("source", "cache")))


def load_transcript(media_path: Path, cfg: Config, extra_captions: Path | None = None) -> Transcript:
    for caption_file in find_caption_files(Path(media_path), extra_captions):
        segments = parse_caption_file(caption_file)
        if segments:
            return Transcript(segments=segments, source=f"captions:{caption_file.name}")
    return transcribe_with_whisper(Path(media_path), cfg)


def transcribe_with_whisper(media_path: Path, cfg: Config) -> Transcript:
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise NoTranscriptError(
            "The video has no captions and speech-to-text is not installed.",
            hint='Install the optional fallback with: pip install faster-whisper "av<19"',
        ) from exc

    try:
        model = WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8")
        pieces, _info = model.transcribe(
            str(media_path), word_timestamps=True, vad_filter=True, beam_size=1
        )
        segments: list[Segment] = []
        words: list[tuple[float, float, str]] = []
        for piece in pieces:
            text = (piece.text or "").strip()
            if not text:
                continue
            segments.append(Segment(float(piece.start), float(piece.end), text))
            for word in piece.words or []:
                words.append((float(word.start), float(word.end), word.word))
    except Exception as exc:  # noqa: BLE001 - third-party model errors vary widely
        raise NoTranscriptError(
            f"Speech-to-text failed: {exc}",
            hint="Try a smaller WHISPER_MODEL (e.g. tiny) or run on a video with captions.",
        ) from exc

    if not segments:
        raise NoTranscriptError(
            "Speech-to-text found no speech in this video.",
            hint="Check that the video has audible speech, or try one with captions.",
        )
    return Transcript(segments=segments, words=words, source=f"whisper:{cfg.whisper_model}")
