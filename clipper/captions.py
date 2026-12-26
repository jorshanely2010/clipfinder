"""Burned-in captions built from transcript word timings.

Captions are prepared as an ASS file for a single clip: cue times are shifted
to clip-relative time, short chunks of words are shown one at a time, and the
bundled DejaVu Sans Bold font is handed to ffmpeg so rendering also works on
machines without any system fonts.

Lines wrap on the rendered width as well as on a word and character count, so
a larger CAPTION_FONT_SIZE breaks lines sooner instead of running the text off
the side of the frame.

When a transcript only has cue timings (YouTube captions, no speech-to-text),
the cues themselves become the caption lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import RenderFailedError
from .transcript import Transcript

FONT_FILENAME = "DejaVuSans-Bold.ttf"
FONT_PATH = Path(__file__).resolve().parent / "fonts" / FONT_FILENAME

# Defaults; the config mirrors these as CAPTION_* settings.
CAPTION_FONT_SIZE = 58
CAPTION_MARGIN_V = 300  # pixels above the bottom edge, clear of platform UI
MAX_WORDS = 4
MAX_CHARS = 30  # line-length cap at the default words per line
MAX_SECONDS = 3.5
MIN_SECONDS = 0.6
# Pixels free on each side of the frame, matching MarginL/MarginR in the ASS
# style below. Caption lines are wrapped to stay inside this safe width.
CAPTION_SIDE_MARGIN = 80

# How the text is made legible against the video: (BorderStyle, Outline, Shadow).
# "outline" is the default: white bold text with a heavy black edge and a drop shadow.
CAPTION_HIGHLIGHT = "outline"
HIGHLIGHT_STYLES: dict[str, tuple[int, int, int]] = {
    "outline": (1, 4, 2),
    "shadow": (1, 0, 4),
    "box": (3, 3, 0),
    "none": (1, 0, 0),
}

# Advance widths of the bundled DejaVu Sans Bold face, in thousandths of an em,
# for ASCII 32..126 (read from the font's hmtx table). Rendering is
# proportional, so a character count alone cannot say whether a line fits; these
# measure the line instead. Characters outside ASCII use a wide fallback.
_ADVANCE_THOUSANDTHS: tuple[int, ...] = (
    348, 456, 521, 838, 696, 1002, 872, 306, 457, 457, 523, 838, 380, 415,
    380, 365, 696, 696, 696, 696, 696, 696, 696, 696, 696, 696, 400, 400,
    838, 838, 838, 580, 1000, 774, 762, 734, 830, 683, 683, 821, 837, 372,
    372, 775, 637, 995, 837, 850, 733, 850, 770, 720, 682, 812, 774, 1103,
    771, 724, 725, 457, 365, 457, 838, 500, 500, 675, 716, 593, 716, 678,
    435, 716, 712, 343, 343, 665, 343, 1042, 712, 687, 716, 716, 493, 595,
    478, 712, 652, 924, 645, 652, 582, 712, 365, 712, 838,
)
_FALLBACK_ADVANCE = 700


def text_width(text: str, font_size: int) -> float:
    """Approximate rendered width in pixels of one line of caption text."""
    total = 0
    for char in text:
        code = ord(char)
        if 32 <= code <= 126:
            total += _ADVANCE_THOUSANDTHS[code - 32]
        else:
            total += _FALLBACK_ADVANCE
    return total * font_size / 1000


def caption_width_limit(frame_width: int) -> int:
    """Widest caption line that stays inside the frame's side margins."""
    return max(1, frame_width - 2 * CAPTION_SIDE_MARGIN)


@dataclass(slots=True)
class CaptionCue:
    start: float
    end: float
    text: str


def build_cues(
    transcript: Transcript,
    clip_start: float,
    clip_end: float,
    *,
    max_words: int = MAX_WORDS,
    max_chars: int | None = None,
    max_seconds: float = MAX_SECONDS,
    font_size: int = CAPTION_FONT_SIZE,
    frame_width: int = 1080,
) -> list[CaptionCue]:
    """Caption lines for one clip, preferring word timings over cue timings."""
    if not transcript or clip_end <= clip_start:
        return []
    if max_chars is None:
        # Lines wrap on length too, so scale that cap with the configured
        # words per line; the default of 4 still means 30 characters.
        max_chars = MAX_CHARS * max(1, max_words) // MAX_WORDS

    words = [
        (max(start, clip_start), min(end, clip_end), text.strip())
        for start, end, text in transcript.words
        if end > clip_start and start < clip_end and text.strip()
    ]
    if words:
        raw = _group_words(
            words,
            max_words,
            max_chars,
            max_seconds,
            font_size=font_size,
            max_width=caption_width_limit(frame_width),
        )
    else:
        raw = [
            CaptionCue(max(seg.start, clip_start), min(seg.end, clip_end), seg.text)
            for seg in transcript.segments
            if seg.end > clip_start and seg.start < clip_end and seg.text.strip()
        ]
    return _tidy(raw, clip_start, clip_end)


def _group_words(
    words: list[tuple[float, float, str]],
    max_words: int,
    max_chars: int,
    max_seconds: float,
    *,
    font_size: int,
    max_width: float,
) -> list[CaptionCue]:
    """Chunk words into caption lines that fit the frame at this font size."""
    cues: list[CaptionCue] = []
    chunk: list[tuple[float, float, str]] = []

    def flush() -> None:
        if chunk:
            text = " ".join(word[2] for word in chunk)
            cues.append(CaptionCue(chunk[0][0], chunk[-1][1], text))
            chunk.clear()

    for word in words:
        if chunk:
            candidate = " ".join([w[2] for w in chunk] + [word[2]])
            too_long = len(chunk) >= max_words or len(candidate) > max_chars
            # A line that would run past the frame edge starts a new one. A
            # single word too wide for the frame still gets its own line.
            too_wide = len(chunk) and text_width(candidate, font_size) > max_width
            too_slow = word[1] - chunk[0][0] > max_seconds
            if too_long or too_wide or too_slow:
                flush()
        chunk.append(word)
    flush()
    return cues


def _tidy(cues: list[CaptionCue], clip_start: float, clip_end: float) -> list[CaptionCue]:
    cleaned: list[CaptionCue] = []
    for cue in cues:
        text = _clean_text(cue.text)
        if not text:
            continue
        start = max(clip_start, cue.start)
        end = min(clip_end, max(cue.end, start + MIN_SECONDS))
        if end - start < 0.2:
            continue
        cleaned.append(CaptionCue(round(start, 3), round(end, 3), text))

    # libass stacks overlapping events, so never let two cues collide.
    merged: list[CaptionCue] = []
    for cue in cleaned:
        if merged and cue.start < merged[-1].end:
            merged[-1].end = cue.start
            if merged[-1].end - merged[-1].start < 0.2:
                merged.pop()
        merged.append(cue)
    return merged


def _clean_text(text: str) -> str:
    # `{` and `}` start ASS override blocks; keep them as plain characters.
    cleaned = text.replace("{", "(").replace("}", ")")
    return " ".join(cleaned.split())


def write_ass(
    cues: list[CaptionCue],
    destination: Path,
    clip_start: float,
    width: int = 1080,
    height: int = 1920,
    font_size: int = CAPTION_FONT_SIZE,
    margin_v: int = CAPTION_MARGIN_V,
    highlight: str = CAPTION_HIGHLIGHT,
) -> Path:
    """Write a single-clip ASS file with clip-relative timestamps."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: {_style_line(font_size, margin_v, highlight)}\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [
        f"Dialogue: 0,{_ass_timestamp(cue.start - clip_start)},"
        f"{_ass_timestamp(cue.end - clip_start)},Cap,,0,0,0,,{_clean_text(cue.text)}"
        for cue in cues
    ]
    destination = Path(destination)
    destination.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return destination


def _style_line(font_size: int, margin_v: int, highlight: str) -> str:
    """The V4+ style row, with the highlight style chosen by config."""
    border, outline, shadow = HIGHLIGHT_STYLES.get(
        highlight, HIGHLIGHT_STYLES[CAPTION_HIGHLIGHT]
    )
    # A translucent box needs a translucent edge and box colour; the outlined
    # styles keep an opaque black edge over the default translucent shadow.
    edge = "&H80000000" if highlight == "box" else "&H00000000"
    return (
        f"Cap,DejaVu Sans,{font_size},&H00FFFFFF,&H000000FF,{edge},&H80000000,"
        f"-1,0,0,0,100,100,0,0,{border},{outline},{shadow},2,"
        f"{CAPTION_SIDE_MARGIN},{CAPTION_SIDE_MARGIN},{margin_v},1"
    )


def _ass_timestamp(seconds: float) -> str:
    centiseconds = int(round(max(0.0, seconds) * 100))
    hours, centiseconds = divmod(centiseconds, 360_000)
    minutes, centiseconds = divmod(centiseconds, 6_000)
    whole, centiseconds = divmod(centiseconds, 100)
    return f"{hours}:{minutes:02d}:{whole:02d}.{centiseconds:02d}"


def subtitles_filter(ass_path: Path, fonts_dir: Path) -> str:
    """ffmpeg filter that burns the ASS file in, using the bundled font."""
    return f"subtitles={_filter_value(str(ass_path))}:fontsdir={_filter_value(str(fonts_dir))}"


def _filter_value(value: str) -> str:
    # ffmpeg's filtergraph quoting: single quotes keep spaces/commas literal.
    # An apostrophe cannot be escaped reliably, and generated paths never have one.
    if "'" in value or "\n" in value:
        raise RenderFailedError(
            "The caption path contains a character ffmpeg cannot escape.",
            hint="Set TMPDIR to a path without apostrophes and try again.",
        )
    return f"'{value}'"
