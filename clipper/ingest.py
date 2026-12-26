"""Source acquisition via yt-dlp (YouTube) or a local file.

yt-dlp is asked for a compact source (<=720p by default), English captions
(manual first, then auto-generated), and the info JSON, which carries the
"most replayed" heatmap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yt_dlp
from yt_dlp.utils import DownloadError

from .config import Config
from .errors import (
    BotCheckError,
    ClipperError,
    DownloadFailedError,
    InvalidLocalFileError,
    InvalidURLError,
    VideoTooShortError,
    VideoUnavailableError,
)
from .render import probe_duration
from .youtube import parse_video_id

MEDIA_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".flv"}
LogFn = Callable[[str], None]


@dataclass(slots=True)
class IngestResult:
    media: Path
    duration: float
    title: str | None = None
    heatmap: list = field(default_factory=list)
    video_id: str | None = None


class _YdlLogger:
    """Route yt-dlp chatter into the job log instead of stdout."""

    def __init__(self, log: LogFn):
        self._log = log

    def debug(self, msg: str) -> None:
        if msg.startswith("[debug]"):
            return

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        if "JavaScript runtime" in msg or "No supported JavaScript" in msg:
            return
        self._log(f"yt-dlp warning: {msg}")

    def error(self, msg: str) -> None:
        self._log(f"yt-dlp error: {msg}")


def classify_download_error(message: str) -> ClipperError:
    """Map a yt-dlp error string onto our user-facing taxonomy."""
    lower = message.lower()
    detail = message.strip().splitlines()[-1][:300] if message.strip() else ""

    if "sign in to confirm" in lower or "not a bot" in lower or "confirm you" in lower:
        return BotCheckError()
    if "private video" in lower or "members-only" in lower or "join this channel" in lower:
        return VideoUnavailableError(
            "That video is private or members-only.",
            hint="Only publicly viewable videos can be clipped.",
        )
    if "age" in lower and ("confirm" in lower or "restrict" in lower):
        return VideoUnavailableError(
            "That video is age-restricted.",
            hint="Sign in with an account that may view it (YT_COOKIES_FILE), or pick another video.",
        )
    if "not available in your country" in lower or "geo" in lower and "block" in lower:
        return VideoUnavailableError(
            "That video is not available in this region.",
            hint="Try a different public video.",
        )
    if any(token in lower for token in ("video unavailable", "has been removed", "does not exist", "no longer available")):
        return VideoUnavailableError()
    if "unsupported url" in lower or "not a valid url" in lower:
        return InvalidURLError()
    return DownloadFailedError(
        "Downloading the video failed.",
        hint=detail or "Check your connection and try again.",
    )


def ingest_youtube(url: str, cfg: Config, workdir: Path, log: LogFn = lambda _m: None) -> IngestResult:
    video_id = parse_video_id(url)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    options: dict = {
        "format": (
            f"bv*[height<={cfg.max_source_height}]+ba/"
            f"b[height<={cfg.max_source_height}]/bv*+ba/b"
        ),
        "merge_output_format": "mkv",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "quiet": True,
        "no_warnings": False,
        "noprogress": True,
        "noplaylist": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        # Explicit English codes only. A wildcard such as "en.*" also matches
        # YouTube's auto-translated tracks (en-de-DE, en-ja, ...), and one
        # rate-limited track (HTTP 429) aborts the whole download.
        "subtitleslangs": ["en", "en-US", "en-GB", "en-orig"],
        "subtitlesformat": "vtt/best",
        "writeinfojson": True,
        "retries": 2,
        "fragment_retries": 2,
        "logger": _YdlLogger(log),
    }
    if cfg.yt_cookies_file:
        options["cookiefile"] = str(cfg.yt_cookies_file)

    log(f"Fetching {video_id} from YouTube")
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    except DownloadError as exc:
        raise classify_download_error(str(exc)) from exc

    media = _find_media(workdir)
    if media is None:
        raise DownloadFailedError(
            "yt-dlp finished but no video file was written.",
            hint="The source may be unavailable; try another video.",
        )

    info = _read_info(workdir)
    duration = float(info.get("duration") or 0.0)
    if duration <= 0:
        duration = probe_duration(media, cfg)
    if duration < cfg.min_clip_seconds:
        raise VideoTooShortError(
            f"The video is only {duration:.1f}s long, shorter than the {cfg.min_clip_seconds:.0f}s minimum clip.",
            hint="Lower MIN_CLIP_SECONDS or pick a longer video.",
        )

    heatmap = info.get("heatmap") if isinstance(info.get("heatmap"), list) else []
    return IngestResult(
        media=media,
        duration=duration,
        title=(info.get("title") or None),
        heatmap=heatmap,
        video_id=video_id,
    )


def ingest_local(path: Path, cfg: Config, log: LogFn = lambda _m: None) -> IngestResult:
    source = Path(path).expanduser()
    if not source.exists() or not source.is_file():
        raise InvalidLocalFileError(
            f"No file at {source}.",
            hint="Check the path, or upload the video through the web UI.",
        )
    if source.suffix.lower() not in MEDIA_SUFFIXES:
        raise InvalidLocalFileError(
            f"{source.name} is not a supported video file.",
            hint="Supported: " + ", ".join(sorted(MEDIA_SUFFIXES)),
        )
    log(f"Reading local file {source.name}")
    duration = probe_duration(source, cfg)
    if duration < cfg.min_clip_seconds:
        raise VideoTooShortError(
            f"The video is only {duration:.1f}s long, shorter than the {cfg.min_clip_seconds:.0f}s minimum clip.",
            hint="Lower MIN_CLIP_SECONDS or pick a longer video.",
        )
    return IngestResult(media=source, duration=duration, title=source.stem)


def _find_media(directory: Path) -> Path | None:
    candidates = [
        p for p in Path(directory).glob("source.*") if p.suffix.lower() in MEDIA_SUFFIXES and p.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def _read_info(directory: Path) -> dict:
    info_files = sorted(Path(directory).glob("source*.info.json"))
    if not info_files:
        return {}
    try:
        return json.loads(info_files[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
