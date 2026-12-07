"""YouTube URL validation.

Accepts the URL shapes people actually paste (watch links, youtu.be, Shorts,
embeds, live links, music.youtube.com, youtube-nocookie) and a bare video ID.
Rejects everything else with a clear error instead of handing junk to yt-dlp.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

from .errors import InvalidURLError

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_BARE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
    "youtu.be",
    "www.youtu.be",
}

_PATH_PREFIXES = {"shorts", "embed", "live", "v", "e"}


def _host_allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    if host in _BARE_HOSTS:
        return True
    # Regional / experiment subdomains such as www.youtube.co.uk are not a thing,
    # but subdomains of youtube.com are (e.g. gaming.youtube.com).
    return host.endswith(".youtube.com") and not host.endswith(".evil-youtube.com")


def parse_video_id(value: str) -> str:
    """Return the 11-character video ID for a YouTube URL or raise InvalidURLError."""
    if value is None:
        raise InvalidURLError()

    raw = str(value).strip().strip("<>\"'")
    if not raw:
        raise InvalidURLError("The link is empty.")

    if VIDEO_ID_RE.match(raw):
        return raw

    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        raise InvalidURLError(f"That link could not be parsed: {exc}") from exc

    if parts.scheme not in {"http", "https"}:
        raise InvalidURLError("Only http(s) links are supported.")
    if not _host_allowed(parts.hostname or ""):
        raise InvalidURLError(
            "Only YouTube links are supported for the URL input.",
            hint="Paste a youtube.com or youtu.be link, or upload a local video file instead.",
        )

    host = (parts.hostname or "").lower()
    segments = [seg for seg in parts.path.split("/") if seg]

    video_id: str | None = None
    if host.endswith("youtu.be"):
        video_id = segments[0] if segments else None
    elif segments:
        if segments[0] == "watch":
            video_id = (parse_qs(parts.query).get("v") or [None])[0]
        elif segments[0] in _PATH_PREFIXES and len(segments) > 1:
            video_id = segments[1]
        elif segments[0] == "playlist":
            raise InvalidURLError(
                "That is a playlist link, not a single video.",
                hint="Open one video and copy its watch link.",
            )

    if not video_id or not VIDEO_ID_RE.match(video_id):
        raise InvalidURLError(
            "That YouTube link does not contain a video ID.",
            hint="Use a link like https://www.youtube.com/watch?v=VIDEO_ID.",
        )
    return video_id


def is_youtube_url(value: str) -> bool:
    try:
        parse_video_id(value)
    except InvalidURLError:
        return False
    return True


def canonical_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"
