"""User-facing error taxonomy.

Every failure a user can plausibly hit maps to one of these, each carrying a
short message plus an actionable hint. The web UI and the CLI render both.
"""

from __future__ import annotations


class ClipperError(Exception):
    """Base class for expected, presentable failures."""

    code = "error"

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "hint": self.hint}


class InvalidURLError(ClipperError):
    code = "invalid_url"

    def __init__(
        self,
        message: str = "That does not look like a YouTube video link.",
        hint: str | None = (
            "Paste a full link such as https://www.youtube.com/watch?v=VIDEO_ID "
            "or https://youtu.be/VIDEO_ID."
        ),
    ):
        super().__init__(message, hint)


class VideoUnavailableError(ClipperError):
    code = "video_unavailable"

    def __init__(
        self,
        message: str = "The video is not available.",
        hint: str | None = (
            "It may be private, removed, region-locked or age-restricted. "
            "Try a different public video."
        ),
    ):
        super().__init__(message, hint)


class BotCheckError(ClipperError):
    code = "bot_check"

    def __init__(
        self,
        message: str = "YouTube asked this machine to prove it is not a bot.",
        hint: str | None = (
            "YouTube blocks many datacenter IPs. Run the clipper from a normal "
            "connection, or point YT_COOKIES_FILE at a cookies.txt exported from "
            "a browser session you are allowed to use."
        ),
    ):
        super().__init__(message, hint)


class DownloadFailedError(ClipperError):
    code = "download_failed"

    def __init__(
        self,
        message: str = "Downloading the video failed.",
        hint: str | None = "Check your connection and try again; the log above the error has details.",
    ):
        super().__init__(message, hint)


class NoTranscriptError(ClipperError):
    code = "no_transcript"

    def __init__(
        self,
        message: str = "No transcript is available for this video.",
        hint: str | None = (
            "The video has no captions and speech-to-text is not installed. "
            'Install it with: pip install faster-whisper "av<19"'
        ),
    ):
        super().__init__(message, hint)


class InvalidLocalFileError(ClipperError):
    code = "invalid_local_file"

    def __init__(
        self,
        message: str = "That local file cannot be used.",
        hint: str | None = "Upload a video file (mp4, mov, mkv, webm) or check the path.",
    ):
        super().__init__(message, hint)


class VideoTooShortError(ClipperError):
    code = "video_too_short"

    def __init__(self, message: str = "The video is too short to clip.", hint: str | None = None):
        super().__init__(message, hint)


class NoCandidatesError(ClipperError):
    code = "no_candidates"

    def __init__(
        self,
        message: str = "No promising moments were found in this video.",
        hint: str | None = (
            "The transcript may be too sparse or non-English. Try a longer video "
            "with English captions."
        ),
    ):
        super().__init__(message, hint)


class FileTooLargeError(ClipperError):
    code = "file_too_large"

    def __init__(self, name: str, size_mb: float, limit_mb: int):
        super().__init__(
            f"{name} is {size_mb:.1f} MB, larger than the {limit_mb} MB upload limit.",
            hint="Pick a smaller file, or raise MAX_UPLOAD_MB and restart the server.",
        )


class InvalidClipTimesError(ClipperError):
    code = "invalid_clip_times"

    def __init__(
        self,
        message: str = "The clip start and end must be real numbers in seconds.",
        hint: str | None = "Enter a start and an end time, for example 12.0 and 30.0.",
    ):
        super().__init__(message, hint)


class RenderFailedError(ClipperError):
    code = "render_failed"

    def __init__(
        self,
        message: str = "Rendering the vertical clip failed.",
        hint: str | None = "Make sure the source file plays and ffmpeg has write access to the data directory.",
    ):
        super().__init__(message, hint)


class LLMError(ClipperError):
    code = "llm_unavailable"

    def __init__(
        self,
        message: str = "The language-model signal is unavailable; continuing without it.",
        hint: str | None = "Check LLM_BASE_URL, LLM_MODEL and LLM_API_KEY, or unset LLM_API_KEY to skip this signal.",
    ):
        super().__init__(message, hint)


class LLMQuotaError(LLMError):
    code = "llm_quota"

    def __init__(
        self,
        message: str = "The language-model endpoint rejected the request (auth or quota).",
        hint: str | None = "Check the API key and billing on your provider, or unset LLM_API_KEY to run heuristics-only.",
    ):
        super().__init__(message, hint)


class ConfigError(ClipperError):
    code = "config_error"

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message, hint)
