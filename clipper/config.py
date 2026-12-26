"""Configuration loaded from the environment (.env is read if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Caption highlight styles; clipper/captions.py renders each one.
CAPTION_HIGHLIGHTS: tuple[str, ...] = ("outline", "shadow", "box", "none")

# Hard per-platform duration caps, in seconds.
PLATFORM_CAPS: dict[str, float] = {"tiktok": 60.0, "reels": 90.0, "shorts": 60.0}

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:  # pragma: no cover - operator error
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Config:
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    # selection
    clips_per_video: int = 3
    min_clip_seconds: float = 12.0
    max_clip_seconds: float = 45.0
    platform: str = "tiktok"
    dedupe_overlap: float = 0.4
    min_spacing_seconds: float = 60.0
    heatmap_weight: float = 0.35
    llm_weight: float = 0.45
    heuristic_weight: float = 0.20

    # ingest
    max_source_height: int = 720
    yt_cookies_file: Path | None = None
    keep_sources: bool = False
    max_upload_mb: int = 2048  # web upload limit for one video or caption file

    # render
    render_width: int = 1080
    render_height: int = 1920
    video_crf: int = 23
    ffmpeg_path: str | None = None

    # captions (defaults must match the constants in clipper/captions.py)
    burn_captions: bool = False
    caption_font_size: int = 58
    caption_margin_v: int = 300
    caption_max_words: int = 4
    caption_highlight: str = "outline"

    # transcript
    whisper_model: str = "tiny"

    # optional LLM
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = 60.0
    skip_llm: bool = False  # SKIP_LLM=1: ignore the key and run without the model

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        if self.platform not in PLATFORM_CAPS:
            self.platform = "tiktok"
        if self.min_clip_seconds > self.max_clip_seconds:
            raise ValueError("MIN_CLIP_SECONDS cannot be larger than MAX_CLIP_SECONDS")
        if self.clips_per_video < 1:
            raise ValueError("CLIPS_PER_VIDEO must be at least 1")
        if self.caption_highlight not in CAPTION_HIGHLIGHTS:
            self.caption_highlight = "outline"
        if self.caption_font_size < 8:
            raise ValueError("CAPTION_FONT_SIZE must be at least 8")
        if self.caption_margin_v < 0:
            raise ValueError("CAPTION_MARGIN_V cannot be negative")
        if not 1 <= self.caption_max_words <= 10:
            raise ValueError("CAPTION_MAX_WORDS must be between 1 and 10")
        if self.max_upload_mb < 1:
            raise ValueError("MAX_UPLOAD_MB must be at least 1")

    @property
    def llm_enabled(self) -> bool:
        """A key is set and SKIP_LLM has not turned the model off."""
        return bool(self.llm_api_key) and not self.skip_llm

    @property
    def effective_max_seconds(self) -> float:
        """Configured clip cap, clamped to the platform's hard limit."""
        return min(self.max_clip_seconds, PLATFORM_CAPS[self.platform])

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def ensure_dirs(self) -> None:
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Config":
        """Read config from `.env` (optional) and the process environment."""
        env_path = env_file or (PROJECT_ROOT / ".env")
        if env_path and Path(env_path).exists():
            load_dotenv(dotenv_path=env_path, override=False)

        data_dir = os.getenv("DATA_DIR") or str(PROJECT_ROOT / "data")
        data_path = Path(data_dir)
        if not data_path.is_absolute():
            data_path = PROJECT_ROOT / data_path

        cookies = os.getenv("YT_COOKIES_FILE") or None
        if cookies:
            cookies_path: Path | None = Path(cookies).expanduser()
            if not cookies_path.is_absolute():
                cookies_path = PROJECT_ROOT / cookies_path
        else:
            cookies_path = None

        cfg = cls(
            data_dir=data_path,
            clips_per_video=_env_int("CLIPS_PER_VIDEO", 3),
            min_clip_seconds=_env_float("MIN_CLIP_SECONDS", 12.0),
            max_clip_seconds=_env_float("MAX_CLIP_SECONDS", 45.0),
            platform=os.getenv("PLATFORM", "tiktok").strip().lower(),
            heatmap_weight=_env_float("HEATMAP_WEIGHT", 0.35),
            llm_weight=_env_float("LLM_WEIGHT", 0.45),
            heuristic_weight=_env_float("HEURISTIC_WEIGHT", 0.20),
            max_source_height=_env_int("MAX_SOURCE_HEIGHT", 720),
            yt_cookies_file=cookies_path,
            keep_sources=_env_bool("KEEP_SOURCES", False),
            max_upload_mb=_env_int("MAX_UPLOAD_MB", 2048),
            render_width=_env_int("RENDER_WIDTH", 1080),
            render_height=_env_int("RENDER_HEIGHT", 1920),
            video_crf=_env_int("VIDEO_CRF", 23),
            burn_captions=_env_bool("BURN_CAPTIONS", False),
            caption_font_size=_env_int("CAPTION_FONT_SIZE", 58),
            caption_margin_v=_env_int("CAPTION_MARGIN_V", 300),
            caption_max_words=_env_int("CAPTION_MAX_WORDS", 4),
            caption_highlight=os.getenv("CAPTION_HIGHLIGHT", "outline").strip().lower(),
            ffmpeg_path=os.getenv("FFMPEG_PATH") or None,
            whisper_model=os.getenv("WHISPER_MODEL", "tiny"),
            llm_api_key=os.getenv("LLM_API_KEY") or None,
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            llm_timeout=_env_float("LLM_TIMEOUT", 60.0),
            skip_llm=_env_bool("SKIP_LLM", False),
        )
        cfg.ensure_dirs()
        return cfg
