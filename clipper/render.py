"""ffmpeg helpers: probe, silence detection, vertical render, zip export.

ffmpeg comes from (in order) FFMPEG_PATH / cfg.ffmpeg_path, a system ffmpeg,
or the binary bundled with `imageio-ffmpeg`, so no root install is required.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import imageio_ffmpeg

from .captions import subtitles_filter
from .config import Config
from .errors import RenderFailedError

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


def ffmpeg_exe(cfg: Config | None = None) -> str:
    candidates = []
    if cfg is not None and cfg.ffmpeg_path:
        candidates.append(cfg.ffmpeg_path)
    system = shutil.which("ffmpeg")
    if system:
        candidates.append(system)
    try:
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001 - optional fallback
        pass
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise RenderFailedError(
        "ffmpeg was not found.",
        hint="Install ffmpeg or set FFMPEG_PATH; `pip install imageio-ffmpeg` also provides a binary.",
    )


def _run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RenderFailedError(f"{what} could not start: {exc}") from exc


def probe_duration(path: Path, cfg: Config | None = None) -> float:
    exe = ffmpeg_exe(cfg)
    result = _run([exe, "-hide_banner", "-i", str(path)], "ffmpeg probe")
    match = _DURATION_RE.search(result.stderr or "")
    if not match:
        raise RenderFailedError(
            f"Could not read the duration of {Path(path).name}.",
            hint="The file may be corrupt or not a video.",
        )
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def detect_silences(
    path: Path, cfg: Config | None = None, noise_db: float = -32.0, min_silence: float = 0.35
) -> list[tuple[float, float]]:
    """Silence intervals from ffmpeg's silencedetect filter."""
    exe = ffmpeg_exe(cfg)
    result = _run(
        [
            exe,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_silence}",
            "-f",
            "null",
            "-",
        ],
        "silence detection",
    )
    text = result.stderr or ""
    starts = [float(m) for m in _SILENCE_START_RE.findall(text)]
    ends = [float(m) for m in _SILENCE_END_RE.findall(text)]
    silences: list[tuple[float, float]] = []
    for index, start in enumerate(starts):
        end = ends[index] if index < len(ends) else None
        if end is None:
            continue
        if end > start >= 0:
            silences.append((start, end))
    return silences


def build_video_filter(
    cfg: Config, subtitle_file: Path | None = None, fonts_dir: Path | None = None
) -> str:
    """Video filter chain: fill the 9:16 frame, then optionally burn captions."""
    width, height = cfg.render_width, cfg.render_height
    chain = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps=30"
    )
    if subtitle_file is not None:
        chain += "," + subtitles_filter(
            Path(subtitle_file), Path(fonts_dir) if fonts_dir else Path(subtitle_file).parent
        )
    return chain


def render_vertical_clip(
    source: Path,
    destination: Path,
    start: float,
    end: float,
    cfg: Config,
    subtitle_file: Path | None = None,
    fonts_dir: Path | None = None,
) -> Path:
    """Re-encode [start, end) as a 9:16 H.264/AAC MP4, cropping to fill."""
    if end <= start:
        raise RenderFailedError("The clip has no duration.")
    exe = ffmpeg_exe(cfg)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Render beside the target, then swap it in, so no reader ever sees a
    # half-written clip.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=destination.suffix or ".mp4", dir=destination.parent
    )
    os.close(fd)
    tmp_output = Path(tmp_name)

    cmd = [
        exe,
        "-hide_banner",
        "-nostats",
        "-y",
        "-i",
        str(source),
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{end - start:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        build_video_filter(cfg, subtitle_file, fonts_dir),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(cfg.video_crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(tmp_output),
    ]
    try:
        result = _run(cmd, "ffmpeg render")
        done = result.returncode == 0 and tmp_output.exists() and tmp_output.stat().st_size > 0
        if not done:
            tail = (result.stderr or "").strip().splitlines()[-6:]
            raise RenderFailedError(
                "Rendering the vertical clip failed.",
                hint="ffmpeg said: " + (" | ".join(tail) if tail else "no output"),
            )
        tmp_output.replace(destination)
    except BaseException:
        tmp_output.unlink(missing_ok=True)
        raise
    return destination


def zip_files(items: list[tuple[Path, str]], destination: Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as archive:
        for path, arcname in items:
            if Path(path).exists():
                archive.write(path, arcname)
    return destination
