"""Command line interface.

    python -m clipper clip <youtube-url-or-file> [--clips 3] [--platform tiktok]
    python -m clipper serve [--host 127.0.0.1] [--port 8800]
    python -m clipper doctor [--check-url URL]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from .config import PLATFORM_CAPS, Config
from .errors import ClipperError
from .models import Job
from .pipeline import run_job
from .youtube import parse_video_id


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clipper", description="Turn a YouTube video into vertical highlight clips.")
    sub = parser.add_subparsers(dest="command", required=True)

    clip = sub.add_parser("clip", help="process one video")
    clip.add_argument("source", help="YouTube URL/ID or a path to a local video file")
    clip.add_argument("--clips", type=int, default=None, help="maximum clips to produce (default 3)")
    clip.add_argument("--platform", choices=sorted(PLATFORM_CAPS), default=None, help="duration cap profile")
    clip.add_argument("--out", type=Path, default=None, help="copy finished clips into this directory")
    clip.add_argument("--captions", action="store_true", help="burn the transcript into the clips as captions")
    clip.add_argument("--keep-sources", action="store_true", help="keep the downloaded source video in the job directory")
    clip.add_argument("--json", action="store_true", help="print the job as JSON (no progress output)")

    serve = sub.add_parser("serve", help="run the review web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8800)

    doctor = sub.add_parser("doctor", help="check the local toolchain")
    doctor.add_argument("--check-url", default=None, help="also test yt-dlp against this YouTube URL")
    return parser


def _print_job(job: Job, job_dir: Path) -> None:
    print()
    if job.status == "failed" and job.error:
        print(f"FAILED: {job.error.message}", file=sys.stderr)
        if job.error.hint:
            print(f"  hint: {job.error.hint}", file=sys.stderr)
        return
    print(f"Job {job.id}: {job.status}")
    if job.title:
        print(f"  source: {job.title}")
    print(f"  transcript: {job.transcript_source or 'n/a'}")
    print(f"  clips from {job.source_url or job.filename}:\n")
    for clip in job.clips:
        signals = ", ".join(
            f"{name}={value:.2f}" for name, value in clip.signals.items() if value is not None
        )
        print(f"  [{clip.index}] {clip.start:7.2f}s → {clip.end:7.2f}s  ({clip.duration:5.1f}s)  score {clip.score:.2f}")
        print(f"      {clip.rationale}")
        if signals:
            print(f"      signals: {signals}")
        if clip.status == "rendered" and clip.file:
            print(f"      file: {job_dir / 'clips' / clip.file}")
        elif clip.error:
            print(f"      failed: {clip.error}")
        print()


def cmd_clip(args) -> int:
    cfg = Config.load()
    if args.platform:
        cfg.platform = args.platform
    if args.clips:
        cfg.clips_per_video = max(1, min(args.clips, 10))
    cfg.keep_sources = cfg.keep_sources or args.keep_sources
    cfg.burn_captions = cfg.burn_captions or args.captions

    source = args.source.strip()
    job_id = uuid.uuid4().hex[:12]
    job_dir = cfg.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    job = Job(id=job_id, platform=cfg.platform, clips_per_video=cfg.clips_per_video)
    local_path = Path(source).expanduser()
    if local_path.exists():
        job.source = "local"
        job.filename = str(local_path.resolve())
        job.title = local_path.stem
    else:
        job.source = "youtube"
        try:
            video_id = parse_video_id(source)
        except ClipperError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.hint:
                print(f"hint: {exc.hint}", file=sys.stderr)
            return 2
        job.source_url = f"https://www.youtube.com/watch?v={video_id}"

    printed = [0]

    def save(current: Job) -> None:
        (job_dir / "job.json").write_text(json.dumps(current.model_dump(), indent=2), encoding="utf-8")
        if args.json:
            return
        for line in current.log[printed[0] :]:
            print(line, file=sys.stderr)
        printed[0] = len(current.log)

    run_job(job, cfg, job_dir, save)

    if args.json:
        print(json.dumps(job.model_dump(), indent=2))
    else:
        _print_job(job, job_dir)

    if job.status != "ready":
        return 1

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for clip in job.clips:
            if clip.status == "rendered" and clip.file:
                shutil.copy2(job_dir / "clips" / clip.file, args.out / f"{job.id}-{clip.file}")
        print(f"Copied clips to {args.out}")

    if job.source == "youtube" and not cfg.keep_sources and job.media_file:
        media = Path(job.media_file)
        if media.exists():
            media.unlink()
            print("Removed the downloaded source (--keep-sources to keep it).", file=sys.stderr)
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .web.app import create_app

    cfg = Config.load()
    app = create_app(cfg)
    print(f"ClipFinder UI on http://{args.host}:{args.port}  (data: {cfg.data_dir})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_doctor(args) -> int:
    from . import __version__
    from .render import ffmpeg_exe

    cfg = Config.load()
    print(f"clipper {__version__}")
    print(f"python  {sys.version.split()[0]}")
    print(f"data    {cfg.data_dir}")

    try:
        exe = ffmpeg_exe(cfg)
        version = subprocess.run([exe, "-version"], capture_output=True, text=True, check=False)
        first = (version.stdout or version.stderr).splitlines()[0] if version.stdout or version.stderr else "?"
        print(f"ffmpeg  ok: {first} ({exe})")
    except ClipperError as exc:
        print(f"ffmpeg  MISSING: {exc.message} {exc.hint or ''}")

    try:
        import yt_dlp

        print(f"yt-dlp  {yt_dlp.version.__version__}")
    except ImportError:
        print("yt-dlp  MISSING: pip install yt-dlp")

    try:
        import faster_whisper  # noqa: F401

        print(f"whisper ok: model {cfg.whisper_model}")
    except ImportError:
        print('whisper not installed (optional): pip install faster-whisper "av<19"')

    if cfg.skip_llm:
        print("llm     skipped (SKIP_LLM is set; any key is ignored)")
    else:
        print(f"llm     {'configured (' + cfg.llm_model + ')' if cfg.llm_enabled else 'off (no LLM_API_KEY)'}")
    print(f"caps    platform={cfg.platform} clip window={cfg.min_clip_seconds:.0f}-{cfg.effective_max_seconds:.0f}s")
    if cfg.yt_cookies_file:
        print(f"cookies {'found' if Path(cfg.yt_cookies_file).exists() else 'MISSING'}: {cfg.yt_cookies_file}")

    if args.check_url:
        import yt_dlp
        from yt_dlp.utils import DownloadError

        from .ingest import classify_download_error

        try:
            video_id = parse_video_id(args.check_url)
        except ClipperError as exc:
            print(f"\nurl check: {exc.message}")
            return 2
        options = {"quiet": True, "skip_download": True, "noplaylist": True}
        if cfg.yt_cookies_file:
            options["cookiefile"] = str(cfg.yt_cookies_file)
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            print(f"\nurl check ok: {info.get('title')} ({info.get('duration')}s)")
        except DownloadError as exc:
            err = classify_download_error(str(exc))
            print(f"\nurl check failed ({err.code}): {err.message}")
            if err.hint:
                print(f"  hint: {err.hint}")
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "clip":
            return cmd_clip(args)
        if args.command == "serve":
            return cmd_serve(args)
        if args.command == "doctor":
            return cmd_doctor(args)
    except ClipperError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"hint: {exc.hint}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
