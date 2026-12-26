"""FastAPI review UI.

Jobs run in a small thread pool; every state change is persisted to
`data/jobs/<id>/job.json` so a restart does not lose finished work.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from ..config import PLATFORM_CAPS, Config
from ..errors import ClipperError, FileTooLargeError, InvalidLocalFileError, InvalidURLError
from ..ingest import MEDIA_SUFFIXES
from ..models import Job
from ..pipeline import adjust_clip, export_job, run_job
from ..youtube import canonical_url, parse_video_id

STATIC_DIR = Path(__file__).resolve().parent / "static"
JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class AdjustBody(BaseModel):
    start: float
    end: float


class RejectBody(BaseModel):
    rejected: bool = True


class JobStore:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cfg.ensure_dirs()
        self._cache: dict[str, Job] = {}
        self._lock = threading.Lock()

    def job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.match(job_id):
            raise HTTPException(status_code=404, detail="Unknown job")
        return self.cfg.jobs_dir / job_id

    def _job_file(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def new_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def save(self, job: Job) -> None:
        # The job worker and request threads can save the same job at the same
        # time. Serialise saves and give each one its own temp file before it
        # replaces job.json.
        job.touch()
        directory = self.job_dir(job.id)
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._cache[job.id] = job
            data = json.dumps(job.model_dump(), indent=2)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{job.id}.", suffix=".json.tmp", dir=directory
            )
            tmp = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(data)
                tmp.replace(self._job_file(job.id))
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise

    def get(self, job_id: str) -> Job | None:
        if job_id in self._cache:
            return self._cache[job_id]
        path = self._job_file(job_id)
        if not path.exists():
            return None
        try:
            job = Job.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        self._cache[job_id] = job
        return job


def _error_response(exc: ClipperError, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": exc.to_dict()}, status_code=status)


def _copy_limited(source, target: Path, max_bytes: int, name: str, limit_mb: int) -> None:
    """Copy an upload in chunks and stop once it passes max_bytes."""
    written = 0
    try:
        with target.open("wb") as handle:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise FileTooLargeError(name, written / (1024 * 1024), limit_mb)
                handle.write(chunk)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _safe_name(name: str | None) -> str:
    base = Path(name or "upload.mp4").name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "upload.mp4"
    if Path(base).suffix.lower() not in MEDIA_SUFFIXES:
        raise InvalidLocalFileError(
            f"{base} is not a supported video file.",
            hint="Supported: " + ", ".join(sorted(MEDIA_SUFFIXES)),
        )
    return base


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config.load()
    store = JobStore(cfg)
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="clip-job")

    app = FastAPI(title="ClipFinder", docs_url="/api/docs", redoc_url=None)
    app.state.cfg = cfg
    app.state.store = store
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def _worker(job_id: str) -> None:
        job = store.get(job_id)
        if job is None:
            return
        run_job(job, cfg, store.job_dir(job_id), store.save)

    def _load(job_id: str) -> Job:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job")
        return job

    def _require_ready(job: Job) -> None:
        # The worker still owns the clips while the job runs, so changes wait
        # until it is done.
        if job.status != "ready":
            raise HTTPException(
                status_code=409,
                detail=f"The job is {job.status}; wait until it is ready.",
            )

    def _clip(job: Job, clip_id: str):
        for clip in job.clips:
            if clip.id == clip_id:
                return clip
        raise HTTPException(status_code=404, detail="Unknown clip")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    def public_config() -> dict:
        try:
            import faster_whisper  # noqa: F401

            whisper = True
        except ImportError:
            whisper = False
        return {
            "platforms": PLATFORM_CAPS,
            "default_platform": cfg.platform,
            "clips_per_video": cfg.clips_per_video,
            "min_clip_seconds": cfg.min_clip_seconds,
            "max_clip_seconds": cfg.effective_max_seconds,
            "llm_enabled": cfg.llm_enabled,
            "llm_skip": cfg.skip_llm,
            "whisper_available": whisper,
            "burn_captions": cfg.burn_captions,
        }

    @app.post("/api/jobs")
    async def create_job(request: Request) -> dict:
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        # Refuse an oversized body before parsing it into a temp file. The
        # slack covers the form fields and room for one video plus one caption.
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > 2 * max_bytes + 1024 * 1024:
            return _error_response(
                FileTooLargeError("The upload", int(declared) / (1024 * 1024), cfg.max_upload_mb),
                status=413,
            )

        # Accept both multipart (the browser) and urlencoded form posts (curl).
        form = await request.form()
        url = str(form.get("url") or "").strip()

        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile) or not upload.filename:
            upload = None
        captions = form.get("captions")
        if not isinstance(captions, StarletteUploadFile) or not captions.filename:
            captions = None

        if not url and upload is None:
            return _error_response(
                InvalidURLError(
                    "Provide a YouTube link or a video file.",
                    hint="Paste a youtube.com/youtu.be link, or choose a file to upload.",
                )
            )

        for part in (upload, captions):
            if part is not None and part.size is not None and part.size > max_bytes:
                return _error_response(
                    FileTooLargeError(part.filename or "The file", part.size / (1024 * 1024), cfg.max_upload_mb),
                    status=413,
                )

        platform = str(form.get("platform") or cfg.platform).strip().lower()
        if platform not in PLATFORM_CAPS:
            platform = cfg.platform
        try:
            requested = int(str(form.get("clips") or cfg.clips_per_video))
        except (TypeError, ValueError):
            requested = cfg.clips_per_video
        clip_count = min(max(requested, 1), 10)

        job = Job(
            id=store.new_id(),
            platform=platform,
            clips_per_video=clip_count,
            source="youtube" if url else "local",
        )
        job_dir = store.job_dir(job.id)
        job_dir.mkdir(parents=True, exist_ok=True)

        if url:
            try:
                job.source_url = canonical_url(parse_video_id(url))
            except ClipperError as exc:
                return _error_response(exc)
        else:
            try:
                name = _safe_name(upload.filename)
            except ClipperError as exc:
                return _error_response(exc)
            target = job_dir / "input" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                _copy_limited(upload.file, target, max_bytes, name, cfg.max_upload_mb)
            except ClipperError as exc:
                return _error_response(exc, status=413)
            job.filename = name

            if captions is not None:
                suffix = Path(captions.filename).suffix.lower()
                if suffix in {".vtt", ".srt"}:
                    caption_target = target.with_suffix(suffix)
                    caption_name = Path(captions.filename or "captions").name
                    try:
                        _copy_limited(
                            captions.file, caption_target, max_bytes, caption_name, cfg.max_upload_mb
                        )
                    except ClipperError as exc:
                        return _error_response(exc, status=413)
                    job.add_log(f"Sidecar captions attached: {caption_target.name}")

        job.add_log(f"Queued as a {platform} job, {clip_count} clip(s) max")
        store.save(job)
        executor.submit(_worker, job.id)
        return job.model_dump()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        return _load(job_id).model_dump()

    @app.get("/api/jobs/{job_id}/clips/{clip_id}.mp4")
    def get_clip_file(job_id: str, clip_id: str) -> FileResponse:
        job = _load(job_id)
        clip = _clip(job, clip_id)
        if not clip.file:
            raise HTTPException(status_code=404, detail="Clip is not rendered yet")
        path = store.job_dir(job_id) / "clips" / clip.file
        if not path.exists():
            raise HTTPException(status_code=404, detail="Clip file is missing")
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/adjust")
    async def adjust(job_id: str, clip_id: str, body: AdjustBody) -> dict:
        job = _load(job_id)
        _require_ready(job)
        clip = _clip(job, clip_id)
        try:
            await run_in_threadpool(adjust_clip, job, store.job_dir(job_id), clip, body.start, body.end, cfg)
        except ClipperError as exc:
            return _error_response(exc)
        store.save(job)
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/clips/{clip_id}/reject")
    def reject(job_id: str, clip_id: str, body: RejectBody) -> dict:
        job = _load(job_id)
        _require_ready(job)
        clip = _clip(job, clip_id)
        clip.rejected = body.rejected
        job.add_log(f"Clip {clip.index} {'rejected' if body.rejected else 'restored'}")
        store.save(job)
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/export")
    async def export(job_id: str) -> dict:
        job = _load(job_id)
        _require_ready(job)
        try:
            archive = await run_in_threadpool(export_job, job, store.job_dir(job_id))
        except ClipperError as exc:
            return _error_response(exc)
        job.add_log(f"Exported {len(job.accepted_clips)} clip(s) as {archive.name}")
        store.save(job)
        return {"url": f"/api/jobs/{job.id}/export.zip", "filename": archive.name}

    @app.get("/api/jobs/{job_id}/export.zip")
    def download_export(job_id: str) -> FileResponse:
        _load(job_id)
        path = store.job_dir(job_id) / f"{job_id}-clips.zip"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Export the job first")
        return FileResponse(path, media_type="application/zip", filename=f"{job_id}-clips.zip")

    return app


app = create_app()
