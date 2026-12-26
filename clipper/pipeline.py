"""Job pipeline shared by the CLI and the web app."""

from __future__ import annotations

import math
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .boundaries import boundary_config, choose_boundaries
from .captions import FONT_PATH, build_cues, write_ass
from .config import Config
from .detect import (
    Candidate,
    combine,
    heatmap_candidates,
    heuristic_candidates,
    overlap_fraction,
    parse_heatmap,
    request_candidates,
    select,
)
from .errors import ClipperError, InvalidClipTimesError, NoCandidatesError, RenderFailedError
from .ingest import IngestResult, ingest_local, ingest_youtube
from .models import Clip, Job, JobError
from .render import detect_silences, render_vertical_clip, zip_files
from .transcript import Transcript, load_transcript, load_transcript_file, save_transcript

SaveFn = Callable[[Job], None]


def run_job(job: Job, cfg: Config, job_dir: Path, save: SaveFn) -> Job:
    job_dir = Path(job_dir)
    # Per-job overrides (the UI and CLI can pick a different platform/count).
    cfg = replace(cfg, clips_per_video=job.clips_per_video, platform=job.platform)
    job.status = "running"
    job.add_log(f"Starting job for {job.source_url or job.filename}")
    save(job)

    try:
        result = _ingest(job, cfg, job_dir)
        job.source_duration = round(result.duration, 2)
        job.media_file = str(result.media)
        job.title = result.title
        job.add_log(f"Source ready: {result.duration:.1f}s")
        save(job)

        transcript = load_transcript(result.media, cfg)
        job.transcript_source = transcript.source
        save_transcript(transcript, job_dir / "transcript.json")
        job.add_log(f"Transcript: {transcript.source} ({len(transcript.segments)} cues)")
        save(job)

        candidates = _detect(job, result, transcript, cfg)
        job.add_log(f"Selected {len(candidates)} moment(s)")
        save(job)

        silences = _silences(result.media, cfg, job)
        sentences = transcript.sentences()
        bcfg = boundary_config(cfg)
        clips: list[Clip] = []
        for index, cand in enumerate(candidates, start=1):
            start, end, notes = choose_boundaries(
                cand.start,
                cand.end,
                sentences,
                transcript.words,
                silences,
                bcfg,
                source_duration=result.duration,
            )
            adjusted = _avoid_duplicate(start, end, clips, sentences, bcfg, result.duration)
            if adjusted is None:
                job.add_log(f"Clip {index}: skipped, it would repeat footage already covered")
                continue
            if adjusted != (start, end):
                start, end = adjusted
                notes.append("start moved past an earlier clip to avoid repeated footage")
            if cand.origin == "llm":
                notes.append("from transcript model")
            clip = Clip(
                id=f"clip-{index}",
                index=index,
                start=start,
                end=end,
                score=cand.score,
                rationale=cand.rationale,
                signals=cand.signals,
                notes=notes,
            )
            job.add_log(f"Clip {index}: {start:.2f}s-{end:.2f}s ({clip.duration:.1f}s), score {cand.score:.2f}")
            _render(job, job_dir, clip, result.media, cfg, transcript)
            clips.append(clip)
            job.clips = list(clips)
            save(job)

        rendered = [c for c in clips if c.status == "rendered"]
        if not rendered:
            raise ClipperError(
                "None of the clips could be rendered.",
                hint="Check that ffmpeg works: python -m clipper doctor",
            )
        job.status = "ready"
        job.add_log(f"Done: {len(rendered)} clip(s) ready for review")
        save(job)
        return job

    except ClipperError as exc:
        job.status = "failed"
        job.error = JobError(**exc.to_dict())
        job.add_log(f"Failed: {exc.message}")
        save(job)
        return job
    except Exception as exc:  # noqa: BLE001 - surface, never crash the worker
        job.status = "failed"
        job.error = JobError(code="internal", message=f"Unexpected error: {exc}", hint=None)
        job.add_log(f"Crashed: {exc!r}")
        save(job)
        return job


def _ingest(job: Job, cfg: Config, job_dir: Path) -> IngestResult:
    if job.source == "youtube":
        if not job.source_url:
            raise ClipperError("The job has no YouTube URL.")
        return ingest_youtube(job.source_url, cfg, job_dir, job.add_log)

    if not job.filename:
        raise ClipperError("The job has no input file.")
    local = Path(job.filename)
    if not local.is_absolute():
        local = job_dir / "input" / job.filename
    return ingest_local(local, cfg, job.add_log)


def _detect(job: Job, result: IngestResult, transcript: Transcript, cfg: Config) -> list[Candidate]:
    heat_points = parse_heatmap(result.heatmap)
    job.add_log(f"Heatmap: {len(heat_points)} segment(s)")

    llm_candidates: list[Candidate] = []
    if cfg.skip_llm:
        job.add_log("Skipping transcript model: SKIP_LLM is set; using heatmap + heuristics only")
    elif cfg.llm_enabled:
        try:
            llm_candidates = request_candidates(transcript, cfg)
            job.add_log(f"Transcript model: {len(llm_candidates)} moment(s)")
        except ClipperError as exc:
            job.add_log(f"Skipping transcript model: {exc.message}")
    else:
        job.add_log("No LLM_API_KEY set; using heatmap + heuristics only")

    heat_candidates = heatmap_candidates(heat_points, result.duration, cfg)
    heuristic = heuristic_candidates(transcript, cfg)
    pool = llm_candidates + heat_candidates + heuristic
    if not pool:
        raise NoCandidatesError()

    combined = combine(pool, heat_points, transcript, cfg, llm_candidates)
    chosen = select(combined, cfg)
    if not chosen:
        raise NoCandidatesError()
    return chosen


def _avoid_duplicate(
    start: float,
    end: float,
    existing: list[Clip],
    sentences,
    bcfg,
    duration: float,
) -> tuple[float, float] | None:
    """Move a clip past earlier ones instead of shipping near-identical footage.

    Returns None when there is not enough distinct material left.
    """
    for clip in existing:
        if overlap_fraction(start, end, clip.start, clip.end) <= 0.4:
            continue
        starts = [s.start for s in sentences if s.start >= clip.end - 0.01]
        new_start = min(starts) if starts else clip.end
        if new_start >= end - 1.0:
            return None
        new_end = max(end, new_start + bcfg.min_seconds)
        sentence_ends = [
            s.end for s in sentences if new_end - 0.5 <= s.end <= new_end + bcfg.end_sentence_snap
        ]
        if sentence_ends:
            new_end = min(sentence_ends)
        new_end = min(new_end, duration, new_start + bcfg.max_seconds)
        if new_end - new_start < bcfg.min_seconds - 0.05:
            return None
        start, end = round(new_start, 2), round(new_end, 2)
    return start, end


def _silences(media: Path, cfg: Config, job: Job) -> list[tuple[float, float]]:
    try:
        silences = detect_silences(media, cfg)
        job.add_log(f"Silence detection: {len(silences)} gap(s)")
        return silences
    except ClipperError as exc:  # silence data is a nice-to-have
        job.add_log(f"Silence detection skipped: {exc.message}")
        return []


@contextmanager
def _caption_assets(job: Job, clip: Clip, transcript: Transcript | None, cfg: Config):
    """Prepare (ASS file, font dir) for one clip, or (None, None)."""
    if not cfg.burn_captions:
        yield None, None
        return
    if transcript is None:
        job.add_log(f"Clip {clip.index}: no transcript available to burn in")
        yield None, None
        return
    cues = build_cues(
        transcript,
        clip.start,
        clip.end,
        max_words=cfg.caption_max_words,
        font_size=cfg.caption_font_size,
        frame_width=cfg.render_width,
    )
    if not cues:
        job.add_log(f"Clip {clip.index}: no speech in this window to caption")
        yield None, None
        return
    with tempfile.TemporaryDirectory(prefix="clipper-captions-") as tmp:
        directory = Path(tmp)
        subtitle_file = write_ass(
            cues,
            directory / "captions.ass",
            clip.start,
            width=cfg.render_width,
            height=cfg.render_height,
            font_size=cfg.caption_font_size,
            margin_v=cfg.caption_margin_v,
            highlight=cfg.caption_highlight,
        )
        fonts_dir = directory / "fonts"
        fonts_dir.mkdir()
        shutil.copyfile(FONT_PATH, fonts_dir / FONT_PATH.name)
        job.add_log(f"Clip {clip.index}: burning in {len(cues)} caption cue(s)")
        yield subtitle_file, fonts_dir


def _transcript_for_job(job: Job, job_dir: Path, cfg: Config) -> Transcript | None:
    cache = Path(job_dir) / "transcript.json"
    if cache.exists():
        try:
            return load_transcript_file(cache)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if job.media_file and Path(job.media_file).exists():
        try:
            return load_transcript(Path(job.media_file), cfg)
        except ClipperError:
            return None
    return None


def _render(
    job: Job,
    job_dir: Path,
    clip: Clip,
    source: Path,
    cfg: Config,
    transcript: Transcript | None = None,
) -> None:
    filename = f"clip_{clip.index:02d}.mp4"
    clip.status = "rendering"
    try:
        with _caption_assets(job, clip, transcript, cfg) as (subtitle_file, fonts_dir):
            render_vertical_clip(
                source,
                job_dir / "clips" / filename,
                clip.start,
                clip.end,
                cfg,
                subtitle_file=subtitle_file,
                fonts_dir=fonts_dir,
            )
        clip.status = "rendered"
        clip.file = filename
        clip.error = None
        job.add_log(f"Rendered {filename} ({clip.duration:.1f}s, 9:16)")
    except ClipperError as exc:
        clip.status = "failed"
        clip.error = f"{exc.message} {exc.hint or ''}".strip()
        job.add_log(f"Render failed for clip {clip.index}: {exc.message}")


def adjust_clip(job: Job, job_dir: Path, clip: Clip, start: float, end: float, cfg: Config) -> Job:
    """Re-cut a single clip after a manual trim; renders synchronously."""
    if not job.media_file or not Path(job.media_file).exists():
        raise RenderFailedError(
            "The source video for this job is gone.",
            hint="Run the job again to re-cut it.",
        )
    start = float(start)
    end = float(end)
    if not (math.isfinite(start) and math.isfinite(end)):
        raise InvalidClipTimesError()
    duration = float(job.source_duration or 0.0)
    start = max(0.0, start)
    end = min(end, duration) if duration else end
    if end - start < 1.0:
        raise RenderFailedError("The clip must be at least 1 second long.")
    if cfg.effective_max_seconds and end - start > cfg.effective_max_seconds + 0.01:
        raise RenderFailedError(
            f"Clip is longer than the {cfg.effective_max_seconds:.0f}s cap for {cfg.platform}.",
            hint="Trim it a little, or switch platform.",
        )
    clip.start = round(start, 2)
    clip.end = round(end, 2)
    clip.rejected = False
    transcript = _transcript_for_job(job, job_dir, cfg) if cfg.burn_captions else None
    _render(job, Path(job_dir), clip, Path(job.media_file), cfg, transcript)
    return job


def export_job(job: Job, job_dir: Path) -> Path:
    items = []
    for clip in job.accepted_clips:
        if clip.file:
            path = Path(job_dir) / "clips" / clip.file
            if path.exists():
                items.append((path, f"{job.id}_{path.name}"))
    if not items:
        raise ClipperError(
            "There are no accepted clips to export.",
            hint="Render at least one clip and keep it before exporting.",
        )
    return zip_files(items, Path(job_dir) / f"{job.id}-clips.zip")
