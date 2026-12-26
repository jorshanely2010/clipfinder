import json
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import clipper.pipeline as pipeline
import clipper.web.app as webapp
from clipper.config import Config
import clipper.transcript as transcript_module
from clipper.captions import FONT_PATH as captions_font, caption_width_limit, text_width
from clipper.errors import BotCheckError, InvalidLocalFileError, LLMQuotaError, NoTranscriptError
from clipper.ingest import IngestResult, classify_download_error, ingest_local
from clipper.models import Clip, Job
from clipper.pipeline import run_job
from clipper.render import ffmpeg_exe, probe_duration, render_vertical_clip
from clipper.transcript import Segment, Transcript

VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _fake_ingest(tmp_path: Path, duration: float = 60.0) -> IngestResult:
    media = tmp_path / "job" / "source.mp4"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"not a real video")
    return IngestResult(
        media=media,
        duration=duration,
        title="Test source",
        heatmap=[
            {"start_time": 14.0, "end_time": 23.0, "value": 0.95},
            {"start_time": 40.0, "end_time": 50.0, "value": 0.7},
        ],
    )


def _patch_io(monkeypatch, tmp_path, transcript, cfg, renders: list):
    result = _fake_ingest(tmp_path, cfg.max_clip_seconds * 2)
    monkeypatch.setattr(pipeline, "ingest_youtube", lambda *a, **k: result)
    monkeypatch.setattr(pipeline, "load_transcript", lambda media, cfg_, extra=None: transcript)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **k: [(3.0, 3.6), (25.0, 26.0)])

    def fake_render(source, destination, start, end, cfg_, **kwargs):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"mp4")
        renders.append((start, end, kwargs))
        return Path(destination)

    monkeypatch.setattr(pipeline, "render_vertical_clip", fake_render)
    return result


def test_run_job_produces_scored_reviewable_clips(tmp_path, cfg, sample_transcript, monkeypatch):
    renders: list = []
    _patch_io(monkeypatch, tmp_path, sample_transcript, cfg, renders)

    job = Job(
        id="a1b2c3d4e5f6",
        source="youtube",
        source_url=VIDEO_URL,
        platform="tiktok",
        clips_per_video=2,
    )
    job = run_job(job, cfg, tmp_path / "job", lambda _job: None)

    assert job.status == "ready", job.error
    assert len(job.clips) == 2
    assert len(renders) == 2
    # Captions stay off unless asked for.
    assert all(kwargs["subtitle_file"] is None for _start, _end, kwargs in renders)
    assert job.transcript_source == "test"
    assert job.source_duration == pytest.approx(cfg.max_clip_seconds * 2)

    for clip in job.clips:
        assert 0.0 <= clip.score <= 1.0
        assert clip.rationale
        assert clip.start < clip.end
        assert cfg.min_clip_seconds - 0.01 <= clip.end - clip.start <= cfg.effective_max_seconds + 0.01
        assert clip.status == "rendered"
        assert clip.file and (tmp_path / "job" / "clips" / clip.file).exists()
        assert clip.notes
        assert set(clip.signals) == {"heatmap", "transcript_llm", "heuristics"}


def test_run_job_burns_captions_when_enabled(tmp_path, sample_transcript, monkeypatch):
    cfg = Config(
        data_dir=tmp_path / "data",
        clips_per_video=1,
        min_clip_seconds=10.0,
        max_clip_seconds=45.0,
        burn_captions=True,
        caption_font_size=72,
        caption_margin_v=240,
        caption_max_words=2,
        caption_highlight="box",
    )
    result = _fake_ingest(tmp_path, 60.0)
    monkeypatch.setattr(pipeline, "ingest_youtube", lambda *a, **k: result)
    monkeypatch.setattr(pipeline, "load_transcript", lambda media, cfg_, extra=None: sample_transcript)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **k: [])
    seen: list[dict] = []

    def fake_render(source, destination, start, end, cfg_, subtitle_file=None, fonts_dir=None):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"mp4")
        seen.append(
            {
                "ass": Path(subtitle_file).read_text(encoding="utf-8") if subtitle_file else None,
                "fonts": sorted(p.name for p in Path(fonts_dir).iterdir()) if fonts_dir else None,
            }
        )
        return Path(destination)

    monkeypatch.setattr(pipeline, "render_vertical_clip", fake_render)

    job = run_job(
        Job(id="d1b2c3d4e5f6", source="youtube", source_url=VIDEO_URL, clips_per_video=1),
        cfg,
        tmp_path / "job",
        lambda _j: None,
    )

    assert job.status == "ready", job.error
    assert len(seen) == 1
    assert seen[0]["ass"] and "Dialogue: 0," in seen[0]["ass"]
    assert seen[0]["fonts"] == [captions_font.name]
    assert any("burning in" in line for line in job.log)
    # The configured look must be what actually gets written for the clip.
    assert "Cap,DejaVu Sans,72," in seen[0]["ass"]
    assert "3,3,0,2,80,80,240,1" in seen[0]["ass"]


def test_run_job_uses_configured_words_per_line(tmp_path, monkeypatch):
    cfg = Config(
        data_dir=tmp_path / "data",
        clips_per_video=1,
        min_clip_seconds=10.0,
        max_clip_seconds=45.0,
        burn_captions=True,
        caption_max_words=2,
    )
    # Words across the whole candidate window, since selection decides the clip.
    phrase = "we tried the pasta hack and it exploded loudly".split()
    words = [
        (4.0 + index * 0.5, 4.4 + index * 0.5, phrase[index % len(phrase)])
        for index in range(72)
    ]
    transcript = Transcript(
        segments=[Segment(start, end, text) for start, end, text in words],
        words=words,
        source="test",
    )
    result = _fake_ingest(tmp_path, 60.0)
    monkeypatch.setattr(pipeline, "ingest_youtube", lambda *a, **k: result)
    monkeypatch.setattr(pipeline, "load_transcript", lambda media, cfg_, extra=None: transcript)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **k: [])
    lines: list[str] = []

    def fake_render(source, destination, start, end, cfg_, subtitle_file=None, fonts_dir=None):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"mp4")
        text = Path(subtitle_file).read_text(encoding="utf-8")
        lines.extend(line for line in text.splitlines() if line.startswith("Dialogue:"))
        return Path(destination)

    monkeypatch.setattr(pipeline, "render_vertical_clip", fake_render)

    job = run_job(
        Job(id="e1b2c3d4e5f6", source="youtube", source_url=VIDEO_URL, clips_per_video=1),
        cfg,
        tmp_path / "job",
        lambda _j: None,
    )

    assert job.status == "ready", job.error
    assert lines
    assert max(len(line.rsplit(",", 1)[-1].split()) for line in lines) <= 2


def test_run_job_wraps_captions_to_the_frame_width(tmp_path, monkeypatch):
    cfg = Config(
        data_dir=tmp_path / "data",
        clips_per_video=1,
        min_clip_seconds=10.0,
        max_clip_seconds=45.0,
        burn_captions=True,
        caption_font_size=140,
        caption_max_words=10,
    )
    phrase = "we tried the pasta hack and it exploded loudly today".split()
    words = [
        (4.0 + index * 0.5, 4.4 + index * 0.5, phrase[index % len(phrase)])
        for index in range(72)
    ]
    transcript = Transcript(
        segments=[Segment(start, end, text) for start, end, text in words],
        words=words,
        source="test",
    )
    result = _fake_ingest(tmp_path, 60.0)
    monkeypatch.setattr(pipeline, "ingest_youtube", lambda *a, **k: result)
    monkeypatch.setattr(pipeline, "load_transcript", lambda media, cfg_, extra=None: transcript)
    monkeypatch.setattr(pipeline, "detect_silences", lambda *a, **k: [])
    lines: list[str] = []

    def fake_render(source, destination, start, end, cfg_, subtitle_file=None, fonts_dir=None):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"mp4")
        text = Path(subtitle_file).read_text(encoding="utf-8")
        lines.extend(
            line.rsplit(",", 1)[-1]
            for line in text.splitlines()
            if line.startswith("Dialogue:")
        )
        return Path(destination)

    monkeypatch.setattr(pipeline, "render_vertical_clip", fake_render)

    job = run_job(
        Job(id="f1b2c3d4e5f6", source="youtube", source_url=VIDEO_URL, clips_per_video=1),
        cfg,
        tmp_path / "job",
        lambda _j: None,
    )

    assert job.status == "ready", job.error
    assert lines
    # The configured size must reach the wrapper, so every line fits the frame.
    limit = caption_width_limit(cfg.render_width)
    assert all(text_width(line, cfg.caption_font_size) <= limit for line in lines)
    assert any(len(line.split()) < 4 for line in lines)


def test_run_job_records_ingest_failure(tmp_path, cfg, monkeypatch):
    def boom(*_args, **_kwargs):
        raise BotCheckError()

    monkeypatch.setattr(pipeline, "ingest_youtube", boom)
    job = Job(id="b1b2c3d4e5f6", source="youtube", source_url=VIDEO_URL)
    job = run_job(job, cfg, tmp_path / "job", lambda _job: None)

    assert job.status == "failed"
    assert job.error is not None
    assert job.error.code == "bot_check"
    assert job.error.hint


def test_llm_failure_does_not_break_the_job(tmp_path, cfg, sample_transcript, monkeypatch):
    _patch_io(monkeypatch, tmp_path, sample_transcript, cfg, [])

    def quota(*_args, **_kwargs):
        raise LLMQuotaError()

    monkeypatch.setattr(pipeline, "request_candidates", quota)
    cfg = Config(
        data_dir=cfg.data_dir,
        clips_per_video=1,
        min_clip_seconds=cfg.min_clip_seconds,
        max_clip_seconds=cfg.max_clip_seconds,
        llm_api_key="test-key",
    )
    job = run_job(Job(id="c1b2c3d4e5f6", source="youtube", source_url=VIDEO_URL), cfg, tmp_path / "job", lambda _j: None)

    assert job.status == "ready", job.error
    assert any("Skipping transcript model" in line for line in job.log)


def test_skip_llm_ignores_a_set_key(tmp_path, cfg, sample_transcript, monkeypatch):
    _patch_io(monkeypatch, tmp_path, sample_transcript, cfg, [])

    def must_not_call(*_args, **_kwargs):
        raise AssertionError("the transcript model ran even though SKIP_LLM is set")

    monkeypatch.setattr(pipeline, "request_candidates", must_not_call)
    cfg = Config(
        data_dir=cfg.data_dir,
        clips_per_video=1,
        min_clip_seconds=cfg.min_clip_seconds,
        max_clip_seconds=cfg.max_clip_seconds,
        llm_api_key="test-key",
        skip_llm=True,
    )
    job = run_job(
        Job(id="e2b2c3d4e5f6", source="youtube", source_url=VIDEO_URL),
        cfg,
        tmp_path / "job",
        lambda _j: None,
    )

    assert job.status == "ready", job.error
    assert any(line.endswith("SKIP_LLM is set; using heatmap + heuristics only") for line in job.log)
    assert not any("Transcript model:" in line for line in job.log)
    # The job really fell back to the other signals.
    assert job.clips
    assert all(not clip.signals.get("transcript_llm") for clip in job.clips)
    assert any(clip.signals.get("heuristics") for clip in job.clips)


def test_skip_llm_defaults_off_and_reads_the_environment(monkeypatch, tmp_path):
    missing = tmp_path / "missing.env"
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("SKIP_LLM", raising=False)
    default = Config.load(env_file=missing)
    assert default.skip_llm is False
    assert default.llm_enabled is True

    monkeypatch.setenv("SKIP_LLM", "1")
    cfg = Config.load(env_file=missing)
    assert cfg.skip_llm is True
    # The key is still set, but the model is off.
    assert cfg.llm_api_key == "test-key"
    assert cfg.llm_enabled is False


@pytest.mark.parametrize(
    ("message", "code"),
    [
        (
            "ERROR: [youtube] jNQXAC9IVRw: Sign in to confirm you're not a bot. Use --cookies",
            "bot_check",
        ),
        ("ERROR: [youtube] xyz: Private video. Sign in if you've been granted access", "video_unavailable"),
        ("ERROR: [youtube] xyz: Video unavailable", "video_unavailable"),
        ("ERROR: [youtube] xyz: This video is not available in your country", "video_unavailable"),
        ("ERROR: Unsupported URL: https://example.com", "invalid_url"),
        ("ERROR: unable to download video data: HTTP Error 500", "download_failed"),
    ],
)
def test_classify_download_error(message, code):
    assert classify_download_error(message).code == code


def test_ingest_asks_only_for_plain_english_subtitles(tmp_path, cfg, monkeypatch):
    import clipper.ingest as ingest_module

    captured: dict = {}

    class FakeYDL:
        def __init__(self, options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def extract_info(self, url, download=True):
            (tmp_path / "source.mkv").write_bytes(b"media")
            return {"duration": 90.0}

    monkeypatch.setattr(ingest_module.yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(ingest_module, "probe_duration", lambda *a, **k: 90.0)

    result = ingest_module.ingest_youtube(VIDEO_URL, cfg, tmp_path)

    langs = captured["subtitleslangs"]
    # A wildcard like "en.*" also pulls YouTube's auto-translated tracks
    # (en-de-DE, en-ja, ...); one rate-limited track then kills the download.
    assert not any("*" in lang for lang in langs)
    assert "en" in langs and "en-orig" in langs
    assert result.duration == 90.0


def test_missing_local_file_is_a_clear_error(tmp_path, cfg):
    with pytest.raises(InvalidLocalFileError) as excinfo:
        ingest_local(tmp_path / "nope.mp4", cfg)
    assert excinfo.value.code == "invalid_local_file"
    assert excinfo.value.hint


def test_missing_transcript_reports_install_hint(tmp_path, cfg, monkeypatch):
    def no_stt(*_args, **_kwargs):
        raise NoTranscriptError()

    monkeypatch.setattr(transcript_module, "transcribe_with_whisper", no_stt)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"x")
    with pytest.raises(NoTranscriptError) as excinfo:
        transcript_module.load_transcript(media, cfg)
    assert "faster-whisper" in (excinfo.value.hint or "")
    # av 19 breaks faster-whisper 1.2.1, so the hint carries the working pin.
    assert "av<19" in (excinfo.value.hint or "")


def test_job_store_saves_from_two_threads_at_once(tmp_path):
    store = webapp.JobStore(Config(data_dir=tmp_path / "data"))
    job_id = store.new_id()
    left = Job(id=job_id)
    right = Job(id=job_id)
    errors: list[BaseException] = []

    def writer(job: Job, tag: str) -> None:
        try:
            for n in range(40):
                job.log = [f"{tag} {n}"]
                store.save(job)
        except BaseException as exc:  # noqa: BLE001 - keep the thread's failure
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(left, "left")),
        threading.Thread(target=writer, args=(right, "right")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    job_file = store.job_dir(job_id) / "job.json"
    saved = json.loads(job_file.read_text(encoding="utf-8"))
    # The file is one complete snapshot, never a mix of the two writers.
    assert saved["id"] == job_id
    assert len(saved["log"]) == 1
    assert saved["log"][0].startswith(("left ", "right "))
    # No temp files are left behind.
    assert [p.name for p in store.job_dir(job_id).iterdir()] == ["job.json"]


def test_web_adjust_rejects_nan_start(tmp_path, monkeypatch):
    def fake_run(job, cfg, job_dir, save):
        job.status = "ready"
        job.source_duration = 60.0
        media = job_dir / "source.mp4"
        media.write_bytes(b"source")
        job.media_file = str(media)
        job.clips = [
            Clip(
                id="clip-1",
                index=1,
                start=1.0,
                end=15.0,
                score=0.8,
                status="rendered",
                file="clip_01.mp4",
            )
        ]
        save(job)
        return job

    monkeypatch.setattr(webapp, "run_job", fake_run)
    client = TestClient(webapp.create_app(Config(data_dir=tmp_path / "data")))
    job_id = client.post("/api/jobs", data={"url": VIDEO_URL, "clips": "1"}).json()["id"]
    for _ in range(100):
        if client.get(f"/api/jobs/{job_id}").json()["status"] == "ready":
            break
        time.sleep(0.05)

    response = client.post(
        f"/api/jobs/{job_id}/clips/clip-1/adjust",
        content='{"start": NaN, "end": 20}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_clip_times"
    # The clip was not touched: no re-cut from 0.0.
    clip = client.get(f"/api/jobs/{job_id}").json()["clips"][0]
    assert clip["start"] == 1.0
    assert clip["end"] == 15.0
    assert clip["status"] == "rendered"


def test_web_rejects_changes_while_job_is_running(tmp_path, monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def slow_run(job, cfg, job_dir, save):
        job.status = "running"
        job.add_log("working")
        save(job)
        started.set()
        release.wait(10)
        job.status = "ready"
        save(job)
        return job

    monkeypatch.setattr(webapp, "run_job", slow_run)
    client = TestClient(webapp.create_app(Config(data_dir=tmp_path / "data")))
    created = client.post("/api/jobs", data={"url": VIDEO_URL, "clips": "1"})
    job_id = created.json()["id"]
    assert started.wait(5)

    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "running"
    adjust = client.post(f"/api/jobs/{job_id}/clips/clip-1/adjust", json={"start": 2.0, "end": 10.0})
    reject = client.post(f"/api/jobs/{job_id}/clips/clip-1/reject", json={"rejected": True})
    export = client.post(f"/api/jobs/{job_id}/export")
    for response in (adjust, reject, export):
        assert response.status_code == 409
        assert "running" in response.json()["detail"]

    release.set()
    for _ in range(100):
        if client.get(f"/api/jobs/{job_id}").json()["status"] == "ready":
            break
        time.sleep(0.05)
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "ready"


def test_web_rejects_non_youtube_url(tmp_path):
    client = TestClient(webapp.create_app(Config(data_dir=tmp_path / "data")))
    response = client.post("/api/jobs", data={"url": "https://vimeo.com/12345"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_url"


def test_web_requires_a_source(tmp_path):
    client = TestClient(webapp.create_app(Config(data_dir=tmp_path / "data")))
    response = client.post("/api/jobs", data={})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_url"


def test_web_rejects_uploads_over_the_size_limit(tmp_path):
    client = TestClient(webapp.create_app(Config(data_dir=tmp_path / "data", max_upload_mb=1)))
    too_big = b"x" * (1024 * 1024 + 10)

    video = client.post(
        "/api/jobs",
        files={"file": ("huge.mp4", too_big, "video/mp4")},
    )
    assert video.status_code == 413
    assert video.json()["error"]["code"] == "file_too_large"
    assert "1 MB" in video.json()["error"]["message"]

    captions = client.post(
        "/api/jobs",
        files={
            "file": ("small.mp4", b"tiny", "video/mp4"),
            "captions": ("huge.vtt", too_big, "text/vtt"),
        },
    )
    assert captions.status_code == 413
    assert captions.json()["error"]["code"] == "file_too_large"
    # Nothing was queued or left behind.
    jobs_dir = tmp_path / "data" / "jobs"
    assert not jobs_dir.exists() or list(jobs_dir.iterdir()) == []


def test_web_job_lifecycle(tmp_path, monkeypatch):
    def fake_run(job, cfg, job_dir, save):
        job.status = "ready"
        job.source_duration = 60.0
        media = job_dir / "source.mp4"
        media.write_bytes(b"source")
        job.media_file = str(media)
        (job_dir / "clips").mkdir(parents=True, exist_ok=True)
        (job_dir / "clips" / "clip_01.mp4").write_bytes(b"fake-mp4")
        job.clips = [
            Clip(
                id="clip-1",
                index=1,
                start=1.0,
                end=15.0,
                score=0.82,
                rationale="a self-contained punchline",
                status="rendered",
                file="clip_01.mp4",
            )
        ]
        job.add_log("stub job finished")
        save(job)
        return job

    def fake_render(source, destination, start, end, cfg, **_kwargs):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"mp4")
        return Path(destination)

    monkeypatch.setattr(webapp, "run_job", fake_run)
    monkeypatch.setattr(pipeline, "render_vertical_clip", fake_render)

    client = TestClient(webapp.create_app(Config(data_dir=tmp_path / "data")))
    created = client.post("/api/jobs", data={"url": "https://youtu.be/dQw4w9WgXcQ", "clips": "1"})
    assert created.status_code == 200
    job_id = created.json()["id"]
    assert created.json()["source_url"] == VIDEO_URL

    data = {}
    for _ in range(100):
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] == "ready":
            break
        time.sleep(0.05)
    assert data["status"] == "ready"
    clip = data["clips"][0]

    video = client.get(f"/api/jobs/{job_id}/clips/{clip['id']}.mp4")
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")

    adjusted = client.post(
        f"/api/jobs/{job_id}/clips/{clip['id']}/adjust", json={"start": 2.0, "end": 14.0}
    )
    assert adjusted.status_code == 200
    assert adjusted.json()["clips"][0]["start"] == 2.0

    exported = client.post(f"/api/jobs/{job_id}/export")
    assert exported.status_code == 200
    assert exported.json()["url"].endswith("export.zip")
    assert client.get(exported.json()["url"]).status_code == 200

    rejected = client.post(f"/api/jobs/{job_id}/clips/{clip['id']}/reject", json={"rejected": True})
    assert rejected.status_code == 200
    assert rejected.json()["clips"][0]["rejected"] is True
    assert client.post(f"/api/jobs/{job_id}/export").status_code == 400


@pytest.mark.slow
def test_real_render_makes_a_vertical_mp4(tmp_path, cfg):
    source = tmp_path / "input.mp4"
    subprocess.run(
        [
            ffmpeg_exe(),
            "-hide_banner",
            "-nostats",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    output = render_vertical_clip(source, tmp_path / "out.mp4", 0.5, 3.0, cfg)
    assert probe_duration(output) == pytest.approx(2.5, abs=0.35)
    probe = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(output)], capture_output=True, text=True)
    assert "1080x1920" in probe.stderr
