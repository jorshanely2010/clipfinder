import shutil
import subprocess
from pathlib import Path

import pytest

from clipper.captions import (
    CAPTION_FONT_SIZE,
    CAPTION_HIGHLIGHT,
    CAPTION_MARGIN_V,
    FONT_PATH,
    HIGHLIGHT_STYLES,
    MAX_WORDS,
    CaptionCue,
    build_cues,
    caption_width_limit,
    subtitles_filter,
    text_width,
    write_ass,
)
from clipper.config import CAPTION_HIGHLIGHTS, Config
from clipper.render import build_video_filter, ffmpeg_exe, probe_duration, render_vertical_clip
from clipper.transcript import Segment, Transcript

WORDS = "we tried the pasta hack and it exploded loudly today".split()


def word_transcript() -> Transcript:
    words = []
    for index, text in enumerate(WORDS):
        start = 10.0 + index * 0.5
        words.append((start, start + 0.45, text))
    return Transcript(
        segments=[Segment(10.0, 15.0, " ".join(WORDS))],
        words=words,
        source="test",
    )


def test_cues_follow_word_timings_and_stay_inside_the_clip():
    cues = build_cues(word_transcript(), 10.0, 15.0)
    assert cues
    assert cues[0].start == pytest.approx(10.0)
    assert cues[-1].end <= 15.0
    assert all(cue.end > cue.start for cue in cues)
    assert all(len(cue.text.split()) <= 4 for cue in cues)
    for first, second in zip(cues, cues[1:]):
        assert first.end <= second.start + 1e-6


def test_cues_join_words_in_order():
    cues = build_cues(word_transcript(), 10.0, 15.0)
    assert " ".join(cue.text for cue in cues) == " ".join(WORDS)


def test_cues_exclude_words_outside_the_clip():
    cues = build_cues(word_transcript(), 12.0, 13.0)
    words = " ".join(cue.text for cue in cues).split()
    assert words
    assert "we" not in words
    assert cues[0].start >= 12.0
    assert cues[-1].end <= 13.0


def test_cues_fall_back_to_segments_without_word_timings(sample_transcript):
    cues = build_cues(sample_transcript, 11.0, 22.0)
    assert cues
    assert all(11.0 <= cue.start and cue.end <= 22.0 for cue in cues)
    assert any("exploded" in cue.text for cue in cues)


def test_cues_are_empty_without_usable_text():
    assert build_cues(Transcript(), 0.0, 10.0) == []
    assert build_cues(Transcript(segments=[Segment(0.0, 2.0, "   ")]), 0.0, 10.0) == []
    assert build_cues(word_transcript(), 20.0, 30.0) == []


def test_cues_honour_configured_words_per_line():
    cues = build_cues(word_transcript(), 10.0, 15.0, max_words=2)
    assert cues
    assert all(len(cue.text.split()) <= 2 for cue in cues)
    assert " ".join(cue.text for cue in cues) == " ".join(WORDS)

    # The character cap scales with the configured words per line, so a bigger
    # setting really does fit more words rather than hitting the 4-word cap.
    wider = build_cues(word_transcript(), 10.0, 15.0, max_words=8)
    assert max(len(cue.text.split()) for cue in wider) > 4


def test_default_line_breaks_are_unchanged():
    # The default size must break lines exactly as it did before width-aware
    # wrapping, since those lines already fit the frame.
    cues = build_cues(word_transcript(), 10.0, 15.0)
    assert [cue.text for cue in cues] == [
        "we tried the pasta",
        "hack and it exploded",
        "loudly today",
    ]


def test_text_width_scales_with_font_size_and_letter_shape():
    assert text_width("hello", 116) == pytest.approx(2 * text_width("hello", 58))
    # Proportional text: a wide letter takes more room than a narrow one.
    assert text_width("WWW", 58) > text_width("iii", 58)


def test_cues_wrap_to_the_frame_width_at_big_font_sizes():
    limit = caption_width_limit(1080)
    assert limit == 1080 - 160

    default = build_cues(word_transcript(), 10.0, 15.0)
    big = build_cues(word_transcript(), 10.0, 15.0, font_size=140)
    assert big
    assert all(text_width(cue.text, 140) <= limit for cue in big)
    # Bigger text means fewer words per line, not text off the frame edge.
    assert len(big) > len(default)
    assert " ".join(cue.text for cue in big) == " ".join(WORDS)


def test_cues_keep_a_single_word_wider_than_the_frame(tmp_path):
    # A word cannot be split, so it still gets its own line instead of vanishing.
    cues = build_cues(word_transcript(), 10.0, 15.0, font_size=400)
    assert " ".join(cue.text for cue in cues) == " ".join(WORDS)


def test_write_ass_uses_clip_relative_times_and_output_resolution(tmp_path):
    cues = [CaptionCue(12.5, 14.0, "hello there"), CaptionCue(14.0, 15.5, "second line")]
    path = write_ass(cues, tmp_path / "c.ass", clip_start=12.0, width=1080, height=1920)
    text = path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in text
    assert "PlayResY: 1920" in text
    assert "Dialogue: 0,0:00:00.50,0:00:02.00,Cap" in text
    assert "Dialogue: 0,0:00:02.00,0:00:03.50,Cap" in text
    assert "hello there" in text
    assert "second line" in text


def test_write_ass_default_style_is_unchanged(tmp_path):
    path = write_ass([CaptionCue(0.0, 1.0, "hi")], tmp_path / "c.ass", 0.0)
    text = path.read_text(encoding="utf-8")
    assert (
        "Style: Cap,DejaVu Sans,58,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,4,2,2,80,80,300,1" in text
    )


def test_write_ass_applies_font_size_margin_and_highlight(tmp_path):
    box = write_ass(
        [CaptionCue(0.0, 1.0, "hi")],
        tmp_path / "box.ass",
        0.0,
        font_size=84,
        margin_v=150,
        highlight="box",
    )
    text = box.read_text(encoding="utf-8")
    assert "Cap,DejaVu Sans,84," in text
    assert "3,3,0,2,80,80,150,1" in text
    # The box needs a translucent edge and fill, not the opaque outline colour.
    assert "&H00FFFFFF,&H000000FF,&H80000000,&H80000000" in text

    shadow = write_ass(
        [CaptionCue(0.0, 1.0, "hi")], tmp_path / "shadow.ass", 0.0, highlight="shadow"
    ).read_text(encoding="utf-8")
    assert "1,0,4,2,80,80,300,1" in shadow

    unknown = write_ass(
        [CaptionCue(0.0, 1.0, "hi")], tmp_path / "unknown.ass", 0.0, highlight="glow"
    ).read_text(encoding="utf-8")
    assert "1,4,2,2,80,80,300,1" in unknown


def test_write_ass_escapes_override_braces(tmp_path):
    path = write_ass([CaptionCue(0.0, 1.0, "a {\\b1}bold{/b1} move")], tmp_path / "c.ass", 0.0)
    text = path.read_text(encoding="utf-8")
    assert "{\\b1}" not in text
    assert "(\\b1)bold(/b1)" in text


def test_subtitles_filter_quotes_paths_for_ffmpeg():
    value = subtitles_filter(Path("/tmp/a b/captions.ass"), Path("/tmp/a b"))
    assert value == "subtitles='/tmp/a b/captions.ass':fontsdir='/tmp/a b'"


def test_video_filter_only_adds_subtitles_when_requested(cfg, tmp_path):
    plain = build_video_filter(cfg)
    assert "scale=1080:1920" in plain
    assert "subtitles=" not in plain

    captioned = build_video_filter(cfg, tmp_path / "c.ass", tmp_path)
    assert "subtitles=" in captioned
    assert "fontsdir=" in captioned


def test_bundled_caption_font_is_shipped():
    assert FONT_PATH.exists()
    assert FONT_PATH.stat().st_size > 100_000


def test_caption_settings_default_to_the_previous_look():
    cfg = Config()
    assert (
        cfg.caption_font_size,
        cfg.caption_margin_v,
        cfg.caption_max_words,
        cfg.caption_highlight,
    ) == (CAPTION_FONT_SIZE, CAPTION_MARGIN_V, MAX_WORDS, CAPTION_HIGHLIGHT)
    # The config's list of styles and the renderer's table must not drift apart.
    assert set(CAPTION_HIGHLIGHTS) == set(HIGHLIGHT_STYLES)


def test_caption_settings_read_the_environment(monkeypatch, tmp_path):
    missing = tmp_path / "missing.env"
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CAPTION_FONT_SIZE", "72")
    monkeypatch.setenv("CAPTION_MARGIN_V", "420")
    monkeypatch.setenv("CAPTION_MAX_WORDS", "6")
    monkeypatch.setenv("CAPTION_HIGHLIGHT", "Box")

    cfg = Config.load(env_file=missing)
    assert (
        cfg.caption_font_size,
        cfg.caption_margin_v,
        cfg.caption_max_words,
        cfg.caption_highlight,
    ) == (72, 420, 6, "box")


def test_invalid_caption_settings_are_rejected_or_fall_back():
    assert Config(caption_highlight="glow").caption_highlight == "outline"
    with pytest.raises(ValueError):
        Config(caption_font_size=4)
    with pytest.raises(ValueError):
        Config(caption_margin_v=-1)
    with pytest.raises(ValueError):
        Config(caption_max_words=0)


def test_burn_captions_defaults_off_and_reads_the_environment(monkeypatch, tmp_path):
    missing = tmp_path / "missing.env"
    monkeypatch.delenv("BURN_CAPTIONS", raising=False)
    assert Config.load(env_file=missing).burn_captions is False

    monkeypatch.setenv("BURN_CAPTIONS", "1")
    assert Config.load(env_file=missing).burn_captions is True


@pytest.mark.slow
def test_real_render_burns_visible_captions(tmp_path, cfg):
    source = tmp_path / "source.mp4"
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
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    fonts = tmp_path / "fonts"
    fonts.mkdir()
    shutil.copyfile(FONT_PATH, fonts / FONT_PATH.name)
    subtitle_file = write_ass(
        [CaptionCue(0.0, 3.0, "BURNED IN CAPTION")], tmp_path / "c.ass", clip_start=0.5
    )

    plain = render_vertical_clip(source, tmp_path / "plain.mp4", 0.5, 3.0, cfg)
    captioned = render_vertical_clip(
        source,
        tmp_path / "captioned.mp4",
        0.5,
        3.0,
        cfg,
        subtitle_file=subtitle_file,
        fonts_dir=fonts,
    )

    assert probe_duration(captioned) == pytest.approx(probe_duration(plain), abs=0.1)
    assert captioned.read_bytes() != plain.read_bytes()

    # Prove pixels changed inside the clip, not just container metadata.
    def frame(video: Path, destination: Path) -> None:
        subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-nostats", "-y", "-ss", "1", "-i", str(video), "-frames:v", "1", str(destination)],
            check=True,
            capture_output=True,
        )

    frame(plain, tmp_path / "plain.png")
    frame(captioned, tmp_path / "captioned.png")
    assert (tmp_path / "captioned.png").read_bytes() != (tmp_path / "plain.png").read_bytes()
