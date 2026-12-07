from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clipper.config import Config  # noqa: E402
from clipper.transcript import Segment, Transcript  # noqa: E402


@pytest.fixture()
def cfg(tmp_path: Path) -> Config:
    return Config(
        data_dir=tmp_path / "data",
        min_clip_seconds=10.0,
        max_clip_seconds=45.0,
        clips_per_video=3,
        platform="tiktok",
        llm_api_key=None,
    )


@pytest.fixture()
def sample_transcript() -> Transcript:
    segments = [
        Segment(0.5, 4.0, "So I tried the five-minute pasta hack."),
        Segment(4.0, 7.5, "It did not go the way I expected."),
        Segment(11.0, 15.0, "The water was boiling and I was filming."),
        Segment(15.0, 19.0, "Then the pot basically exploded. [laughter]"),
        Segment(19.0, 22.0, "Hahaha, look at the ceiling!"),
        Segment(31.0, 35.0, "This is the part where I should have stopped."),
        Segment(35.0, 39.0, "But no, I tried it a second time!"),
        Segment(41.0, 45.0, "The second attempt was somehow worse."),
        Segment(45.0, 49.0, "The pasta was still cold. Insane."),
        Segment(51.0, 55.0, "Anyway, that is how I lost my deposit."),
    ]
    return Transcript(segments=segments, source="test")
