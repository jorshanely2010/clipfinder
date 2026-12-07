"""Create a synthetic 70s sample video with a matching caption file.

This exists because the cloud sandbox cannot download YouTube videos (bot
check on datacenter IPs) and there is no TTS engine available. The video is a
test pattern with gated tone bursts; the .vtt carries the "speech" so the
whole pipeline can be exercised end to end without network access.

    python scripts/make_sample.py
    python -m clipper clip samples/sample.mp4 --clips 3
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clipper.render import ffmpeg_exe  # noqa: E402

SAMPLE_DIR = ROOT / "samples"
VIDEO = SAMPLE_DIR / "sample.mp4"
CAPTIONS = SAMPLE_DIR / "sample.vtt"
DURATION = 70

CAPTION_TEXT = """WEBVTT

00:00:01.000 --> 00:00:03.400
So I tried the five-minute pasta hack everyone is talking about.

00:00:03.400 --> 00:00:05.900
It did not go the way I expected.

00:00:11.000 --> 00:00:14.000
The water was boiling, the timer was running, and I was already filming.

00:00:14.000 --> 00:00:16.800
Then the pot basically exploded. [laughter]

00:00:16.800 --> 00:00:19.000
Hahaha, look at the ceiling!

00:00:21.000 --> 00:00:24.500
My roommate walked in and said nothing.

00:00:24.500 --> 00:00:27.000
He just pointed at the smoke alarm.

00:00:31.000 --> 00:00:34.000
This is the part where I should have stopped.

00:00:34.000 --> 00:00:37.500
But no, I decided to try it a second time!

00:00:41.000 --> 00:00:44.000
The second attempt was somehow worse.

00:00:44.000 --> 00:00:46.500
The pasta was still cold. Insane.

00:00:46.500 --> 00:00:49.000
And the sauce was on the ceiling too.

00:00:51.000 --> 00:00:54.000
Anyway, that is how I lost my security deposit.

00:00:54.000 --> 00:00:57.000
Never trust a hack you saw in fifteen seconds.
"""


def main() -> int:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    audio = f"aevalsrc=0.12*sin(2*PI*220*t)*between(mod(t\\,10)\\,1\\,6):s=44100:d={DURATION}"
    cmd = [
        ffmpeg_exe(),
        "-hide_banner",
        "-nostats",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=30:duration={DURATION}",
        "-f",
        "lavfi",
        "-i",
        audio,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "30",
        "-c:a",
        "aac",
        "-shortest",
        str(VIDEO),
    ]
    print("writing", VIDEO)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-2000:], file=sys.stderr)
        return 1
    CAPTIONS.write_text(CAPTION_TEXT, encoding="utf-8")
    print("writing", CAPTIONS)
    print("\nNext:\n  python -m clipper clip samples/sample.mp4 --clips 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
