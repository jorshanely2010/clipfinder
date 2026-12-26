# ClipFinder

Paste a YouTube link (or upload a local video) and get short vertical 9:16 clips of its
most clip-worthy moments, each with a score, a one-line rationale and its source timestamps.
You review them in a small web UI — preview, trim, reject — then export the keepers for
TikTok, Reels or Shorts.

> **Clip only what you own or have permission to reuse**, and follow the platform's terms.
> This project does not bypass DRM, paywalls, logins or other access controls.

---

## How it works

```
URL / file ─► ingest (yt-dlp or file) ─► transcript (captions, else speech-to-text)
           ─► moment detection (3 signals blended) ─► boundary snapping ─► 9:16 render ─► review UI
```

**Moment detection** blends up to three independent signals and renormalises the weights over
whichever signals exist, so the tool still works with no API key and on videos without a heatmap:

| Signal | Weight | Source |
| --- | --- | --- |
| `heatmap` | 0.35 | YouTube "most replayed" curve (from yt-dlp's info JSON) |
| `transcript_llm` | 0.45 | An OpenAI-compatible chat model reading the timestamped transcript |
| `heuristics` | 0.20 | Laughter markers, exclamations, questions, intensity words, speech density |

Candidate moments come from all three sources, are deduplicated (more than 40% overlap is a
duplicate), spaced (target one per 60s, relaxed to 30s/0s only when the video is short) and
capped at the requested clip count.

**Boundaries** are chosen so a clip starts where a thought starts and ends after the payoff:

1. the start snaps back to the beginning of the sentence it lands in (within 6s), else to a
   word start or the end of a silence;
2. the end snaps forward to the end of the payoff sentence (within 8s), plus a short tail when
   the sentence contains laughter;
3. the platform duration window is enforced by trimming the **front** only, so the punchline is
   never lost; too-short windows are extended to the next sentence end;
4. if a finished clip would still repeat more than 40% of an earlier one, its start is pushed
   past that clip (or it is dropped when too little distinct material remains).

**Rendering** uses ffmpeg (`scale=…:force_original_aspect_ratio=increase` + centre `crop`) to
produce H.264/AAC MP4 at 1080×1920, 30 fps, `+faststart`. If no system ffmpeg is installed, the
binary bundled with `imageio-ffmpeg` is used, so no root install is needed.

**Burned-in captions** are optional and off by default (`BURN_CAPTIONS=1` or `--captions`). When
enabled, each clip gets an ASS subtitle file built from the transcript: word timings are grouped
into short lines (4 words / 3.5s by default) and timed against the clip; if the transcript only has
cue timings (YouTube captions, no speech-to-text) those cues are used instead. Captions are drawn
by libass at 1080×1920 in the bundled DejaVu Sans Bold, white with a black outline and bottom-centre
300px above the bottom edge, so they work even on machines with no system fonts. The size, margin,
words per line and highlight style come from `CAPTION_FONT_SIZE`, `CAPTION_MARGIN_V`,
`CAPTION_MAX_WORDS` and `CAPTION_HIGHLIGHT` (see the config table). Lines also wrap to the frame
width, measured with the bundled font's own letter widths, so a larger font size gives fewer words
per line instead of text that runs past the edge. The subtitle assets live in a temporary directory
and are removed after each render.

---

## Requirements

- Python **3.11+**
- `ffmpeg` on `PATH` (optional — `imageio-ffmpeg` ships a binary; caption burning needs an ffmpeg
  built with libass, which both system builds and the bundled binary are)
- Python packages in `requirements.txt`
- No font install needed: captions use the bundled DejaVu Sans Bold (`THIRD_PARTY_LICENSES.md`)
- Optional: `faster-whisper` for videos without captions — install it with `av<19`; av 19 breaks
  faster-whisper 1.2.1 audio decoding
- Optional: an OpenAI-compatible LLM endpoint and key

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install faster-whisper "av<19"  # optional transcript fallback (av 19 breaks faster-whisper 1.2.1)
cp .env.example .env                # then edit if you have an LLM key
```

`pip install -e .` is optional; it only adds a `clipper` console script (everything below works
with `python -m clipper` from the repository root).

Check the toolchain:

```bash
python -m clipper doctor
python -m clipper doctor --check-url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

## Configuration

All settings come from environment variables; a `.env` file in the project root is read at
startup (already gitignored). See `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_API_KEY` | – | Enables the transcript-model signal. Without it the pipeline runs heatmap + heuristics only. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible `/chat/completions` endpoint. |
| `LLM_MODEL` | `gpt-4o-mini` | Model name passed through to that endpoint. |
| `LLM_TIMEOUT` | `60` | Seconds per request. |
| `CLIPS_PER_VIDEO` | `3` | Default maximum clips per video (1–10 in the UI). |
| `MIN_CLIP_SECONDS` | `12` | Shortest clip. |
| `MAX_CLIP_SECONDS` | `45` | Longest clip, further capped by the platform profile. |
| `PLATFORM` | `tiktok` | `tiktok` (60s cap), `reels` (90s), `shorts` (60s). |
| `BURN_CAPTIONS` | `0` | Burn the transcript into the rendered clips as captions. |
| `CAPTION_FONT_SIZE` | `58` | Caption text size, in the 1080×1920 render space. Lines wrap to the frame width, so larger sizes show fewer words per line. |
| `CAPTION_MARGIN_V` | `300` | Pixels between the captions and the bottom edge (keeps clear of platform UI). |
| `CAPTION_MAX_WORDS` | `4` | Words per caption line (1–10); the character cap scales with it. |
| `CAPTION_HIGHLIGHT` | `outline` | How captions stand out: `outline` (black edge + shadow), `shadow`, `box` (translucent box), `none`. |
| `HEATMAP_WEIGHT` / `LLM_WEIGHT` / `HEURISTIC_WEIGHT` | `0.35` / `0.45` / `0.20` | Signal blend. |
| `DATA_DIR` | `data` | Where job directories live. |
| `WHISPER_MODEL` | `tiny` | faster-whisper model size. |
| `FFMPEG_PATH` | – | Force a specific ffmpeg binary. |
| `MAX_SOURCE_HEIGHT` | `720` | Download height cap for the source video. |
| `YT_COOKIES_FILE` | – | Optional Netscape cookies file for videos that require sign-in. |
| `KEEP_SOURCES` | `false` | Keep downloaded sources (CLI also has `--keep-sources`). |

Keys are only read server-side; nothing is exposed to the browser and `.env` is gitignored.

---

## Usage

### CLI

```bash
# YouTube
python -m clipper clip "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3 --platform tiktok

# Local file, copy the results somewhere convenient
python -m clipper clip ./talk.mp4 --clips 3 --out ./output

# Machine-readable
python -m clipper clip ./talk.mp4 --json
```

| Flag | Meaning |
| --- | --- |
| `--clips N` | Maximum clips (1–10). |
| `--platform tiktok\|reels\|shorts` | Duration cap profile. |
| `--out DIR` | Copy finished clips into `DIR`. |
| `--captions` | Burn the transcript into the clips as captions. |
| `--keep-sources` | Keep the downloaded YouTube source in the job directory. |
| `--json` | Print the job as JSON and silence progress output. |

Each clip is printed with its source timestamps, blended score, contributing signals and
rationale. The process exits non-zero when the job fails.

### Web UI

```bash
python -m clipper serve --host 0.0.0.0 --port 8800
# open http://localhost:8800
```

The page accepts a YouTube link **or** a video upload (with an optional `.vtt`/`.srt` sidecar),
shows live progress, and then presents each clip with an inline 9:16 preview, its score,
rationale, signal breakdown and boundary notes. You can trim a clip by editing its start/end and
pressing **Re-cut**, **Reject** the ones you do not want, and **Export** the kept clips as a ZIP.
Caption burning is a server setting (`BURN_CAPTIONS`); the line under the form shows whether it is
on, and re-cuts re-burn the captions for the new window.

API (all JSON except the clip files):

| Endpoint | Purpose |
| --- | --- |
| `POST /api/jobs` | Multipart form: `url` or `file`, optional `captions`, `platform`, `clips`. |
| `GET /api/jobs/{id}` | Job status, log, clips and errors. |
| `GET /api/jobs/{id}/clips/{clip_id}.mp4` | Rendered clip. |
| `POST /api/jobs/{id}/clips/{clip_id}/adjust` | `{ "start": 12.0, "end": 30.0 }` → re-cut. |
| `POST /api/jobs/{id}/clips/{clip_id}/reject` | `{ "rejected": true|false }`. |
| `POST /api/jobs/{id}/export` | Zip the kept clips, returns a download URL. |

Interactive API docs are at `/api/docs`.

### Output layout

```
data/jobs/<job-id>/
  job.json              # status, transcript source, clips, scores, rationale, log
  source.*              # downloaded or uploaded source (needed for re-cutting)
  source*.vtt           # captions, when they existed
  clips/clip_01.mp4     # 1080x1920 H.264/AAC
  <job-id>-clips.zip    # after Export
```

The CLI deletes a downloaded YouTube source once the job finishes unless `--keep-sources` is
passed; the web app keeps it so clips can be re-cut. Local files are read in place and never
copied.

---

## Demo on a local sample

The synthetic 70s sample below needs no network. Real runs on a YouTube video and on a speech
clip are listed after it. YouTube is still unreliable from datacenter IPs (it sometimes answers
"Sign in to confirm you're not a bot"):

```bash
python scripts/make_sample.py                      # samples/sample.mp4 + samples/sample.vtt
python -m clipper clip samples/sample.mp4 --clips 3 --out demo-output

# with burned-in captions
BURN_CAPTIONS=1 python -m clipper clip samples/sample.mp4 --clips 1 --out demo-captions
```

Actual output of that run on this machine:

```
Transcript: captions:sample.vtt (14 cues)
Heatmap: 0 segment(s)
No LLM_API_KEY set; using heatmap + heuristics only
Clip 1: 1.00s-24.65s (23.6s), score 0.87
Clip 2: 31.00s-44.00s (13.0s), score 0.83
Clip 3: 44.00s-57.00s (13.0s), score 0.48
```

All three files are 1080×1920 (DAR 9:16), 30 fps, h264 + aac, durations inside the 12–45s
window, and each boundary lands on a caption sentence edge. The captioned run logs
`burning in 6 caption cue(s)` and produces a 23.6s 1080×1920 clip with white outlined captions
bottom-centre (this sample has cue timings only, so it exercises the fallback path).

### Verified real runs

Run on 2026-12-26 in this Linux sandbox.

**Real YouTube video** — `python -m clipper clip "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --clips 1 --out demo-real`:

```
Source ready: 213.0s
Transcript: captions:source.en-orig.vtt (43 cues)
Heatmap: 100 segment(s)
No LLM_API_KEY set; using heatmap + heuristics only
Clip 1: 32.87s-56.54s (23.7s), score 0.29
Rendered clip_01.mp4 (23.7s, 9:16)
  signals: heatmap=0.23, heuristics=0.39
```

**Real speech, no captions** — `faster-whisper` (model `tiny`, with `av<19`) on a 27s video whose
audio is four public LibriSpeech sample clips, with `BURN_CAPTIONS=1`:

```
Transcript: whisper:tiny
Clip 1: 0.58s-20.03s (19.4s), score 0.11
Clip 1: burning in 14 caption cue(s)
```

That run produced 54 word timings, 4 words per caption line (the widest line measured 813 px of
the 920 px safe width), and the burned frame at 7.0s shows `ladled out in thick,`, which matches
its 6.96–8.20s cue.

**Not verified here:** the LLM signal against a live endpoint (no key was used in the sandbox),
and videos that need a signed-in account.

---

## Tests

```bash
python -m pytest
```

Covers, with no network access:

- URL validation across watch/youtu.be/shorts/embed/live/bare-ID shapes and rejects;
- caption parsing (VTT/SRT, cue settings, markup, rolling auto-caption duplicates) and
  sentence grouping;
- signal blending/renormalisation, heatmap weighting, heuristic scoring, LLM JSON parsing
  (fenced, bare list, invalid entries, non-JSON), de-duplication, spacing and caps;
- boundary snapping: sentence alignment, laughter tail, front-only trimming, minimum-length
  extension, duration invariants, silence/word fallbacks;
- the pipeline against mocked ingest/transcript/render, including a failed ingest, the
  English-only subtitle request and a quota-limited LLM (non-fatal);
- caption cue building (word-timing chunks, clip clamping, ordering, cue-timing fallback),
  ASS output/escaping, every highlight style, the `CAPTION_*` settings and their defaults, the
  `BURN_CAPTIONS` flag, frame-width line wrapping at larger font sizes, and a real render that
  proves captioned pixels differ from an uncaptioned render;
- the web API with a stubbed worker: create → poll → clip file → adjust → export → reject;
- one real ffmpeg render asserting a 1080×1920 output.

---

## Errors

Failures carry a code, a message and a hint (rendered in both CLI and UI); nothing crashes on
bad input.

| Code | Meaning |
| --- | --- |
| `invalid_url` | Not a YouTube video link (or no source provided). |
| `video_unavailable` | Private, removed, age-restricted or region-locked video. |
| `bot_check` | YouTube challenged the datacenter IP; use a normal connection or `YT_COOKIES_FILE`. |
| `download_failed` | Network/yt-dlp failure; the log has the underlying message. |
| `no_transcript` | No captions and no speech-to-text available (or no speech found). |
| `video_too_short` | Shorter than `MIN_CLIP_SECONDS`. |
| `no_candidates` | Nothing scored high enough to clip. |
| `render_failed` | ffmpeg failed or the clip is invalid. |
| `llm_unavailable` / `llm_quota` | The LLM signal failed; the job continues without it and logs that. |

## Limitations

- **YouTube bot checks.** From datacenter/VPN IPs YouTube often refuses downloads. Run from a
  normal connection, or point `YT_COOKIES_FILE` at cookies for an account you may use. The
  project deliberately does not implement IP rotation or other circumvention.
- Clip selection is heuristic (plus an optional model). It is a review tool: watch the clips
  before publishing.
- Captions are always white bold and bottom-centre; size, bottom margin, words per line and the
  highlight style are configurable (`CAPTION_*`), but there is no per-word highlighting, font
  choice or colour control. Line wrapping needs word timings: transcripts that only have cue
  timings use each cue as one line, as the source wrote it.
- Cropping is centred (no face tracking).
- English captions and English-oriented heuristics; other languages rely on the model signal.
- Jobs live on local disk; there is no database, queue or multi-user isolation.

## Project layout

```
clipper/
  __main__.py     CLI: clip / serve / doctor
  config.py       env + .env configuration, platform caps
  errors.py       error taxonomy (code/message/hint)
  youtube.py      URL validation
  ingest.py       yt-dlp download or local file, error mapping
  transcript.py   VTT/SRT parsing, transcription, sentence spans
  detect.py       heatmap, heuristics, LLM signal, blending, selection
  boundaries.py   sentence/silence/word snapping and duration window
  captions.py     caption cue building, ASS writer, ffmpeg filter, bundled font
  fonts/          DejaVuSans-Bold.ttf used for burned-in captions
  render.py       ffmpeg probe, silence detection, 9:16 render, zip
  pipeline.py     job orchestration
  web/app.py      FastAPI endpoints
  web/static/     single-page review UI
scripts/make_sample.py  synthetic demo source
tests/                  pytest suite
```
