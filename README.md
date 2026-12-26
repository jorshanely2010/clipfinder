# ClipFinder

Paste a YouTube link or upload a local video. ClipFinder finds moments worth clipping and
renders them as 9:16 vertical clips, each with a score, a short reason and its source
timestamps. You review the clips in a small web UI, trim or reject them, and export the ones
you keep for TikTok, Reels or Shorts.

> **Clip only what you own or have permission to reuse**, and follow the platform's terms.
> This project does not bypass DRM, paywalls, logins or other access controls.

---

## How it works

```
URL / file ─► ingest (yt-dlp or file) ─► transcript (captions, else speech-to-text)
           ─► moment detection (3 signals blended) ─► boundary snapping ─► 9:16 render ─► review UI
```

**Moment detection** uses up to three signals and rescales their weights over the signals that
exist. The tool works without an API key and on videos that have no heatmap. `SKIP_LLM=1` turns
the model off for a run even when a key is set. The job log then records
`Skipping transcript model: ...` and the job uses the other signals.

| Signal | Weight | Source |
| --- | --- | --- |
| `heatmap` | 0.35 | YouTube "most replayed" curve (from yt-dlp's info JSON) |
| `transcript_llm` | 0.45 | An OpenAI-compatible chat model reading the timestamped transcript |
| `heuristics` | 0.20 | Laughter markers, exclamations, questions, intensity words, speech density |

Candidate moments come from all three sources. They are deduplicated (more than 40% overlap is
a duplicate), spaced (one per 60s when the video allows it, relaxed to 30s or 0s for short
videos) and capped at the requested clip count.

**Boundaries** are chosen so a clip starts where a thought starts and ends after the payoff:

1. the start moves back to the start of the sentence it lands in (up to 6s). If that is not
   possible, it moves to a word start or the end of a silence;
2. the end moves forward to the end of the payoff sentence (up to 8s), plus a short tail when
   the sentence contains laughter;
3. the platform duration window is enforced by trimming the **front** only, so the punchline is
   not lost. A window that is too short is extended to the next sentence end;
4. if a finished clip would repeat more than 40% of an earlier clip, its start moves past that
   clip. If too little distinct material remains, the clip is dropped.

**Rendering** uses ffmpeg (`scale=…:force_original_aspect_ratio=increase` plus a centre `crop`)
to write H.264/AAC MP4 at 1080×1920, 30 fps, `+faststart`. If ffmpeg is not on `PATH`, the
binary from `imageio-ffmpeg` is used. No root install is needed.

**Captions** are optional and off by default (`BURN_CAPTIONS=1` or `--captions`). When they are
on, each clip gets an ASS subtitle file built from the transcript. Word timings are grouped into
short lines (4 words / 3.5s by default) and timed against the clip. When the transcript has cue
timings only (YouTube captions, no speech-to-text), those cues are used as they are. libass
draws the captions at 1080×1920 in the bundled DejaVu Sans Bold: white text with a black
outline, 300px above the bottom edge. Because the font is bundled, captions do not depend on
fonts installed on the machine. `CAPTION_FONT_SIZE`, `CAPTION_MARGIN_V`, `CAPTION_MAX_WORDS` and
`CAPTION_HIGHLIGHT` set the size, bottom margin, words per line and highlight style (see the
config table). Lines also wrap to the frame width, measured from the bundled font's letter
widths. A larger font size gives fewer words per line and no text past the edge. The subtitle
files go to a temporary directory and are removed after each render.

---

## Requirements

- Python **3.11+**
- `ffmpeg` on `PATH`. It is not required: `imageio-ffmpeg` ships a binary, and caption burning
  needs an ffmpeg with libass, which system builds and the bundled binary both have.
- Python packages from `requirements.txt`
- No font install: captions use the bundled DejaVu Sans Bold (`THIRD_PARTY_LICENSES.md`)
- Optional: `faster-whisper` for videos without captions. Install it with `av<19`; av 19 breaks
  audio decoding in faster-whisper 1.2.1.
- Optional: an OpenAI-compatible LLM endpoint and key

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install faster-whisper "av<19"  # optional transcript fallback (av 19 breaks faster-whisper 1.2.1)
cp .env.example .env                # then edit if you have an LLM key
```

`pip install -e .` is optional. It adds a `clipper` console script; all commands below work as
`python -m clipper` from the repository root.

Check the toolchain:

```bash
python -m clipper doctor
python -m clipper doctor --check-url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

## Configuration

All settings come from environment variables. A `.env` file in the project root is read at
startup and is gitignored. See `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_API_KEY` | not set | Enables the transcript-model signal. Without it the pipeline runs heatmap + heuristics only. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible `/chat/completions` endpoint. |
| `LLM_MODEL` | `gpt-4o-mini` | Model name passed through to that endpoint. |
| `LLM_TIMEOUT` | `60` | Seconds per request. |
| `SKIP_LLM` | `0` | Set to `1` to skip the transcript model even when `LLM_API_KEY` is set. The job log then says the transcript model was skipped, and the job uses the heatmap and heuristics only. |
| `CLIPS_PER_VIDEO` | `3` | Default maximum clips per video (1-10 in the UI). |
| `MIN_CLIP_SECONDS` | `12` | Shortest clip. |
| `MAX_CLIP_SECONDS` | `45` | Longest clip, further capped by the platform profile. |
| `PLATFORM` | `tiktok` | `tiktok` (60s cap), `reels` (90s), `shorts` (60s). |
| `BURN_CAPTIONS` | `0` | Burn the transcript into the rendered clips as captions. |
| `CAPTION_FONT_SIZE` | `58` | Caption text size, in the 1080×1920 render space. Lines wrap to the frame width, so larger sizes show fewer words per line. |
| `CAPTION_MARGIN_V` | `300` | Pixels between the captions and the bottom edge (keeps clear of platform UI). |
| `CAPTION_MAX_WORDS` | `4` | Words per caption line (1-10); the character cap scales with it. |
| `CAPTION_HIGHLIGHT` | `outline` | How captions stand out: `outline` (black edge + shadow), `shadow`, `box` (translucent box), `none`. |
| `HEATMAP_WEIGHT` / `LLM_WEIGHT` / `HEURISTIC_WEIGHT` | `0.35` / `0.45` / `0.20` | Signal blend. |
| `DATA_DIR` | `data` | Where job directories live. |
| `WHISPER_MODEL` | `tiny` | faster-whisper model size. |
| `FFMPEG_PATH` | not set | Force a specific ffmpeg binary. |
| `MAX_SOURCE_HEIGHT` | `720` | Download height cap for the source video. |
| `YT_COOKIES_FILE` | not set | Optional Netscape cookies file for videos that require sign-in. |
| `KEEP_SOURCES` | `false` | Keep downloaded sources (CLI also has `--keep-sources`). |
| `MAX_UPLOAD_MB` | `2048` | Largest video or caption file the web UI accepts. A larger upload gets HTTP 413 with the `file_too_large` error. |

Keys are read on the server only. Nothing is sent to the browser, and `.env` is gitignored.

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
| `--clips N` | Maximum clips (1-10). |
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

The page accepts a YouTube link **or** a video upload (with an optional `.vtt`/`.srt` sidecar).
It shows live progress, then each clip with an inline 9:16 preview, its score, rationale, signal
breakdown and boundary notes. You can trim a clip by editing its start and end and pressing
**Re-cut**, reject clips you do not want, and export the kept clips as a ZIP. Caption burning is
a server setting (`BURN_CAPTIONS`). The line under the form shows whether it is on, and a re-cut
burns the captions again for the new window.

API (all JSON except the clip files):

| Endpoint | Purpose |
| --- | --- |
| `POST /api/jobs` | Multipart form: `url` or `file`, optional `captions`, `platform`, `clips`. |
| `GET /api/jobs/{id}` | Job status, log, clips and errors. |
| `GET /api/jobs/{id}/clips/{clip_id}.mp4` | Rendered clip. |
| `POST /api/jobs/{id}/clips/{clip_id}/adjust` | `{ "start": 12.0, "end": 30.0 }` re-cuts the clip. |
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

The CLI deletes a downloaded YouTube source when the job finishes unless `--keep-sources` is
passed. The web app keeps it so clips can be re-cut. Local files are read in place and are not
copied.

---

## Demo on a local sample

The synthetic 70s sample below needs no network. Real runs on a YouTube video and on a speech
clip follow it. YouTube is still unreliable from datacenter IPs (it sometimes answers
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

All three files are 1080×1920 (DAR 9:16), 30 fps, h264 + aac, with durations inside the 12 to
45s window. Each boundary lands on a caption sentence edge. The captioned run logs
`burning in 6 caption cue(s)` and writes a 23.6s 1080×1920 clip with white outlined captions at
bottom centre. This sample has cue timings only, so it uses the fallback path.

### Verified real runs

Run on 2026-12-26 in this Linux sandbox.

**Real YouTube video.** Command:
`python -m clipper clip "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --clips 1 --out demo-real`

```
Source ready: 213.0s
Transcript: captions:source.en-orig.vtt (43 cues)
Heatmap: 100 segment(s)
No LLM_API_KEY set; using heatmap + heuristics only
Clip 1: 32.87s-56.54s (23.7s), score 0.29
Rendered clip_01.mp4 (23.7s, 9:16)
  signals: heatmap=0.23, heuristics=0.39
```

**Real speech, no captions.** `faster-whisper` (model `tiny`, with `av<19`) on a 27s video whose
audio is four public LibriSpeech sample clips, with `BURN_CAPTIONS=1`:

```
Transcript: whisper:tiny
Clip 1: 0.58s-20.03s (19.4s), score 0.11
Clip 1: burning in 14 caption cue(s)
```

That run produced 54 word timings and 4 words per caption line; the widest line measured 813 px
of the 920 px safe width. The burned frame at 7.0s shows `ladled out in thick,`, which matches
its 6.96-8.20s cue.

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
- the pipeline against mocked ingest, transcript and render, including a failed ingest, the
  English-only subtitle request, a quota-limited LLM (non-fatal), `SKIP_LLM` skipping the
  model when a key is set, and the web upload size limit;
- caption cue building (word-timing chunks, clip clamping, ordering, cue-timing fallback),
  ASS output/escaping, every highlight style, the `CAPTION_*` settings and their defaults, the
  `BURN_CAPTIONS` flag, frame-width line wrapping at larger font sizes, and a real render that
  shows captioned pixels differ from an uncaptioned render;
- the web API with a stubbed worker: create, poll, clip file, adjust, export and reject;
- one real ffmpeg render that asserts a 1080×1920 output.

---

## Errors

Failures carry a code, a message and a hint. Both the CLI and the UI show them, and bad input
does not crash the app.

| Code | Meaning |
| --- | --- |
| `invalid_url` | Not a YouTube video link (or no source provided). |
| `video_unavailable` | Private, removed, age-restricted or region-locked video. |
| `bot_check` | YouTube challenged the datacenter IP; use a normal connection or `YT_COOKIES_FILE`. |
| `download_failed` | Network or yt-dlp failure; the log has the underlying message. |
| `no_transcript` | No captions and no speech-to-text available (or no speech found). |
| `video_too_short` | Shorter than `MIN_CLIP_SECONDS`. |
| `no_candidates` | Nothing scored high enough to clip. |
| `render_failed` | ffmpeg failed or the clip is invalid. |
| `file_too_large` | A web upload is larger than `MAX_UPLOAD_MB`. |
| `llm_unavailable` / `llm_quota` | The LLM signal failed; the job continues without it and logs that. |

## Limitations

- **YouTube bot checks.** YouTube often refuses downloads from datacenter or VPN IPs. Run from
  a normal connection, or point `YT_COOKIES_FILE` at cookies for an account you may use. The
  project does not implement IP rotation or other ways around this block.
- Clip selection is heuristic (plus an optional model). It is a review tool: watch the clips
  before publishing.
- Captions are always white, bold and at bottom centre. Size, bottom margin, words per line and
  the highlight style are configurable (`CAPTION_*`), but there is no per-word highlighting,
  font choice or colour control. Line wrapping needs word timings: transcripts that only have
  cue timings use each cue as one line, as the source wrote it.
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
