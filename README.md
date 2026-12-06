# shorts-pipeline

Turn a long YouTube/Twitch VOD into vertical (9:16) shorts: download → find
highlight moments → cut and reframe each one.

## Setup

Requires **ffmpeg** installed and on your PATH (`ffmpeg -version` to check),
plus Python 3.9+.

```bash
pip install -r requirements.txt
```

`opencv-python-headless` is only needed if you want `--crop smart` (basic
face-aware cropping). Without it, `--crop smart` silently falls back to a
centered crop.

## Usage

### Fully automatic (audio-energy highlight detection)

```bash
python pipeline.py --url "https://www.youtube.com/watch?v=XXXXXXXX" \
    --mode auto --count 6 --clip-length 45 --crop smart
```

This downloads the VOD, scans the audio track for the loudest moments
(laughter, yelling, big reactions, music stings, etc. all register as volume
spikes), picks the `--count` loudest moments that are at least `--min-gap`
seconds apart, and cuts each into a `--clip-length`-second vertical clip.

### Manual timestamps

If you already know which moments you want, skip detection:

```json
// timestamps.json
[
  { "start": "1:23", "end": "2:10" },
  { "start": "14:05", "end": "14:40" }
]
```

```bash
python pipeline.py --url "https://www.youtube.com/watch?v=XXXXXXXX" \
    --mode manual --timestamps timestamps.json --crop center
```

Timestamps accept `SS`, `MM:SS`, or `HH:MM:SS`.

### Output

Clips land in `shorts_out/short_01.mp4`, `short_02.mp4`, ... at 1080x1920.

## How it works

- **`download.py`** — wraps `yt-dlp` to grab the best mp4 video+audio.
- **`highlights.py`** — runs ffmpeg's `astats`/`ametadata` filters to get a
  per-second loudness track, then picks the loudest, well-spaced peaks as
  candidate clips. This is a volume-spike heuristic, not a transcript-aware
  "understands the joke" detector — treat its picks as a solid first pass to
  review, not a final cut.
- **`reframe.py`** — cuts each clip and crops it to 9:16. `--crop smart` runs
  OpenCV's bundled frontal-face Haar cascade on a few sampled frames per clip
  and averages the detected face position to choose a better (but still
  static, non-tracking) crop x-offset than a plain center crop.

## Running it on GitHub Actions (free)

A ready-made workflow is included at `.github/workflows/shorts.yml`. It runs
the whole pipeline on GitHub's hosted runners and hands you back the clips as
a downloadable artifact — no server to manage.

**Setup:**
1. Push this folder to a GitHub repo (a **public** repo is simplest — standard
   runner minutes are free and unlimited there; private repos get 2,000 free
   minutes/month on the Free plan, which is still plenty for occasional runs).
2. Go to the repo's **Actions** tab. GitHub may ask you to confirm you want
   workflows enabled for the repo — approve it.
3. Click into **Shorts Pipeline** in the left sidebar, then **Run workflow**.
4. Fill in the inputs:
   - `url` — the VOD link (required)
   - `mode` — `auto` or `manual`
   - `clip_length` / `count` — only used in auto mode
   - `crop` — `center` or `smart`
   - `timestamps` — only used in manual mode; paste a JSON array like
     `[{"start":"1:23","end":"2:10"}]`
5. Run it. When the run finishes, open it and scroll to **Artifacts** at the
   bottom of the run summary page — download the zip, which contains your
   `short_01.mp4`, `short_02.mp4`, etc.

**Things to know:**
- Each run is a fresh machine — nothing persists between runs (that's fine
  here since the pipeline downloads what it needs each time).
- Artifacts are kept for 3 days by default (see `retention-days` in the
  workflow file) — download them before then, or bump that number.
- Artifact storage counts against your plan's quota (500 MB on the Free
  plan, shared with Actions cache and GitHub Packages) — if you're
  processing long streams into many/large clips, download and delete old
  artifacts promptly, or reduce `count`/`clip_length` per run.
- Standard runners give you 2 vCPUs and ~7 GB RAM — plenty for this
  pipeline, but a very long VOD (multi-hour) will take a while to download
  and encode; the job has a generous 350-minute timeout, adjust if needed.
- `--crop smart` needs opencv, which is in `requirements.txt` — it'll just
  work in Actions, no extra setup.

## Known limitations / things to extend

- Highlight detection is audio-loudness only. For better picks, you could
  swap in a transcript-based approach (e.g. Whisper) and look for
  keywords/laughter instead of just volume.
- The "smart" crop picks **one** crop window per clip (based on average face
  position across a few sampled frames) rather than tracking a moving subject
  frame-by-frame. For talking-head content that mostly stays in place this is
  usually fine; for fast-moving gameplay/action you may want true frame-by-
  frame tracking (e.g. the techniques used by tools like ClipsAI).
- No auto-posting step is included. Once you're happy with the clips in
  `shorts_out/`, a tool like `postiz` (open-source social scheduler) is a
  reasonable next piece to wire in — but that needs your own API
  keys/accounts configured, so it's left out of this script rather than
  guessed at.
- yt-dlp occasionally needs updating (`pip install -U yt-dlp`) when sites
  change their delivery format.
