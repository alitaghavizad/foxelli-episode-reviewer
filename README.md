# Episode Reviewer

Upload a microdrama episode (vertical video, 1-2 minutes) and get a list of timecoded issues: character consistency,
continuity, visual defects, audio and story. Select an issue to jump the player to that moment.

The full design is in [SPEC.md](SPEC.md). Short version:

1. **Strategist pass (the core).** Gemini writes notes the way Foxelli's strategists do: clarity, shot choice, pacing,
   performance and voice, continuity, story, concrete edits. Four calls per episode: two video passes with different
   lenses (viewer clarity; performance and look) over 90 s windows, a blind-viewer pass over one frame per shot with no
   series context, and an audio-only pass. They get the measured shot timeline, a few real strategist notes as style
   examples, and optionally the series bible and cast images. The list is capped to a realistic density.
2. **Detectors (evidence).** Shot segmentation, face and outfit consistency, lighting and layout jumps, glitches,
   loudness, abrupt cuts, voice change, lip-sync. Their findings go to the model as hints and are also verified on
   image evidence and reported as technical defects.
3. **Why:** Foxelli's 143 example notes are mostly editorial (about 85%), not defects (about 15%). See SPEC section 19.

## Status

Built and containerised. Evaluated on Foxelli's examples (SPEC sections 20 and 21): about 8% of the strategists'
notes matched by meaning under a strict judge, about 14% under a lenient one, at about $0.27 to $0.41 per cut.
Not yet deployed. See "Known gaps" below.

## Run locally (no key, no network calls)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r backend\requirements-dev.txt
.\.venv\Scripts\python scripts\fetch_models.py          # detector model files, once
$env:EPISODE_VISION = "mock"                             # offline reviewer, no key needed
cd backend
..\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000. Requires `ffmpeg` and `ffprobe` on the PATH.

With `EPISODE_VISION=gemini` (the default) the page asks for a Gemini API key and the server calls Gemini with it.

Command line, offline:

```powershell
cd backend
..\.venv\Scripts\python -m app.cli path\to\episode.mp4
```

## Tests and evaluation

```powershell
cd backend
..\.venv\Scripts\python -m pytest -q                     # 36 tests, offline
..\.venv\Scripts\python -m app.synth ..\eval\data\synthetic   # regenerates the synthetic episode
cd ..
.\.venv\Scripts\python eval\run_eval.py eval\data\synthetic
```

`eval/run_eval.py` scores every `*.mp4` that has a sibling `<name>.notes.json` (strategist notes: timecode, category,
description, severity; timecodes may be `12.5`, `0:12` or `0:00:12.5`). It reports recall, false positives, timecode
error, cost, time and peak memory. Flags: `--baseline` (the standard whole-video prompt), `--ablate visual|audio|story|model`,
`--lenient` (ignore category), `--client gemini` (real model, needs `GEMINI_API_KEY`).

The synthetic episode has known defects, so its 5/5 result checks the plumbing only.

Foxelli's real examples (confidential, git-ignored) live in `microdrama-review-examples/` and are scored per cut:

```powershell
.\.venv\Scripts\python scripts\build_style_bank.py microdrama-review-examples   # few-shot style notes, once
$env:GEMINI_API_KEY = "<your key>"
.\.venv\Scripts\python eval\run_eval.py microdrama-review-examples --examples --client gemini --judge gemini --series --only "<part of a cut name>"
```

`--judge gemini` matches a prediction to a note only if they are close in time (`--window`, default 3 s) and a model
judges they describe the same issue; the summary also reports the time-window-only recall. The style examples exclude
the series being scored, so the score does not leak. `eval/analyze_examples.py` gives offline statistics (no model).

## Key handling

The visitor's key is kept in `sessionStorage`, sent in the `X-Api-Key` header, held in memory for one job and never
written to disk, logged or returned. A logging filter redacts anything shaped like a Gemini key. Tests assert the key is
absent from responses, job state, logs and files.

## Configuration

- `config/models.yaml`: model ids, prices (placeholders, verify), token assumptions, cost cap and limits.
- `config/thresholds.yaml`: every detector threshold. These are starting values to be tuned on real episodes.
- Environment: `EPISODE_VISION` (`gemini` or `mock`), `EPISODE_JOBS_DIR`, `EPISODE_RATE_PER_MIN`, `EPISODE_MODELS_DIR`.

## Container

`docker build -t episode-reviewer:dev .` builds it (Python 3.13). `APP_MEM_LIMIT=2g docker compose up --build` runs it
with a memory limit; `--profile https` adds Caddy for the server. Measured on the 22 s synthetic episode: peak 450-530 MB,
no out-of-memory kill at 2 GB or 4 GB. A realistic 2-minute episode still needs measuring (SPEC section 17).

## Live deployment

Running at https://13-62-133-37.sslip.io (one `t3.medium` in AWS `eu-north-1`, Caddy for HTTPS with a free sslip.io
name, the app in Docker). Measured peak memory for a 210 s 1080p episode: about 1.2 GiB. Port 22 is closed; the server
is managed through AWS Systems Manager.

```bash
docker build -t episode-reviewer:dev .
bash infra/aws-up.sh      # first time: ECR repo, role, security group, Elastic IP, instance (all tagged project=foxelli)
bash infra/aws-push.sh    # later: push a new image and restart the app on the server
bash infra/aws-down.sh    # remove everything the first script created
```

The server keeps no secrets. Visitors paste their own Gemini key; it is never stored or logged. The default
reviewer is the cheap single call (`config/models.yaml`: `lenses`, `frames_pass`, `audio_pass`).

## Known gaps

- Detector thresholds are untuned: there is no real data yet.
- Real-API results so far are on a synthetic episode with no faces, so character and prop checks were not exercised.
- The whole-video prompt (the "standard approach") is unstable: on the same synthetic episode it returned one finding
  on one call and none on the next.
- Lip-sync, hand and face-distortion checks use MediaPipe heuristics and have only been smoke-tested without real faces.
- Voice-change detection is a lightweight spectral heuristic, not a speaker-embedding model.
- No speech transcript yet (the story pass gets speech timings only).
- Memory and time on a realistic 2-minute episode (SPEC section 17) still to do. A review took 40-66 s, mostly model latency.
- The tool reproduces plausible strategist-style notes, but few match the actual notes: see SPEC sections 20 and 21.

