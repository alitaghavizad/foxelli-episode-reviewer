# Spec: AI Episode Reviewer for Microdramas

Status: draft v1. Source: Foxelli take-home brief (`AI_Episode_Reviewer_Test_Task.pdf`) plus design discussion.

## 1. Goal

Upload one microdrama episode (vertical video, 1-2 min, AI-generated shots, nothing else supplied). Return a list of issues a content strategist would flag. Each issue has:

| Field | Value |
|---|---|
| `timecode` | start time in seconds (optional `end`) |
| `category` | `character_consistency`, `continuity`, `visual_defect`, `audio`, `story` |
| `description` | exactly one sentence |
| `severity` | `critical` or `minor` |

The review is shown next to the video player. Selecting an issue seeks the player to its timecode.

**Success is measured against the strategist's notes** (baseline: about 20% found). Scoring axes: issues found, false positives, approach, timecode accuracy, cost and speed. Extra credit for matching `audio` and `story` notes.

**Non-goals:** accounts, versioning, note editing, UI polish.

## 2. Core design principle

Do not ask a model to "watch the video". Use cheap, deterministic detectors to **find candidates with high recall**. Use a vision model as a **judge with high precision** on small, high-resolution evidence. Compare every shot against an episode-wide **bible**, not only the previous frame.

## 3. Model decision

**Primary provider: Google Gemini, Flash tier for bulk work, Pro tier optional for verification.**

Reasons:
- Accepts video and audio natively in one call, which covers the story and audio passes.
- Accepts multiple images per request, which the pairwise comparison and verification steps need.
- Cheapest per image and per second among the frontier vision models, which matters for the cost axis and for a user paying with their own key.
- One provider means one API-key field in the UI.

Caveats to resolve at build time (not verified by me):
- Exact current model IDs and prices change often. Put them in `config/models.yaml`, never hardcode them. Check the official [Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) before wiring.
- The search I ran found no trustworthy head-to-head video benchmark for Gemini vs Claude vs GPT. The choice rests on native video+audio support and cost. Settle it with a measured bake-off: run the verification step on the 3 example episodes with 2-3 models and keep the best precision/cost.
- Keep a thin `VisionClient` interface so the model can be swapped by config.

## 4. Architecture

**Decision: one small EC2 instance in the owner's AWS account runs everything** (frontend, API and pipeline). This replaces the Lambda design. It removes the 6 MB payload limit, the 15-minute timeout and the streaming workarounds, and keeps the original simple shape.

```
Browser --HTTPS--> Caddy (reverse proxy, automatic certificate)
                     |--> static frontend files
                     |--> FastAPI (uvicorn): upload, review job, SSE progress, result JSON
                          local disk (EBS): per-job temp dir, deleted after the job
Gemini API <-- called from the instance with the visitor's key
```

- **Instance:** Linux, x86 (t3) or Arm (t4g). Size is the key decision, see below.
- **Stack:** Docker Compose with two containers (Caddy and the app), or the app under systemd plus Caddy. ffmpeg and model weights are installed once on the instance, not re-downloaded per request.
- **HTTPS and name:** Caddy gets a free certificate from Let's Encrypt. It needs a hostname that points at the instance. Use a domain you own, or a free dynamic-DNS or IP-based name (sslip.io or DuckDNS). Verify that your chosen name works with Let's Encrypt.
- **Jobs:** in-process queue, **one review at a time** (memory). A second visitor gets "busy, retry in a minute" with a queue position. Upload size and video length are capped in Caddy and in the API.
- **Progress:** SSE from FastAPI, proxied by Caddy (disable response buffering for that route).
- **Storage:** nothing persistent. Uploads and frames live in a per-job temp dir and are deleted on completion; a startup and hourly sweep removes leftovers.
- **Frontend:** small React + Vite app (or plain HTML + JS), built to static files served by Caddy.
- **Infrastructure as code:** a short user-data script or Terraform/CloudFormation so the instance can be rebuilt from scratch.

### Hostname and sizing decisions
- **AWS account (decided):** Paid plan, so the account does not close at the end of a free period. Remaining credits pay for the instance until they expire, after which normal pricing applies. Credits as read from the Billing console on 2026-11-26: total available $152.14, estimated remaining $140.80 (the console estimate updates about every 24 hours). Five active credits; the three visible ones expire on 2027-08-25 (the other two were not in view, so confirm their dates). Set the budget alert below the remaining balance. A 4 GB instance left on all the time (about $25-35 a month, unverified) would use the credits in roughly 4-5 months, which is why stopping it when idle matters.
- **Hostname (decided):** a free name. Use sslip.io (a name derived from the instance's IP, for example `1-2-3-4.sslip.io`) or a free DuckDNS subdomain. Caddy obtains the certificate for it. Attach an Elastic IP so the name does not change when the instance restarts. Check Let's Encrypt rate limits for shared free domains before relying on one.
- **Instance size (deferred, decided by measurement):** build and run the app locally first, record peak memory and time per stage on real episodes (section 17), then choose the smallest instance that fits with headroom. Until then, plan for 4 GB.

### Instance size and cost (verify prices on the AWS pricing page)
The full pipeline needs about 4 GB RAM at peak. Options:
- **t3.medium or t4g.medium (4 GB):** the safe choice. Roughly $25-35 a month if left on all the time (my estimate, not verified). Arm (t4g) is cheaper, but check that every Python wheel and model runtime has an Arm build.
- **t3.small or t4g.small (2 GB):** roughly $12-17 a month. Only works if the pipeline is trimmed: shot-by-shot processing, tiny Whisper model, small image batches, plus a swap file. Measure first.
- **t3.micro or smaller (1 GB):** too small for this pipeline, even with swap.
- **New-account credits:** accounts created on or after 15 July 2025 get a Free plan with $100-200 in credits, which would cover a 4 GB instance for several months, but the account closes after about 6 months unless converted to Paid. Older accounts use the legacy free tier, which only covers the 1 GB size. Check the Billing console.
- **Cost control by switching off:** the instance does not need to run all the time. Stop it when not in use and start it for the review window. A stopped instance still bills for its disk (a few dollars a month at 30 GB or less) and for a public IPv4 address if one is attached.
- **Extras to remember:** public IPv4 addresses are billed hourly (a few dollars a month), outbound data beyond the free allowance is billed, and EBS disk is billed. Use a small gp3 disk (20-30 GB).

### Guards
- AWS Budgets with a low threshold (for example $20) and email alerts.
- Security group: ports 80 and 443 open to the world. No SSH from the internet; use AWS Systems Manager Session Manager, or SSH restricted to your own IP.
- Rate limit per IP and a global concurrency of 1 in the app. Cap upload size.
- Automatic OS security updates on. IMDSv2 required.
- No logging of keys or video content. Rotate logs.
- Snapshot or script the setup so a broken instance can be rebuilt in minutes.

## 5. Bring-your-own-key design

Goal: the live app costs the owner almost nothing. The visitor pays for their own model calls.

1. A required **API key** input on the upload page, with a "get a key" help link.
2. The key is stored in `sessionStorage` only (gone when the tab closes). Never in `localStorage`, cookies, URLs or query strings.
3. The key is sent per request in the `X-Api-Key` header over HTTPS to the EC2 instance.
4. The server holds the key in memory for the lifetime of the job only. It never logs it, never writes it to disk, and redacts it from errors and exceptions. State this in the UI and the README.
5. **Before running:** show an estimated cost and duration from the video length and the configured prices. The user confirms.
6. **After running:** show actual token usage and cost, and per-stage timing.
7. **Hard cost cap:** a configurable per-review limit (frames, candidates, tokens). When reached, the pipeline degrades (fewer verifications) instead of failing, and says so in the result.
8. **Evaluator access (decided):** no server-side key and no access code. Foxelli pastes a Gemini key into the page like any other user. The owner now has a Gemini billing account, so a dedicated key for Foxelli with a small budget is possible.
   - The default per-review cost cap is about $0.25, so a $2 budget covers at least 8 reviews. The estimate on the page makes this visible, and a running session total is kept in `sessionStorage`.
   - Create the key in a dedicated Google Cloud project used for nothing else. Budget alerts in Google Cloud do not stop spending by themselves, so also set a quota limit so $2 is a real ceiling. Check what Google currently offers for hard caps.
   - Revoke the key after the review period.

## 6. Pipeline

Each stage has defined inputs and outputs so it can be built and tested alone.

### Stage 0: Ingest
- Validate type, size, duration. Probe with ffprobe (fps, resolution, duration, audio track).
- Extract the audio track (16 kHz mono wav) and a downscaled proxy for detection.

### Stage 1: Shot segmentation
- Detect cuts (PySceneDetect, or a TransNet-style model if the first misses AI-generated hard cuts).
- Output `shots[]`: `{id, start, end}`.
- Take 2-3 keyframes per shot (first, middle, last, at full resolution). Add dense frames later only where a detector asks.

### Stage 2: Episode bible
- Detect and track faces per shot. Cluster face embeddings across all shots into **characters**.
- Per character, per shot: face embedding, hair and outfit descriptors (crop embedding plus a short model-written description), age estimate.
- Per shot: location and lighting descriptors (colour statistics plus embedding), detected objects and their positions.
- Output: `bible = {characters[], locations[], props[]}` with per-shot instances.
- The bible is the shared memory. Every later comparison reads from it, so shot 11 is compared with shot 3 directly.

### Stage 3: Candidate detectors (recall)
Each detector emits `candidate = {t, category, evidence_frames[], score, detector}`.

| Detector | Method | Category |
|---|---|---|
| Face drift | Cosine distance between face embeddings of the same character across shots | character_consistency |
| Outfit / hair change | Crop-embedding distance, within the same character cluster | character_consistency |
| Prop jump | Tracked object appears, disappears or moves across a cut | continuity |
| Lighting / time of day | Brightness and colour statistics, plus embedding jump across a cut | continuity |
| Hands | Hand landmarks; wrong finger count, impossible pose | visual_defect |
| Face distortion | Landmark sanity checks, face-region sharpness | visual_defect |
| On-screen text | OCR confidence and garbled-string heuristics | visual_defect |
| Temporal glitch | Frame difference, optical flow and embedding jitter within a shot; spikes trigger dense sampling | visual_defect |
| Lip-sync | Mouth-openness (landmarks) vs speech energy correlation; heavier option: SyncNet | visual_defect |
| Voice change | Speaker embedding per speech segment; linked to face cluster; flag same character with different voice | audio |
| Loudness | Per-shot loudness (ffmpeg ebur128); jumps above a threshold | audio |
| Audio cut / gap | Discontinuity at cut points; speech expected (talking face) but absent | audio |
| Story | Transcript + shot list + cut rate sent to an LLM: hook in first ~3 s, slow stretches, cliffhanger | story |

### Stage 4: Verification (precision)
- For each candidate, build a small evidence packet: high-resolution crops, plus the matching crop from the compared shot, plus the bible entry.
- Ask the vision model a closed question: "Is this a real defect a strategist would flag? Answer yes/no, confidence, one-sentence description, severity."
- Batch candidates per request to cut cost. Use structured output (JSON schema).
- Drop `no` and low-confidence results. Count dropped candidates for the write-up.
- A whole-episode pass (Gemini video+audio) acts as a **second opinion** and as a net for issue types no detector covers. Its findings enter the same candidate pool and go through verification.

### Stage 5: Merge and rank
- Cluster notes within a time window (about 1.5 s) and the same category. Keep the best.
- Assign severity: `critical` for defects that break the story or are plainly visible, `minor` otherwise. Calibrate the rule from the strategist examples.
- Order by time. Cap the total list length (configurable) so false positives stay low.
- Output the final `issues[]`.

## 7. Data contract

```json
{
  "episode": {"duration": 92.4, "fps": 24, "shots": 14},
  "issues": [
    {"id": "i1", "timecode": 12.5, "end": 13.0,
     "category": "character_consistency",
     "description": "Anna's hair changes from braided to loose between shots 3 and 4.",
     "severity": "critical",
     "evidence": {"shots": [3, 4], "detector": "outfit_hair"}}
  ],
  "usage": {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "seconds": 0.0,
            "per_stage": {}, "degraded": false}
}
```

## 8. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/estimate` | video metadata in, cost and duration estimate out |
| POST | `/api/reviews` | multipart video, header `X-Api-Key`; returns `job_id` (or 429 when busy) |
| GET | `/api/reviews/{id}/events` | SSE progress by stage |
| GET | `/api/reviews/{id}` | final result JSON |
| GET | `/api/reviews/{id}/video` | stream the uploaded video for the player (until TTL) |
| GET | `/healthz` | liveness |

## 9. UI

Single page, three states.
1. **Upload:** key field, file picker, estimate, run button.
2. **Progress:** stage list with live status from SSE.
3. **Inspect:** video player on one side, issue list on the other. Clicking an issue seeks the player to its `timecode`. Show category, severity, description. Highlight the issue for the current playback position. Show the cost and time summary.

## 10. Evaluation harness (build first)

- Input: the 3 example episodes and the strategist notes. Normalise the notes into the data contract format (`timecode`, `category`, `description`).
- **Match rule:** a predicted issue matches a gold note if its timecode is within a window (default 2 s) and its category matches, or an LLM judge says the descriptions refer to the same problem. Report both strict and lenient matching.
- **Metrics:** recall (share of gold notes found), false-positive rate (predicted notes with no match), timecode error (median and p90), cost per review, wall time per review, and recall in the additional categories separately.
- **Baselines:** (a) the standard approach, whole video plus one prompt, to prove the improvement; (b) each pipeline stage ablated, so the write-up can show what each stage contributed.
- Run on every change. Store results in `eval/results/` with config and git hash.
- **Overfitting guard:** only 3 examples are visible. Use leave-one-episode-out when tuning thresholds. Prefer rules that generalise over per-episode tuning. Hidden test is 2 unseen episodes.

## 11. Repository layout

```
foxelli/
  SPEC.md  README.md  WRITEUP.md
  config/models.yaml  config/thresholds.yaml
  backend/app/ (api, pipeline/{ingest,shots,bible,detectors,verify,merge}, vision, audio)
  backend/tests/
  frontend/
  eval/ (data/, run_eval.py, match.py, results/)
  infra/ (user-data script or Terraform)   Dockerfile  docker-compose.yml  Caddyfile
```

## 12. Tech choices (to confirm at build)

- Python 3.13, FastAPI with uvicorn, ffmpeg installed on the host or in the image.
- Shots: PySceneDetect. Faces: a CPU face-embedding model; check licences first, since some popular face model weights are non-commercial only. Hands and landmarks: MediaPipe. OCR: PaddleOCR or Tesseract, or Gemini on crops. ASR and speech detection: faster-whisper (tiny or small). Speaker embeddings: SpeechBrain ECAPA or Resemblyzer. Loudness: ffmpeg `ebur128`.
- Everything must fit the instance RAM (4 GB target, 2 GB stretch) and run on CPU in a reasonable time per review. Measure, and drop any detector that does not pay for its time and cost in the ablation.

## 13. Testing

- Unit tests per detector with synthetic fixtures (for example two crops of the same face and one of a different face).
- Contract tests for the API and for JSON schema output from the model.
- An integration test running the full pipeline on a short sample clip with a mocked `VisionClient`.
- The key-handling test: assert the key never appears in logs, responses or temp files.
- The evaluation harness is the main accuracy test.

## 14. Open questions

0. Waiting on Foxelli: the three example episodes and the strategist notes (not received yet). The owner will say when they arrive.

1. The three example episodes and the strategist notes have not arrived. The note format decides the parser in `eval/`.
2. ~~Evaluator access~~ Decided: Foxelli pastes a dedicated Gemini key with a small budget into the page (the owner now has a Gemini billing account). No server-side key path.
3. ~~Hostname~~ Decided: free name (sslip.io or DuckDNS). ~~Instance size~~ Deferred until measured (section 17). ~~AWS account~~ Decided: new account on the Paid plan, with credits left over from the free period (about $140 remaining; expiry 2027-08-25 for the three credits seen, two not yet confirmed). Still open: is the link needed beyond the review period?
4. Does the Foxelli strategist's standard count only visible issues, or also story and pacing notes in the main score? The brief says extra credit.
5. Final licence check on every detector model.

## 15. Milestones (ordered, no dates)

1. Evaluation harness plus the standard-approach baseline.
2. Ingest, shot segmentation, keyframes.
3. Bible: face clustering, per-shot descriptors.
4. Visual detectors, then verification step, then merge and rank. Measure recall after each.
5. Audio detectors and the story pass.
6. Whole-episode second-opinion pass and ablations.
7. API, SSE, BYO-key handling, cost estimate and cap.
8. Frontend: upload, progress, inspect.
9. Container, deploy, README.
10. Write-up (one page): approach, what failed, recall on the three examples, what is still missed.

## 16. Deliverables mapping

| Brief deliverable | Satisfied by |
|---|---|
| Live link | EC2 instance behind Caddy (HTTPS); BYO key, and the reply email includes a $2-budget Gemini key for Foxelli |
| Repository | This repo, README with run instructions |
| One-page write-up | `WRITEUP.md`, with numbers from `eval/results/` |

## 17. Resource measurement protocol (decides the instance size)

Run the pipeline locally in a container that matches the target OS image, with a memory limit set to the candidate instance size (4 GB first, then 2 GB).
- Record per stage: wall time, peak resident memory, CPU time, disk used, Gemini tokens in and out, and cost.
- Record for each of the three example episodes and for one longer episode (about 2 minutes, the maximum allowed).
- Record the peak with one review running, and with one review running while a second upload is received.
- Decision rule: pick the smallest instance whose RAM is at least 1.5 times the measured peak, and whose median review time stays under about 2 minutes. If the 2 GB container passes with a swap file and no out-of-memory kill, the 2 GB instance is allowed.
- Store the measurements in `eval/results/resources.md`, and put the chosen size and the numbers in the write-up.

## 18. Working agreement

- **Build status (2026-11-26):** milestones 1 to 8 are implemented and tested offline with a mock vision client; no AWS and no real model calls so far. Done since: Docker image built and run (2 GB and 4 GB limits, no OOM), real Gemini test on a synthetic episode. Remaining: tuning on real episodes, memory measurement on a realistic 2-minute episode (section 17), AWS deployment. See README "Known gaps".

- This spec is the source of truth. No implementation starts until the owner says "start building".
- Changes to scope, models or hosting go into this file first, then into code.
- When building starts, follow the milestones in section 15 in order, and report accuracy and resource numbers after each one.

## 19. What the real examples show (2026-12-02) and the proposed change of direction

Source: `microdrama-review-examples/` (5 episodes, 4 series, 12 cuts that have notes, 143 notes). Confidential: the folder is git-ignored and must stay out of the repository. The numbers come from `eval/analyze_examples.py`.

### Findings
1. **The notes are mostly editorial, not defects.** A keyword pass over all 143 notes (categories overlap, so the shares add to more than 100%): clarity or story logic 38%, edit requests (cut, add, change a line) 20%, shot choice, framing or transitions 17%, emotion or performance 15%, audio, voice or delivery 15%, continuity or character consistency 9%, pacing 9%, visual quality or "looks AI generated" 5%. Only about 15% fall in the brief's core defect categories (consistency, continuity, visual defects). The detector-first design in sections 2 and 6 targets that 15%.
2. **Typical notes (paraphrased):** unclear whose camera it is, repeated wide shots, a frame with no purpose, a character seeming softer than in earlier episodes, a voice-over that is too quiet, a line delivered with the wrong intonation, a weak ending, and requests to show an action that a line describes.
3. **Series memory matters.** Many notes compare with earlier episodes (a character seeming softer than before, or looking like a different person). Each series ships a bible (`series.json`: logline, tone, visual style, characters) and cast reference images. The brief says nothing but the video is provided, so these must be optional inputs.
4. **Density varies a lot:** 0.3 to 26 notes per minute (median about 4). Early cuts carry many notes (38 on one 87 s cut), later cuts few. A cut's notes apply only to that cut.
5. **Notes are not tied to cuts.** Only 29 of 143 notes (20%) sit within 0.3 s of a detected shot start, and 91 (64%) within 1 s, which is about what chance gives with 2.3 to 3.9 s shots. Do not snap timecodes to shot starts. The scoring window is unknown (Foxelli question 3).
6. **The cuts are heavy:** 87 to 210 s, 1080x1920 or 1440x2560, 30 fps (one series at 24), 40 to 100 MB each. Limits raised to 240 s and 250 MB.
7. **Resource result.** The old OpenCV scan took 84 s and 3.1 GB on a 155 s 1440p cut. After moving decoding to ffmpeg with downscaling and removing whole-array float copies: 4 to 10 s and at most 843 MB for every cut. Shot counts are unchanged. The scan is no longer the sizing constraint, the model passes will be.

### Proposed change of direction (needs the owner's approval)
Make a **strategist pass** the core, and demote the detectors to supplying evidence:
1. **Evidence layer (kept, cheap):** shot list with lengths, runs of similar shot types, loudness and silence curve, speech timings, face-consistency distances, glitch flags.
2. **Strategist pass (new core):** Gemini reviews the episode in overlapping windows (about 40 s with 8 s overlap), receiving the video, the shot timeline, the evidence flags, optionally the series bible and cast images, and a few real strategist notes as style examples. It writes notes in the strategists' register with timecodes, and covers clarity, pacing, shot variety, performance and voice delivery, continuity, "AI look", hook and ending.
3. **Variance control:** the whole-video prompt gave 1 finding on one call and 0 on the next. Run the pass several times (cheap tier) and keep notes that recur, or have a second call arbitrate.
4. **Density control:** aim for the observed range, with a ceiling relative to length (about 6 per minute) and ranking by confidence and severity.
5. **Evaluation:** score each cut against its own notes with a semantic judge (an LLM decides whether a prediction and a note describe the same thing) plus a time window. Hold out one series at a time when tuning, because there are only four series.
6. **Cost:** about 170 s of video is roughly 50k tokens per pass. Several passes plus judging must stay under the cap, so test the cheaper tiers first.

### Open questions for Foxelli (to send in one email)
1. Will the two unseen test episodes come with a series bible and cast images, or the video alone?
2. Which cut of each episode will be used (early cuts carry many more notes)?
3. How are timecodes compared: what tolerance, and is the match by time only or by meaning?
4. Should the tool review only the uploaded cut, or may it also be given earlier cuts?
5. Are notes that propose edits (rewrite a line, add a reaction shot) expected, or only problems?

## 20. First real-model results on Foxelli's examples (2026-12-02)

Scored per cut against that cut's own notes. A prediction counts only if it is within 3 s of a note AND a Gemini judge
says it describes the same issue (`--judge gemini`). "Time-only" recall counts any prediction within 3 s.
Style examples exclude the series being scored. About $2.60 of model spend in total.

| Run | Cut | Notes | Predicted | Matched | Recall | Time-only | Cost | Time |
|---|---|---|---|---|---|---|---|---|
| 1: detectors plus 2 broad passes | Series C Ep 01 v2 | 38 | 22 | 2 | 5% | 45% | $0.27 | 239 s |
| 2: strategist only, one 87 s window | same | 38 | 11 | 2 | 5% | 26% | $0.07 | 66 s |
| 3: per-shot review, 2 passes | same | 38 | 7 | 1 | 3% | 18% | $0.10 | 183 s |
| 4: 3 lens passes, low thinking, bug fixed offline | same | 38 | 17 | 4 | 10% | 42% | $0.14 | 45 s |
| 5: same settings | Series A Ep 04 v1 | 12 | 25 | 2 | 17% | 67% | $0.25 | 102 s |
| 5 | Series A Ep 06 v2 | 16 | 25 | 1 | 6% | 50% | $0.23 | 86 s |
| 5 | Series B Ep 12 v3 | 14 | 25 | 0 | 0% | 57% | $0.31 | 131 s |
| 5 | Series D Ep Ep 01 v1 | 24 | 25 | 1 | 4% | 50% | $0.37 | 140 s |
| 6: plus series text fix, no loudness flags, sharper voice lens, 2 fps | Series A Ep 04 v1 | 12 | 21 | 2 | 17% | 50% | $0.30 | 150 s |
| 6 | Series B Ep 12 v3 | 14 | 22 | 0 | 0% | 21% | $0.37 | 176 s |

### What was learned
1. **Overall semantic recall is about 6% (4 of 66 on four cuts, run 5), with about 95% of predictions matching no note.** This is well below
   the 20% baseline Foxelli quotes, if their matching is as strict as this judge. Their matching rule is not known.
2. **The model's notes are plausible and in the right register** (too-short shots, repeated wide shots, missing setup,
   "ending too weak", "whose camera is this"), and the judge's verdicts looked fair on inspection. The matches that
   happen are real (the lower-third note, the too-short shot, the weak ending).
3. **What it misses** are the notes that encode expectations the model cannot know: performance and emotion against
   earlier episodes (how a character should behave, set by earlier episodes), voice quality (robotic delivery, a quiet voice-over, an unsuitable accent), continuity details (a face that was wet and is no longer, props or features that change), and specific direction about what to show.
4. **A defect found along the way:** verification dropped every strategist note scoring under 6 because it reused a
   confidence threshold meant for detectors. Fixed.
5. **Settings found:** default model thinking made one pass take 161 s; `thinking: low` brought a pass to about 20 s.
   A 60 s clip costs about 5,500 input tokens (about 90 per second), so cost is dominated by the prompt, cast images
   and output, not the video. 2 fps sampling raised cost and time and did not raise matches.
6. **Detectors do not help with these notes.** Loudness jumps fired on nearly every cut (speech to music) and were
   false positives. Lip-sync cost 108 s per episode and found nothing the strategists wrote about.
7. **Per-cut cost and time are high for the budget:** about $0.25 to $0.37 and 85 to 176 s on 150 to 210 s cuts.

### Open decisions
- Ask Foxelli how notes are matched (time tolerance; by meaning or by time only), because the judge here is probably
  stricter than a human comparing two lists.
- Decide whether to keep tuning (each real experiment costs about $0.30 per cut), or finalise with an honest write-up.

## 21. Second tuning round (2026-12-02)

Changes tried after section 20, and what each did. Strict judge = essentially the same issue; lenient judge = same
moment and same kind of problem, wording and fix may differ (`eval/rejudge.py` gives both from saved pairs).

1. **Judge strictness matters.** The same 104 notes and predictions on 5 cuts: strict 8 matches (8%), lenient 15 (14%).
2. **Which predictions matched.** Clarity notes had the best hit rate (4 of 19). Pacing and shot-choice notes were
   the most frequent (57 of 137) and matched 3 times. The video "performance" lens produced almost no notes although
   about 15% of real notes are about performance and about 15% about voice.
3. **Two cheap extra passes added.** A blind-viewer pass over one frame per shot with no series context, and an
   audio-only pass that transcribes every line. Cost is small (frames about 260 tokens each, audio about 32 tokens per
   second). The audio pass worked mechanically but scored every line 0 ("fine"): the model does not criticise voices
   unprompted. Forcing it to name the weakest 25% of lines produced a few notes and no extra matches.
4. **The model is too agreeable.** Asked "is anything wrong", it says no for about 80% of shots. Forced ranking
   ("note the weakest N shots") produced more notes and almost no more matches.
5. **Offline comparison of pass combinations** (saved replies, three cuts, strict judge, 64 notes):
   all three video lenses plus frames plus audio 7 (11%); clarity lens only plus frames plus audio 6 (9%); clarity and
   performance lenses plus frames plus audio 7 (11%); frames and audio only 4 (6%). The shots-and-pacing lens added
   nothing, so the default is now two video lenses (0 and 2) plus the two extra passes.
6. **Held-out check on two cuts not used for the choice:** Series A Ep 06 v2 strict 2 of 16, lenient 3;
   Series D Ep 01 v1 strict 0 of 24, lenient 3. Together strict 2 of 40 (5%), lenient 6 of 40 (15%). So the tuning
   gain on the three tuning cuts (6% to 11% strict) did not carry over under the strict judge.
7. **Did not help:** 2 fps video sampling (more cost, no more matches), the stricter performance lens wording on the
   video passes, putting characters first in the series text, dropping loudness flags.
8. **Cost and speed of the default:** about $0.27 to $0.41 per 150 to 210 s cut with the conservative prices in
   `config/models.yaml`, 120 to 140 s. The 87 s cut costs about $0.10 to $0.24.

### Baselines under the same judge (2026-12-02)
Same five cuts (104 notes), same Gemini 3.8 Flash, same strict and lenient judges, 3 s window.
| System | Predictions | Strict | Lenient | Time-window only | Cost per cut | Time per cut |
|---|---|---|---|---|---|---|
| Plain baseline: whole video, one prompt asking for defects in the brief's categories | 16 | 0 (0%) | 1 (1%) | 0 to 17% | about $0.02 | 50 to 115 s |
| One strategist-style call (viewer-clarity lens, series context, style examples, no extra passes) | 64 | 6 (6%) | 14 (13%) | 21 to 42% | $0.05 to $0.12 | 54 to 115 s |
| Full pipeline (two video lenses, blind-frame pass, audio pass) | 107 | 9 (9%) | 15 (14%) | 38 to 60% | $0.27 to $0.48 | 120 to 160 s |
Notes: the full-pipeline row combines the three tuning cuts and the two held-out cuts (strict 7 plus 2, lenient 9 plus 6).
The plain baseline writes about three notes per cut, mostly about defects the strategists do not mention, so it finds
almost nothing. One good prompt gets most of the way; the extra passes add about three matches in 104 (within noise)
for 3 to 4 times the cost. The case for the full pipeline is the "approach" axis of Foxelli's scoring and a small
recall edge, not a large measured gain. A cheaper mode is available by setting `EPISODE_LENSES=0` and
`EPISODE_EXTRA_PASSES=0`.

### Headroom analysis: would better selection help? (offline replay, 2026-12-02)
Replaying the saved model replies with both density caps lifted (`EPISODE_MAX_PER_MIN`, `EPISODE_MAX_ISSUES`) gives the
whole candidate pool: 30 to 57 notes per cut instead of 25. Strict matches over the whole pool: 13 of 104 (12.5%),
against 9 (8.7%) with the cap. So even perfect selection from what the model already writes adds at most 4 matches;
a learned ranker is not worth building. The limit is the content of the candidates, not the choice among them.

Which strategist notes the whole pool can match, by type (keyword classification, types overlap):
clarity 7 of 41 (17%); edit or rewrite requests 4 of 32 (12%); shot choice and framing 3 of 17 (18%);
performance and emotion 1 of 14 (7%); other short notes 1 of 12; voice and voice-over delivery 0 of 11;
pacing 1 of 10; continuity with earlier shots or episodes 0 of 5; "looks AI generated" 0 of 4.
The model never produces the voice, continuity and AI-look notes (20 of 104), and rarely the performance ones.

### Pilot of the strongest model (Gemini 4 Carbon), 2026-12-02
The API lists four Gemini 4 tiers (Carbon, Argon, Neon, Hydrogen). Third-party sources say Carbon is the most capable
and costs the most (reported $2/$10 promo, then $4/$20 per million tokens; Google's own pages are the authority).
Carbon accepts video, audio and low thinking. Pilot on two cuts, same pipeline, judge kept on Flash:
- Series B Ep 12 v3: 23 notes, 0 of 14 matched (Flash also 0), $1.15, 311 s (Flash about $0.37, 130 s).
- Series C Ep 01 v2: every call failed with `429 RESOURCE_EXHAUSTED`: the Google project hit its monthly spending
  cap. Nothing more can be run until the cap is raised or the month rolls over.
So Carbon is about 3 times dearer and 2.4 times slower, and the one usable data point shows no gain.

Full pilot (after the spend cap was lifted and a hung call was fixed by adding a 240 s timeout and one retry),
default pipeline on four cuts, 80 notes, same judges:
| Cut | Notes | Carbon strict / lenient | Flash strict / lenient | Carbon cost, time |
|---|---|---|---|---|
| Series A Ep 04 v1 | 12 | 2 / 4 | 2 / 3 | about $1.0 |
| Series A Ep 06 v2 | 16 | 1 / 4 | 2 / 3 | $0.81, 196 s |
| Series C Ep 01 v2 | 38 | 1 / 4 | 5 / 6 | $0.59, 148 s |
| Series B Ep 12 v3 | 14 | 0 / 0 | 0 / 0 | $1.15, 311 s |
| Total | 80 | 4 (5%) / 12 (15%) | 9 (11%) / 12 (15%) | |
Carbon costs about 2 to 3 times as much and runs 1.5 to 2.4 times slower, with no gain: lenient matches are equal and
strict matches are lower. The stronger model does not fix the missing content (voice, continuity, expectations from
earlier episodes). Flash stays the default. Model choice is now one environment variable (`EPISODE_MODEL`) and a price entry in `config/models.yaml`.

### Is where strategists leave notes predictable? (offline, 2026-12-02)
`eval/learn_prior.py` and `eval/prior_cv.py` measure 18 cheap features per shot (length, position, cut strength, motion,
brightness, loudness, speech share, neighbours) on 684 shots from 12 cuts, 116 of which hold a note. A classifier
validated leave-one-series-out reaches AUC 0.70, and its top 25% of shots hold 43% of the notes. But those shots
also take 44% of the running time: notes per unit time 0.98 times the average, no better than random (0.96) or simply
picking the longest shots (1.01). Loudest shots give 1.13. Conclusion: notes are spread roughly evenly through an episode
and cannot be placed from shot features. A timing prior is not worth building; the problem is content, not position.

### Confusion experiment: does model uncertainty predict "not clear" notes? (2026-12-02)
Idea: about 40% of the strategists' notes say a shot is unclear. Instead of asking the model whether something is
confusing (it understands the story too well), measure confusion: show a blind first-time viewer one frame per shot,
ask who, where and what three times at temperature 1.0, and treat disagreement between the answers, "unclear"
answers and low self-reported confidence as signals. `eval/confusion_experiment.py`; 260 shots from 5 cuts,
51 with a clarity note (109 with any note); model cost $1.55.
| Signal | AUC for clarity notes | AUC for any note |
|---|---|---|
| Disagreement, all fields | 0.59 | 0.56 |
| Disagreement on "what is happening" (best) | 0.64 | 0.59 |
| Disagreement on "who" / "where" | 0.56 / 0.48 | 0.56 / 0.46 |
| Self-reported unsureness | 0.49 | 0.46 |
| Count of "unclear" answers | 0.46 | 0.49 |
| Shot length (trivial baseline) | 0.65 | 0.74 |
The top 25% of shots by disagreement hold 25% of the clarity-note shots while using 29% of the running time: no
better than chance. Shot length alone does better. Within similar-length shots the signal is inconsistent (AUC 0.68,
0.50, 0.56). Verdict: the model's uncertainty does not track what strategists found unclear. Idea rejected.

### Bottom line
On Foxelli's examples the tool reaches about 8% (strict) to 14% (lenient) of the strategists' notes, with high
variance between cuts (0% to 25%). Predictions are plausible and in the right register, but the notes that carry the
strategists' expectations (earlier episodes, voice quality, how a character should act) are not reproduced.
What is still untested: giving the tool earlier cuts of the same episode, a stronger model tier, and fine-tuned
examples beyond the 14 few-shot notes.

