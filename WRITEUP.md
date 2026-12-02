# AI episode reviewer: approach and accuracy

## What it does
Upload a microdrama episode, get a list of timecoded notes next to the player (timecode, category, one-sentence note,
severity). The visitor pays for the model calls: they paste their own Gemini key, which lives in the tab, travels over
HTTPS and is held in server memory for one job only, so the live app costs its owner almost nothing to run.

## How it examines the video
1. **Measure first.** ffmpeg decodes the cut once at low resolution. A shot detector finds cuts and one-frame glitches,
   keyframes are taken per shot, faces are clustered into characters, and loudness and speech timings are measured.
   These facts become a shot timeline (length, framing guess, speech) handed to the model, not conclusions.
2. **Strategist pass.** Gemini watches 90 s windows of the episode (a small re-encoded clip with sound) through a
   "viewer clarity" lens and reviews every shot in order, scoring each and writing a note in a strategist's register
   (clarity, shots, pacing, performance, continuity, story, concrete edits). It gets a few example notes from other
   series, and optionally the series bible and cast images. Scores rank the notes and a density cap keeps the list
   near the rate strategists write.
3. **Optional thorough mode** adds a second lens, a blind-viewer pass over one frame per shot, and an audio-only pass.

## What we found (five example series, 12 cuts, 143 notes)
- The notes are mostly editorial: about 85% concern clarity, shot choice, pacing, performance and voice, and only
  about 15% are the consistency, continuity and defect checks the brief lists. My first design (detectors plus a
  vision model to verify) targeted that 15% and was replaced.
- Scored per cut against that cut's own notes, a prediction counts as a match when it is within 3 s and a model judge
  says it describes the same issue. On five cuts (104 notes): a plain whole-video prompt matched **0%** (strict) and 1%
  (lenient); one good strategist prompt **6% / 13%**; the thorough mode **9% / 14%** at three times the cost. The shipped
  default is the single call. Variation between cuts is large (0% to 25%).
- Cost and speed: about $0.05 to $0.13 and 1 to 2 minutes per 90 to 210 s episode.

## What did not work
Lip-sync, hand and face-mesh checks and loudness jumps (no notes about them; 108 s and many false alarms);
2 fps video sampling; a stronger model (Gemini 4 Carbon: same matches, 2 to 3 times the cost); better selection of notes
(whole candidate pool matches at most 4 more in 104); predicting where notes land from shot features (none: notes are
spread evenly); measuring model uncertainty to find "unclear" shots (no better than shot length).

## What it still misses
Notes that rest on knowledge the video does not carry: voice quality ("sounds synthetic"), how a character should
behave given earlier episodes, small continuity slips, and requests to rewrite a line. Fades to black are sometimes
reported as glitches. Accuracy is untuned on only twelve cuts and the matching rule used here may be stricter than yours.
