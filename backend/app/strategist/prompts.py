"""Prompt construction for the strategist pass. The wording follows how Foxelli's strategists write their notes
(143 real notes were read to calibrate it): short, informal, from the viewer's point of view, specific about
the frame, often a question or a concrete fix."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import CONFIG_DIR
from ..vision.base import Part
from .series import SeriesContext

CATEGORIES = {
    "clarity": "the viewer cannot tell what is happening, who someone is, where we are, whose camera it is, or what an object is",
    "shot_choice": "framing, shot size, angle, shot order, repeated wide shots, a frame with no purpose, a rough transition",
    "pacing": "a moment is too long, too slow, too fast or cut too short to land",
    "performance": "acting, emotion, intonation or delivery of a line is wrong for the moment or the character",
    "audio": "voice-over level, a missing or robotic voice, accent, volume jump, a line that cannot be heard",
    "continuity": "something differs from the previous shot or from earlier episodes (look, wounds, props, mood, location)",
    "character_consistency": "a character's face, hair, outfit or age changes, or does not match the character reference",
    "visual_defect": "distorted hands or faces, glitches, unreadable on-screen text, an 'AI look' that is not cinematic",
    "story": "the hook, the stakes, a missing beat, logic that breaks, an ending that does not land",
    "edit_suggestion": "a concrete change: remove this frame, insert a reaction or close-up, reword this line, show the action",
}

# One pass per lens. Three narrow passes find more than one broad pass, because a broad pass tends to say "fine".
LENSES = [
    ("viewer clarity",
     "This pass is about the FIRST-TIME VIEWER. Hunt for confusion: who is this, where are we, why did that happen, "
     "whose camera is this, what is that object, a name or title that is not set up, a shot that explains nothing, a "
     "story beat that is missing or does not follow, an ending that is weak. Categories to use: clarity, story, "
     "continuity, edit_suggestion."),
    ("shots and pacing",
     "This pass is about EDITING. Hunt for: repeated wide or back-of-head shots, a subject not placed well in the frame, "
     "a shot with no purpose, a rough or abrupt transition, a shot that is too long and drags or too short to land, "
     "reaction shots that are missing or rushed, the order of shots not leading to the next one, a weak opening frame. "
     "Categories to use: shot_choice, pacing, edit_suggestion."),
    ("performance and sound",
     "This pass is about PERFORMANCE, SOUND and LOOK. LISTEN to every spoken line and voice-over, one by one: is the "
     "voice robotic, flat, rushed, without pauses, too positive or too casual for the moment, with an accent that does "
     "not fit the character, or too quiet against the music so it cannot be heard properly? Does the actor's face and "
     "body show the emotion the line needs? Compare each character with the series context: is he or she softer, "
     "less mysterious, less menacing or less playful than described, or looking like a different person? Also hunt for "
     "continuity slips inside the scene (wet face that dries, props that move) and pictures that look obviously "
     "AI-generated, unrealistic or not cinematic. Categories to use: performance, audio, character_consistency, "
     "visual_defect, continuity."),
]

SYSTEM = """You are a demanding senior content strategist for vertical short-form microdramas (9:16, episodes of 1 to 3
minutes, built from AI-generated shots). Before an episode is released you watch the cut and leave timecoded notes for
the editor. Your notes decide what gets fixed, so they must be specific, correct and worth acting on.

{lens}

Watch as a FIRST-TIME VIEWER who has not read the script or any documents. If something would confuse a newcomer (who
is this, where are we, whose camera is this, what is that object, why did that happen), it is a problem even if you can
work out the answer. Never excuse a confusing shot because the story makes sense on paper.

How strategists write: short and direct, often a question, specific about the frame. Typical notes:
- "it is unclear whose camera this is, nothing set it up earlier"
- "wide shots back to back are dull, keep wide shots to a minimum"
- "this frame does nothing for the story, remove it"
- "his name appears but we never meet him properly, his face is not shown"
- "his look has lost its edge, he now seems like an ordinary guy"
- "the voice-over is too quiet and needs a pause before the next line"
- "as she says this line, show her gesturing at the door"
- "unclear what this shows, and the middle of the frame is empty"
- "the ending is weak and should hit much harder"
Short-form rule: every shot must do a job, something new should happen every few seconds, each shot should lead to the
next and the order of shots must tell the story.

Categories (use exactly these names):
{categories}

How to work: the measured shot timeline below lists every shot with an id and its time in the clip. Go through ALL
shots in order. For each shot write one object: what you see and hear, a problem score for this lens, and the note a
strategist would write. Your colleagues are demanding: assume the editor made mistakes. Score honestly, but when a shot
could clearly be better through this lens, say how. A shot can have two notes if it has two separate problems.

problem_score: 0 = nothing to say, 3 = small improvement, 6 = clear problem, 9 = serious, the viewer is confused or
the shot should be fixed or removed.

Rules:
- Report only what you can see or hear in the clip. Never invent events, props or dialogue.
- "t" is the moment in the clip where the issue shows, as m:ss.s relative to the START OF THIS CLIP (the shot's start
  time if the issue is the shot itself).
- Write each note as one or two short sentences in the strategists' register. Add a concrete fix when it is obvious.
- Give a note for every shot scoring 3 or more. Use "note": null only for a shot scoring below 3. Skip trivia.
- The measured timeline and flags are facts about the cut, not conclusions.
- A fade or cut to black between scenes is a normal transition. Do not call it a glitch or a problem unless it is
  clearly accidental or breaks the flow.
- Series context, when given, is only for checking that look, tone, characters and behaviour match the show and earlier
  episodes. It must never excuse an unclear shot.
- Severity: "critical" only when a casual viewer would notice or be confused, otherwise "minor".

Reply with JSON only: a list with one object per shot (two for a shot with two problems):
{{"shot": id, "t": "m:ss.s", "sees": "at most 12 words", "problem_score": 0 to 10, "note": text or null, "category": one of the names above, "severity": "critical"|"minor"}}."""


def load_style_examples(exclude_series: str = "", limit: int = 14) -> list[dict]:
    """Few-shot strategist notes from config/style_examples.json (git-ignored, built from Foxelli's examples).
    Notes from the series being evaluated are excluded so evaluation does not leak."""
    p = Path(CONFIG_DIR) / "style_examples.json"
    if not p.exists():
        return []
    try:
        items = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = [i for i in items if i.get("series", "").lower() != exclude_series.lower() and i.get("text")]
    return items[:limit]


def build_parts(clip: bytes, evidence: str, t0: float, t1: float, episode_s: float, series: SeriesContext | None,
                examples: list[dict], pass_index: int) -> list[Part]:
    cats = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    lens_name, lens_text = LENSES[pass_index % len(LENSES)]
    parts: list[Part] = [("text", SYSTEM.format(categories=cats, lens=f"Review lens: {lens_name}. {lens_text}"))]
    if examples:
        parts.append(("text", "Examples of real notes strategists left on other episodes (style reference only; do not copy "
                              "their content):\n" + "\n".join(f"- \"{e['text'].strip()[:220]}\"" for e in examples)))
    if series and not series.empty:
        if series.text:
            parts.append(("text", "Series context (what this show is meant to look and feel like; use it only to check "
                                  "consistency):\n" + series.text))
        if series.cast:
            parts.append(("text", "Character reference images follow, in this order: " + ", ".join(n for n, _ in series.cast)
                                  + ". Compare characters in the clip with them."))
            parts.extend(("image", img) for _, img in series.cast)
    parts.append(("text", f"The clip below is seconds {t0:.1f} to {t1:.1f} of a {episode_s:.0f} s episode. "
                          f"Time in the clip starts at 0:00.0.\n\n{evidence}"))
    parts.append(("video", clip))
    parts.append(("text", f"Go through every shot now, with the {lens_name} lens."))
    return parts
