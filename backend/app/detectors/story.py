"""Stage 3 (story): structural heuristics. The LLM story pass (vision client) adds the semantic judgement."""
from __future__ import annotations

import numpy as np

from ..pipeline.context import Ctx
from ..schemas import Candidate
from .audio import AudioData, speech_segments


def story_heuristics(ctx: Ctx, audio: AudioData | None) -> list[Candidate]:
    th = ctx.th.story
    sc = ctx.scan
    out: list[Candidate] = []
    dur = ctx.info.duration
    segs = speech_segments(audio, ctx.th) if audio is not None else []

    def speech_in(a: float, b: float) -> float:
        return sum(max(0.0, min(b, e) - max(a, s)) for s, e in segs)

    # Hook: nothing happens in the opening seconds (no cut, no speech, little motion, no face).
    w = min(th.hook_window_s, dur)
    n = int(w * sc.fps)
    first = ctx.shots[0] if ctx.shots else None
    faces0 = bool(ctx.bible and first and ctx.bible.by_shot.get(first.id))
    if first and first.end >= w and speech_in(0, w) < 0.3 and float(sc.diffs[1:n].mean() if n > 1 else 0) < th.slow_motion_diff \
            and not faces0:
        out.append(Candidate(t=0.0, end=w, category="story", detector="weak_hook", score=0.55,
                             hint="the opening seconds show little action, no speech and no character, a weak hook",
                             shots=[first.id]))
    # Slow stretches: long span with no cut, no speech and almost no motion.
    for sh in ctx.shots:
        if sh.end - sh.start >= th.slow_stretch_s:
            seg = sc.diffs[sh.start_frame + 1:sh.end_frame + 1]
            if seg.size and float(seg.mean()) < th.slow_motion_diff and speech_in(sh.start, sh.end) < 0.5:
                out.append(Candidate(t=sh.start, end=sh.end, category="story", detector="slow_stretch", score=0.55,
                                     hint=f"shot {sh.id} runs {sh.end - sh.start:.0f}s with no speech and almost no movement",
                                     shots=[sh.id]))
    # Ending: the last seconds are silent and static, so the cliffhanger has no payoff.
    if dur > 8 and ctx.shots:
        tail = ctx.shots[-1]
        a = max(tail.start, dur - 2.5)
        seg = sc.diffs[int(a * sc.fps):]
        if seg.size and float(seg.mean()) < th.slow_motion_diff and speech_in(a, dur) < 0.2 \
                and (audio is None or audio.level(a, dur) < ctx.th.audio.speech_db):
            out.append(Candidate(t=a, end=dur, category="story", detector="flat_ending", score=0.45,
                                 hint="the episode ends on a static, silent frame, so the cliffhanger may not land",
                                 shots=[tail.id]))
    return out


def transcript_hint(ctx: Ctx, audio: AudioData | None) -> str:
    segs = speech_segments(audio, ctx.th) if audio is not None else []
    lines = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b in segs[:40])
    return f"Speech occurs at: {lines or 'none detected'}."
