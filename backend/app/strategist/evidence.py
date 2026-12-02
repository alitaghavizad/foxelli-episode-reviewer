"""Cheap measured facts handed to the model with each window: the shot timeline and a few flags.
They are hints for the model, not findings. Times are relative to the window start, because the model watches
a clip that starts at 0."""
from __future__ import annotations

from ..detectors.audio import AudioData, speech_segments
from ..pipeline.context import Ctx
from ..schemas import Candidate


def mmss(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def framing_guess(ctx: Ctx, shot_id: int) -> str:
    faces = ctx.bible.by_shot.get(shot_id, []) if ctx.bible else []
    if not faces:
        return "no face visible (wide shot, insert or object)"
    a = max(f.area_ratio for f in faces)
    kind = "close-up" if a > 0.05 else "medium" if a > 0.012 else "wide"
    return f"{kind}, {len(faces)} face{'s' if len(faces) != 1 else ''}"


def build_evidence(ctx: Ctx, audio: AudioData | None, detector_hints: list[Candidate], t0: float, t1: float) -> str:
    segs = speech_segments(audio, ctx.th) if audio is not None else []

    def speaking(a: float, b: float) -> float:
        return sum(max(0.0, min(b, e) - max(a, s)) for s, e in segs)

    in_win = [s for s in ctx.shots if s.end > t0 and s.start < t1]
    lines = []
    for s in in_win:
        a, b = max(s.start, t0), min(s.end, t1)
        sp = speaking(a, b)
        lines.append(f"- shot {s.id}: {mmss(a - t0)} to {mmss(b - t0)} ({b - a:.1f} s), {framing_guess(ctx, s.id)}, "
                     f"{'speech' if sp > 0.4 else 'no speech'}")
    flags = []
    run = []
    for s in in_win:
        guess = framing_guess(ctx, s.id)
        if guess.startswith("wide") or guess.startswith("no face"):
            run.append(s)
        else:
            if len(run) >= 2:
                flags.append(f"{len(run)} wide or faceless shots in a row from {mmss(run[0].start - t0)} to {mmss(run[-1].end - t0)}")
            run = []
    if len(run) >= 2:
        flags.append(f"{len(run)} wide or faceless shots in a row from {mmss(run[0].start - t0)} to {mmss(run[-1].end - t0)}")
    for s in in_win:
        d = s.end - s.start
        if d < 0.8 and s.start >= t0:
            flags.append(f"very short shot ({d:.1f} s) at {mmss(s.start - t0)}")
        if d > 6.0:
            flags.append(f"long shot ({d:.1f} s) at {mmss(max(s.start, t0) - t0)}")
    for c in detector_hints:
        # Loudness jumps fire on nearly every cut in real episodes (speech to music) and were never what strategists
        # wrote about, so they are not passed on. Only objective breakage is.
        if t0 <= c.t < t1 and c.detector in ("flash_frame", "no_audio", "silent_track", "abrupt_cut"):
            flags.append(f"automatic check at {mmss(c.t - t0)}: {c.hint}")
    out = ["Shot timeline (measured):", *(lines or ["- none"])]
    out.append("Flags (measured, may be wrong; use your own judgement):")
    out.extend(f"- {f}" for f in (flags[:14] or ["- none"]))
    return "\n".join(out)
