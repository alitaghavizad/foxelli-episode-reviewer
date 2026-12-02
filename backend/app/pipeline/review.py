"""The full review pipeline. Stages: ingest, shots, bible, detectors, model passes, verify, merge."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from ..config import MODELS_DIR, load_models_cfg, load_thresholds
from ..detectors import audio as aud
from ..detectors import story as sty
from ..detectors import visual as vis
from ..media import faces, ingest, shots as shotmod
from ..profiling import stage
from ..schemas import Candidate, ReviewResult, Usage
from ..vision.base import VisionClient
from .bible import build_bible
from .context import Ctx
from .merge import merge
from ..strategist.run import run_strategist
from ..strategist.series import SeriesContext
from .verify import verify_candidates

Progress = Callable[[str, float, str], None]


def _noop(stage: str, pct: float, msg: str) -> None:
    return None


def run_review(video: Path, client: VisionClient, workdir: Path, progress: Progress = _noop,
               face_backend=None, use_model_passes: bool = True,
               disabled: frozenset[str] = frozenset(), series: SeriesContext | None = None,
               series_name: str = "") -> ReviewResult:
    """`disabled` switches off stages by name for ablations: visual, audio, story, bible."""
    th = load_thresholds()
    cfg = load_models_cfg()
    lim = cfg["limits"]
    heavy = bool(cfg.get("detectors", {}).get("heavy", False))
    issue_types = set(cfg.get("detectors", {}).get("as_issues", []))
    usage = Usage()
    t_start = time.perf_counter()
    workdir.mkdir(parents=True, exist_ok=True)

    with stage(usage, "ingest"):
        progress("ingest", 0.02, "reading the video")
        meta = ingest.probe(video)
        info = ingest.episode_info(meta)
        ingest.validate(info, lim["max_duration_s"])
        wav = workdir / "audio.wav"
        has_wav = ingest.extract_audio(video, wav) if info.has_audio else False
        scan = ingest.scan_frames(video, th.shots.analysis_width)

    with stage(usage, "shots"):
        progress("shots", 0.15, "finding shot boundaries")
        shot_list = shotmod.detect_shots(scan, th.shots)
        shotmod.extract_keyframes(video, shot_list, workdir / "keyframes", fps=info.fps)
        info.shots = len(shot_list)

    ctx = Ctx(video=video, workdir=workdir, info=info, scan=scan, shots=shot_list, th=th, usage=usage,
              audio_path=wav if has_wav else None)
    ctx.face_backend = face_backend or faces.load_backend()

    with stage(usage, "bible", note=ctx.face_backend.name):
        progress("bible", 0.28, "identifying characters")
        ctx.bible = build_bible(shot_list, ctx.face_backend, info.fps, th)

    candidates: list[Candidate] = []
    with stage(usage, "detectors_visual"):
        progress("detectors", 0.40, "checking faces, props and lighting")
        if "visual" not in disabled:
            candidates += vis.character_consistency(ctx)
            candidates += vis.continuity(ctx)
            candidates += vis.temporal_glitch(ctx)
            if heavy:
                candidates += vis.hands(ctx)
                candidates += vis.face_distortion(ctx)

    audio = aud.load_audio(ctx.audio_path)
    with stage(usage, "detectors_audio"):
        progress("detectors", 0.55, "checking audio")
        if "audio" not in disabled:
            candidates += aud.loudness_and_cuts(ctx, audio)
            candidates += aud.voice_change(ctx, audio)
            if heavy:
                candidates += aud.lipsync(ctx, audio)
        if "story" not in disabled:
            candidates += sty.story_heuristics(ctx, audio)

    if use_model_passes:
        with stage(usage, "strategist"):
            progress("strategist", 0.60, "reviewing the episode like a strategist")
            candidates += run_strategist(
                ctx, client, usage, audio, list(candidates), series, series_name,
                lambda p: progress("strategist", 0.60 + 0.22 * p, "reviewing the episode like a strategist"))

    # Detector findings are evidence for the model; only the configured types are also reported on their own.
    if os.environ.get("EPISODE_DETECTOR_ISSUES") != "all":        # "all": report every detector finding (synthetic tests)
        candidates = [c for c in candidates if c.detector == "strategist" or c.detector in issue_types]

    with stage(usage, "verify"):
        progress("verify", 0.85, f"verifying {len(candidates)} candidates")
        pairs, dropped = verify_candidates(candidates, client, usage, th, ctx.bible.summary() if ctx.bible else "",
                                           lambda p: progress("verify", 0.85 + 0.12 * p, "verifying"))

    with stage(usage, "merge"):
        issues = merge(pairs, th)

    notes = [k for k in ("hands_unavailable", "face_mesh_unavailable") if ctx.extras.get(k)]
    if notes:
        usage.per_stage["detectors_visual"].note = "model files missing: " + ", ".join(notes)
    usage.seconds = round(time.perf_counter() - t_start, 2)
    usage.cost_usd = round(usage.cost_usd, 5)
    progress("done", 1.0, f"{len(issues)} issues")
    return ReviewResult(episode=info, issues=issues, usage=usage, candidates_found=len(candidates),
                        candidates_verified=len(pairs) + dropped, candidates_dropped=dropped)


def cleanup(workdir: Path) -> None:
    shutil.rmtree(workdir, ignore_errors=True)
