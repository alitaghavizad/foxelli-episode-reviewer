"""Orchestrates the strategist pass. Video lens passes over windows, plus two cheap extra passes:
a blind-viewer pass over single frames (no series context) and an audio-only pass for voice and sound.
Parallel model calls, cost guard, merge, density."""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cv2

from ..config import load_models_cfg
from ..detectors.audio import AudioData, speech_segments
from ..pipeline.context import Ctx
from ..schemas import Candidate, Usage
from ..vision.base import VisionClient, active_model, price_for
from . import notes as N
from .evidence import build_evidence, mmss
from .prompts import build_parts, load_style_examples
from .prompts_extra import build_audio_parts, build_frame_parts
from .series import SeriesContext
from .windows import make_audio, make_clip, plan_windows


def estimate_strategist_cost(duration: float, passes: int, n_cast: int = 0) -> float:
    cfg = load_models_cfg()
    st, t = cfg["strategist"], cfg["tokens"]
    wins = plan_windows(duration, st["window_s"], st["overlap_s"])
    video_s = sum(b - a for a, b in wins)
    per_pass_in = video_s * t["video_per_second"] + len(wins) * (3000 + n_cast * t["image"])
    per_pass_out = len(wins) * 1500
    pin, pout = price_for(active_model())
    total = passes * (per_pass_in * pin + per_pass_out * pout) / 1e6
    if st.get("frames_pass", True):          # about 260 tokens per frame, one frame per shot (about one per 2.5 s)
        total += ((duration / 2.5) * 300 + 3000) * pin / 1e6 + 2500 * pout / 1e6
    if st.get("audio_pass", True):           # audio is about 32 tokens per second
        total += (duration * 32 + 3000) * pin / 1e6 + 2000 * pout / 1e6
    return total


def _frame_images(ctx: Ctx, max_side: int = 640) -> list[tuple[int, float, float, bytes]]:
    """One mid-shot frame per shot, downscaled: (shot id, start, end, jpeg)."""
    out = []
    for sh in ctx.shots:
        if not sh.keyframes:
            continue
        img = cv2.imread(sh.keyframes[len(sh.keyframes) // 2])
        if img is None:
            continue
        h, w = img.shape[:2]
        sc = max_side / max(h, w)
        if sc < 1:
            img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            out.append((sh.id, sh.start, sh.end, buf.tobytes()))
    return out


def run_strategist(ctx: Ctx, client: VisionClient, usage: Usage, audio: AudioData | None, detector_hints: list[Candidate],
                   series: SeriesContext | None = None, series_name: str = "",
                   progress: Callable[[float], None] | None = None, workers: int = 4) -> list[Candidate]:
    cfg = load_models_cfg()
    st, cap = cfg["strategist"], float(os.environ.get("EPISODE_COST_CAP", cfg["limits"]["cost_cap_usd"]))
    duration = ctx.info.duration
    n_cast = len(series.cast) if series else 0

    passes = int(os.environ.get("EPISODE_VIDEO_PASSES", st["passes"]))     # 0 = skip the video passes (experiments)
    lens_ids = [int(x) for x in os.environ.get("EPISODE_LENSES", "").split(",") if x.strip().isdigit()]
    if not lens_ids and "EPISODE_VIDEO_PASSES" not in os.environ:
        lens_ids = list(st.get("lenses", []))                              # configured lenses
    while passes > 1 and usage.cost_usd + estimate_strategist_cost(duration, passes, n_cast) > cap:
        passes -= 1
        if lens_ids:
            lens_ids = lens_ids[:passes]
        usage.degraded, usage.degraded_reason = True, f"ran {passes} video review pass{'es' if passes != 1 else ''} to stay under the cost cap"

    wins = plan_windows(duration, st["window_s"], st["overlap_s"])
    examples = load_style_examples(series_name, int(st["style_examples"]))
    tasks: list[dict] = []

    # Video lens passes, one per window and lens. Clips and evidence are built once and shared.
    for i, (t0, t1) in enumerate(wins):
        clip = make_clip(ctx.video, t0, t1, ctx.workdir / f"win{i}.mp4", int(st["clip_width"]), int(st["clip_fps"]))
        evidence = build_evidence(ctx, audio, detector_hints, t0, t1)
        for p in (lens_ids if lens_ids else range(passes)):
            tasks.append({"label": f"pass{p}_win{int(t0)}", "t0": t0, "t1": t1, "pass": p,
                          "parts": lambda p=p, t0=t0, t1=t1, clip=clip, ev=evidence:
                          build_parts(clip, ev, t0, t1, duration, series, examples, p)})

    # Blind-viewer pass: single frames, one per shot, with no series context, so nothing excuses an unclear frame.
    if st.get("frames_pass", True) and ctx.shots and os.environ.get("EPISODE_EXTRA_PASSES") != "0":
        frames = _frame_images(ctx)
        if frames:
            ev_all = build_evidence(ctx, audio, detector_hints, 0.0, duration)
            tasks.append({"label": "frames", "t0": 0.0, "t1": duration, "pass": -1,
                          "parts": lambda: build_frame_parts(frames, ev_all, duration, examples,
                                                             max(3, -(-len(frames) // 4)))})

    # Audio-only pass: listen to every line.
    if (st.get("audio_pass", True) and audio is not None and ctx.audio_path is not None
            and os.environ.get("EPISODE_EXTRA_PASSES") != "0"):
        try:
            audio_bytes = make_audio(ctx.video, ctx.workdir / "episode.mp3")
        except RuntimeError:
            audio_bytes = b""
        if audio_bytes:
            segs = speech_segments(audio, ctx.th)
            speech_txt = ", ".join(f"{mmss(a)}-{mmss(b)}" for a, b in segs[:60]) or "none detected"
            tasks.append({"label": "audio", "t0": 0.0, "t1": duration, "pass": -2,
                          "parts": lambda: build_audio_parts(audio_bytes, speech_txt, duration,
                                                              series.text if series else "", examples,
                                                              max(3, -(-len(segs) // 4)))})

    lock = threading.Lock()
    all_notes: list[N.Note] = []
    stopped = {"cost": False}
    done = {"n": 0}
    total = len(tasks)

    def job(task: dict) -> None:
        with lock:
            if usage.cost_usd >= cap:
                stopped["cost"] = True
                return
        parts = task["parts"]()
        local = Usage()
        try:
            try:
                text = client.complete(parts, local, float(st["temperature"]))
            except Exception as first:
                # one retry for a timeout or a server-side error; never for a spend cap or a rejected request
                name, msg = type(first).__name__.lower(), str(first).lower()
                if not ("timeout" in name or "timeout" in msg or "servererror" in name or "503" in msg or "500" in msg):
                    raise
                text = client.complete(parts, local, float(st["temperature"]))
        except Exception as e:                                   # one failed call must not fail the review
            import re as _re
            detail = _re.sub(r"(AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-.]{20,})", "[key]", str(e))[:140]
            with lock:                                           # say what failed (for example a spend cap) without the key
                usage.degraded, usage.degraded_reason = True, f"a review call failed ({type(e).__name__}: {detail})"
            return
        found = N.parse_response(text, task["t0"], task["t1"], task["pass"])
        dbg = os.environ.get("EPISODE_DEBUG_DIR")
        if dbg:                                                  # evaluation only: keep raw prompts and replies
            d = Path(dbg)
            d.mkdir(parents=True, exist_ok=True)
            prompt = "\n\n".join(str(x) for k, x in parts if k == "text")
            (d / f"{task['label']}.txt").write_text(prompt + "\n\n=== RESPONSE ===\n" + text, encoding="utf-8")
        with lock:
            usage.tokens_in += local.tokens_in
            usage.tokens_out += local.tokens_out
            usage.calls += local.calls
            usage.cost_usd += local.cost_usd
            all_notes.extend(found)
            done["n"] += 1
            if progress:
                progress(done["n"] / max(1, total))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, t) for t in tasks]
        for f in as_completed(futs):
            f.result()
    if stopped["cost"]:
        usage.degraded, usage.degraded_reason = True, "cost cap reached; some review calls were skipped"

    merged = N.merge_notes(all_notes, float(st["dedupe_window_s"]), float(st["dedupe_similarity"]))
    if st.get("consensus", True):
        merged = N.apply_consensus(merged, passes, int(st["min_support"]))
    merged = N.limit_density(merged, duration, float(os.environ.get("EPISODE_MAX_PER_MIN", st["max_per_min"])),
                             int(os.environ.get("EPISODE_MIN_TOTAL", st["min_total"])),
                             cfg["strategist"].get("category_weight"))
    return N.to_candidates(merged)
