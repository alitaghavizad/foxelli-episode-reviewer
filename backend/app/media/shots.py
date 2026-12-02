"""Stage 1: shot segmentation from the frame signatures, plus keyframe extraction."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..schemas import Shot
from .ingest import Scan


def hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Half the L1 distance between normalised histograms: 0 identical, 1 disjoint."""
    return float(0.5 * np.abs(a - b).sum())


def detect_shots(scan: Scan, th) -> list[Shot]:
    n, fps = scan.n, scan.fps
    d = np.zeros(n)
    for i in range(1, n):
        d[i] = hist_distance(scan.hist[i - 1], scan.hist[i])
    # Hard cuts: histogram jump that is large in absolute terms and an outlier locally.
    cuts: list[int] = []
    min_gap = max(1, int(th.min_shot_s * fps))
    win = max(5, int(fps))
    for i in range(1, n):
        lo, hi = max(1, i - win), min(n, i + win + 1)
        local = np.concatenate([d[lo:i], d[i + 1:hi]])
        mu = local.mean() if local.size else 0.0
        sd = local.std() if local.size else 0.0
        peak = d[i] > th.hist_cut_abs and d[i] > mu + th.hist_cut_z * max(sd, 0.01)
        # Pixel-level jump catches cuts between visually similar shots (same room, new angle).
        pix = scan.diffs[i] > 0.18 and scan.diffs[i] > 6 * (np.median(scan.diffs[lo:hi]) + 1e-3)
        # A real cut persists: the next frame must look like this one, not like the one before it.
        # Otherwise it is a one-frame flash (a rendering glitch), handled by find_flashes().
        if i + 1 < n and hist_distance(scan.hist[i + 1], scan.hist[i]) > hist_distance(scan.hist[i + 1], scan.hist[i - 1]):
            continue
        # ...and the frame after a flash returns to the look from before it, which is not a cut either.
        if i >= 2 and hist_distance(scan.hist[i], scan.hist[i - 2]) < 0.5 * hist_distance(scan.hist[i], scan.hist[i - 1]):
            continue
        if (peak or pix) and (not cuts or i - cuts[-1] >= min_gap):
            cuts.append(i)
    bounds = [0] + cuts + [n]
    shots = []
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        shots.append(Shot(id=k, start=s / fps, end=e / fps, start_frame=s, end_frame=e - 1))
    return shots


def extract_keyframes(video: Path, shots: list[Shot], outdir: Path, max_width: int = 768, per_shot: int = 1,
                      fps: float = 24.0, workers: int = 4) -> None:
    """Keyframes per shot (default one, from the middle), capped to max_width, saved as JPEG.
    Uses fast seeks in parallel: far quicker than decoding the whole file again on a small server
    (55 s against about 10 s for a 210 s 1080p cut on 2 vCPUs)."""
    from concurrent.futures import ThreadPoolExecutor
    from .ingest import grab_frame_at
    fracs = (0.5,) if per_shot <= 1 else (0.1, 0.5, 0.9)
    outdir.mkdir(parents=True, exist_ok=True)
    plan: list[tuple[Shot, int]] = []
    for sh in shots:
        span = sh.end_frame - sh.start_frame
        idxs = sorted({sh.start_frame + int(span * f) for f in fracs}) if span >= 2 else [sh.start_frame]
        plan.extend((sh, i) for i in idxs)

    def one(item):
        sh, i = item
        t = (i + 0.5) / fps
        return grab_frame_at(video, t, outdir / f"kf_{sh.id:03d}_{i}.jpg", max_width)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        paths = list(ex.map(one, plan))
    for (sh, _), p in zip(plan, paths):
        if p:
            sh.keyframes.append(p)


def find_flashes(scan: Scan, th) -> list[int]:
    """Frames that differ sharply from both neighbours while the neighbours match each other: one-frame glitches."""
    out = []
    for i in range(1, scan.n - 1):
        out_in = hist_distance(scan.hist[i], scan.hist[i - 1])
        back = hist_distance(scan.hist[i + 1], scan.hist[i - 1])
        pix_in = scan.diffs[i]
        if (out_in > th.hist_cut_abs or pix_in > 0.18) and back < 0.5 * out_in + 0.02 and scan.diffs[i + 1] > 0.5 * pix_in:
            out.append(i)
    return out
