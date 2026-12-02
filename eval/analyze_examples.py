"""Offline analysis of the real example episodes (no model calls).
For each cut that has notes: scan it with our shot detector, record time and peak memory, and measure how close
each strategist note is to a shot start. Usage: python eval/analyze_examples.py <examples folder> [--only substring]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np  # noqa: E402

from app.config import load_thresholds  # noqa: E402
from app.media import ingest, shots as shotmod  # noqa: E402
from app.profiling import stage  # noqa: E402
from app.schemas import Usage  # noqa: E402


def cuts_with_notes(root: Path):
    for nj in sorted(root.glob("*/Episode*/notes.json")):
        d = json.loads(nj.read_text(encoding="utf-8"))
        for v in d["versions"]:
            if v["notes"]:
                yield d["series"], d["episode"], v["version"], nj.parent / v["video"], v["notes"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    th = load_thresholds()
    rows = []
    for series, ep, ver, video, notes in cuts_with_notes(Path(a.root)):
        name = f"{series} {ep} v{ver}"
        if a.only and a.only.lower() not in name.lower():
            continue
        usage = Usage()
        with stage(usage, "scan"):
            info = ingest.episode_info(ingest.probe(video))
            scan = ingest.scan_frames(video, th.shots.analysis_width)
        with stage(usage, "shots"):
            shots = shotmod.detect_shots(scan, th.shots)
        starts = np.array([s.start for s in shots])
        times = np.array([n["time"] for n in notes])
        dist = np.array([np.abs(starts - t).min() for t in times])
        row = {
            "cut": name, "duration_s": round(info.duration, 1), "res": f"{info.width}x{info.height}", "fps": info.fps,
            "notes": len(notes), "notes_per_min": round(len(notes) / info.duration * 60, 1), "shots": len(shots),
            "mean_shot_s": round(info.duration / max(1, len(shots)), 1),
            "within_0.3s_of_shot_start": int((dist <= 0.3).sum()), "within_1.0s": int((dist <= 1.0).sum()),
            "median_dist_to_shot_start_s": round(float(np.median(dist)), 2),
            "scan_s": usage.per_stage["scan"].seconds, "peak_rss_mb": round(usage.per_stage["scan"].peak_rss_mb),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    if rows:
        n = sum(r["notes"] for r in rows)
        print(json.dumps({
            "TOTAL_notes": n, "within_0.3s": sum(r["within_0.3s_of_shot_start"] for r in rows),
            "within_1.0s": sum(r["within_1.0s"] for r in rows),
            "max_peak_rss_mb": max(r["peak_rss_mb"] for r in rows), "max_scan_s": max(r["scan_s"] for r in rows),
        }), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
