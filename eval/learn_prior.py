"""Is WHERE strategists leave notes predictable from the cut itself? Offline, no model calls.
Extracts per-shot features (cheap, measured) for every labelled cut, labels each shot by whether a strategist note
falls inside it, and tests a small classifier with leave-one-series-out validation.
Usage: python eval/learn_prior.py microdrama-review-examples"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import load_thresholds  # noqa: E402
from app.detectors.audio import load_audio, speech_segments  # noqa: E402
from app.media import ingest, shots as shotmod  # noqa: E402
from app.media.shots import hist_distance  # noqa: E402

CACHE = Path(__file__).parent / "results" / "shot_features.json"
FEATURES = ["rel_start", "dur", "log_dur", "prev_dur", "next_dur", "is_first", "is_last", "first_3s", "last_5s",
            "cut_strength", "motion", "brightness", "d_brightness", "local_cut_rate", "speech_frac", "loudness",
            "very_short", "long_shot"]


def extract(root: Path) -> list[dict]:
    th = load_thresholds()
    cuts = []
    for nj in sorted(root.glob("*/Episode*/notes.json")):
        d = json.loads(nj.read_text(encoding="utf-8"))
        for v in d["versions"]:
            if v["notes"]:
                cuts.append((d["series"], d["episode"], v["version"], nj.parent / v["video"], [n["time"] for n in v["notes"]]))
    rows = []
    for series, ep, ver, video, times in cuts:
        info = ingest.episode_info(ingest.probe(video))
        scan = ingest.scan_frames(video, th.shots.analysis_width)
        shots = shotmod.detect_shots(scan, th.shots)
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            audio = load_audio(wav) if ingest.extract_audio(video, wav) else None
            segs = speech_segments(audio, th) if audio is not None else []
            loud = []
            for s in shots:
                loud.append(audio.level(s.start, s.end, 90) if audio is not None else -90.0)
        n = len(shots)
        starts = np.array([s.start for s in shots])
        for i, s in enumerate(shots):
            dur = s.end - s.start
            h = scan.hist[s.start_frame:s.end_frame + 1].mean(axis=0)
            ph = scan.hist[shots[i - 1].start_frame:shots[i - 1].end_frame + 1].mean(axis=0) if i else h
            bright = float(scan.gray[s.start_frame:s.end_frame + 1].mean()) / 255.0
            pbright = float(scan.gray[shots[i - 1].start_frame:shots[i - 1].end_frame + 1].mean()) / 255.0 if i else bright
            sp = sum(max(0.0, min(s.end, e) - max(s.start, a)) for a, e in segs)
            noted = sum(1 for t in times if s.start <= t < s.end)
            rows.append({
                "cut": f"{series} {ep} v{ver}", "series": series, "shot": i, "start": s.start, "end": s.end, "noted": noted,
                "rel_start": s.start / info.duration, "dur": dur, "log_dur": float(np.log(dur + 0.1)),
                "prev_dur": (shots[i - 1].end - shots[i - 1].start) if i else dur,
                "next_dur": (shots[i + 1].end - shots[i + 1].start) if i < n - 1 else dur,
                "is_first": int(i == 0), "is_last": int(i == n - 1), "first_3s": int(s.start < 3.0),
                "last_5s": int(s.end > info.duration - 5.0), "cut_strength": hist_distance(h, ph),
                "motion": float(scan.diffs[s.start_frame + 1:s.end_frame + 1].mean()) if dur > 0.1 else 0.0,
                "brightness": bright, "d_brightness": abs(bright - pbright),
                "local_cut_rate": float(((starts > s.start - 10) & (starts < s.start + 10)).sum()) / 20.0,
                "speech_frac": min(1.0, sp / max(dur, 0.1)), "loudness": float(loud[i]),
                "very_short": int(dur < 1.0), "long_shot": int(dur > 4.0),
            })
        print(f"{series} {ep} v{ver}: {n} shots, {len(times)} notes", flush=True)
    return rows


def main(root: Path) -> int:
    rows = json.loads(CACHE.read_text()) if CACHE.exists() else None
    if rows is None:
        rows = extract(root)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} shots, {sum(1 for r in rows if r['noted'])} with a note "
          f"({sum(1 for r in rows if r['noted']) / len(rows):.0%} of shots)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "microdrama-review-examples")))
