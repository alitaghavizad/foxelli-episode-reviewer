"""Run the pipeline over every episode in a folder and score it against sibling `<name>.notes.json` files.

  python eval/run_eval.py eval/data/synthetic                    # offline, mock vision client
  python eval/run_eval.py eval/data/episodes --client gemini     # real model, needs GEMINI_API_KEY (later)
  python eval/run_eval.py eval/data/synthetic --ablate audio     # switch a stage off (visual, audio, story, model)
  python eval/run_eval.py eval/data/synthetic --baseline         # the standard approach: one whole-video prompt
  python eval/run_eval.py microdrama-review-examples --examples --client gemini --judge gemini --series --only "<part of a cut name>"
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import evaluation as ev  # noqa: E402
from app.pipeline.review import run_review  # noqa: E402
from app.schemas import Issue, Usage  # noqa: E402
from app.vision.mock import MockVisionClient  # noqa: E402
from app import judge as judge_mod  # noqa: E402
from app.strategist import series as series_mod  # noqa: E402


def make_client(kind: str, replay_dir: str | None = None):
    if kind == "replay":
        from app.vision.replay import ReplayClient
        return ReplayClient(Path(replay_dir))
    if kind == "gemini":
        from app.vision.gemini import GeminiVisionClient
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("set GEMINI_API_KEY to use --client gemini")
        return GeminiVisionClient(key)
    return MockVisionClient()


def baseline(video: Path, client) -> tuple[list[Issue], Usage, float]:
    """The standard approach: send the whole video to the model with one prompt. No detectors, no verification."""
    from app.media import ingest
    usage = Usage()
    t0 = time.perf_counter()
    info = ingest.episode_info(ingest.probe(video))
    cands = client.review_video(video, info, usage)
    issues = [Issue(id=f"b{i}", timecode=c.t, category=c.category, description=c.hint,
                    severity=c.severity_hint) for i, c in enumerate(cands, 1)]
    return issues, usage, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--examples", action="store_true", help="folder uses Foxelli's layout (series/episode/vN.mp4 + notes.json)")
    ap.add_argument("--only", default="", help="substring filter on the cut name")
    ap.add_argument("--judge", choices=["none", "token", "gemini", "gemini-loose"], default="none",
                    help="how a prediction is matched to a note: time window only, word overlap, or a Gemini judge")
    ap.add_argument("--series", action="store_true", help="give the reviewer each series' bible and cast images")
    ap.add_argument("--client", choices=["mock", "gemini", "replay"], default="mock")
    ap.add_argument("--replay-dir", default=None, help="with --client replay: a debug dir of saved model replies")
    ap.add_argument("--ablate", action="append", default=[], help="visual | audio | story | model")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--lenient", action="store_true", help="ignore category when matching")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    client = make_client(a.client, a.replay_dir)
    judge = {"none": None, "token": judge_mod.token_judge}.get(a.judge)
    if a.judge.startswith("gemini"):
        judge_usage = Usage()
        judge = judge_mod.GeminiJudge(client if a.client == "gemini" else make_client("gemini"), judge_usage,
                                      loose=a.judge == "gemini-loose")
    scores, rows, details = [], [], []
    if a.examples:
        items = [(n, v, g) for n, v, g in ev.load_examples(Path(a.folder)) if any(o in n.lower() for o in a.only.lower().split("|"))]
        a.lenient = True        # the real notes are free text, so category cannot be matched; time window only
    else:
        items = []
        for video in sorted(Path(a.folder).glob("*.mp4")):
            notes = video.with_suffix(".notes.json")
            if not notes.exists():
                print(f"skip {video.name}: no notes file", file=sys.stderr)
                continue
            items.append((video.name, video, ev.load_gold(notes)))
    import re as _re
    for name, video, gold in items:
        slug = _re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        base = os.environ.get("EPISODE_DEBUG_BASE")
        if base:                                            # keep each cut's raw model replies in its own folder
            os.environ["EPISODE_DEBUG_DIR"] = str(Path(base) / slug)
        if a.client == "replay":
            client = make_client("replay", str(Path(a.replay_dir) / slug))
        if a.baseline:
            issues, usage, secs = baseline(video, client)
            cost, peak = usage.cost_usd, 0.0
        else:
            series_dir = video.parents[1] if a.examples else None
            series_ctx = None
            if a.series and series_dir is not None:
                series_ctx = series_mod.from_dir(series_dir, 3500, 8)
            with tempfile.TemporaryDirectory() as td:
                res = run_review(video, client, Path(td) / "job", disabled=frozenset(a.ablate),
                                 use_model_passes="model" not in a.ablate, series=series_ctx,
                                 series_name=series_dir.name if series_dir is not None else "")
            issues, secs, cost, peak = res.issues, res.usage.seconds, res.usage.cost_usd, res.usage.peak_rss_mb
        trace: list = []
        s = ev.score(name, issues, gold, a.window, not a.lenient, cost, secs, peak, judge, trace)
        scores.append(s)
        details.append({"cut": name, "issues": [i.model_dump() for i in issues], "pairs": trace,
                        "per_stage": ({k: v.model_dump() for k, v in res.usage.per_stage.items()} if not a.baseline else {}),
                        "degraded": (res.usage.degraded_reason if not a.baseline else "")})
        print(f"{name}: recall {s.recall:.0%} ({s.matched}/{s.gold}), false positives "
              f"{s.false_positive_rate:.0%} ({s.predicted - s.matched}/{s.predicted}), {secs:.1f}s, ${cost:.4f}")
        for g in s.missed:
            print(f"   missed  {g.timecode:6.1f}s {g.category}: {g.description}")
        for p in s.unmatched:
            print(f"   extra   {p.timecode:6.1f}s {p.category}: {p.description}")
    summary = ev.summarise(scores)
    if a.judge.startswith("gemini"):
        summary["judge_cost_usd"] = round(judge_usage.cost_usd, 4)
    print(json.dumps(summary, indent=2))
    out = Path(a.out) if a.out else Path(__file__).parent / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "summary": summary, "details": details,
                               "episodes": [asdict(s) for s in scores]}, indent=2, default=lambda o: o.model_dump()),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
