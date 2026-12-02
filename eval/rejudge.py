"""Re-judge the saved (note, prediction) pairs of an eval result file with the strict and the lenient judge.
Costs a few cents and no episode is re-run. Usage: python eval/rejudge.py eval/results/abl_C.json [more.json ...]"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.judge import GeminiJudge  # noqa: E402
from app.schemas import Issue, Usage  # noqa: E402
from app.vision.gemini import GeminiVisionClient  # noqa: E402
from app import evaluation as ev  # noqa: E402


def main(paths: list[str]) -> int:
    client = GeminiVisionClient(os.environ["GEMINI_API_KEY"])
    usage = Usage()
    judges = {"strict": GeminiJudge(client, usage), "loose": GeminiJudge(client, usage, loose=True)}
    totals = {"gold": 0, "strict": 0, "loose": 0, "pred": 0}
    for path in paths:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        for e, det in zip(d["episodes"], d["details"]):
            pairs = det["pairs"]
            # the pairs saved by run_eval hold the judge's verdicts for ONE judge; ask both judges afresh
            mk = lambda t, text: Issue(id="x", timecode=t, category="clarity", description=text, severity="minor")
            objs = [(mk(p["pred_t"], p["pred"]), ev.Gold(p["gold_t"], "note", p["gold"])) for p in pairs]
            row = {}
            for name, judge in judges.items():
                verdicts = judge(objs) if objs else []
                cands = sorted((p["dt"], k) for k, (p, v) in enumerate(zip(pairs, verdicts)) if v)
                used_g, used_p, n = set(), set(), 0
                for _, k in cands:
                    g, pr = (pairs[k]["gold_t"], pairs[k]["gold"]), (pairs[k]["pred_t"], pairs[k]["pred"])
                    if g in used_g or pr in used_p:
                        continue
                    used_g.add(g)
                    used_p.add(pr)
                    n += 1
                row[name] = n
            print(f"{e['name'][:44]:44s} gold={e['gold']:3d} pred={e['predicted']:3d} strict={row['strict']:2d} loose={row['loose']:2d}")
            totals["gold"] += e["gold"]
            totals["pred"] += e["predicted"]
            totals["strict"] += row["strict"]
            totals["loose"] += row["loose"]
    g = totals["gold"]
    print(f"TOTAL gold={g} predicted={totals['pred']} strict={totals['strict']} ({totals['strict'] / g:.0%}) "
          f"loose={totals['loose']} ({totals['loose'] / g:.0%}) judge cost ${usage.cost_usd:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
