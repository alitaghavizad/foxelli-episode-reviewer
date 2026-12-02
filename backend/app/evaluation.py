"""Evaluation harness: match predicted issues against a strategist's notes and report the scoring axes
(recall, false positives, timecode error, cost, time). The note format is flexible until real data arrives."""
from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .schemas import Issue

CATEGORY_ALIASES = {
    "character": "character_consistency", "character consistency": "character_consistency",
    "consistency": "character_consistency", "continuity": "continuity", "visual": "visual_defect",
    "visual defect": "visual_defect", "visual defects": "visual_defect", "defect": "visual_defect",
    "audio": "audio", "sound": "audio", "voice": "audio", "story": "story", "pacing": "story", "hook": "story",
}


def parse_timecode(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", s)      # [h:]m:s
    if m:
        h, mi, sec = m.groups()
        return int(h or 0) * 3600 + int(mi) * 60 + float(sec)
    return float(s.rstrip("s"))


def norm_category(c: str) -> str:
    c = (c or "").strip().lower().replace("-", "_")
    return CATEGORY_ALIASES.get(c.replace("_", " "), c if c in CATEGORY_ALIASES.values() else "visual_defect")


@dataclass
class Gold:
    timecode: float
    category: str
    description: str = ""
    severity: str = "minor"


def load_gold(path: Path) -> list[Gold]:
    """Accepts a JSON list of {timecode|time|t, category, description|note, severity}."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("notes") or raw.get("issues") or []
    out = []
    for r in raw:
        t = r.get("timecode", r.get("time", r.get("t", 0)))
        out.append(Gold(parse_timecode(t), norm_category(r.get("category", "")),
                        str(r.get("description", r.get("note", ""))), r.get("severity", "minor")))
    return out


@dataclass
class EpisodeScore:
    name: str
    gold: int
    predicted: int
    matched: int
    recall: float
    precision: float
    false_positive_rate: float
    timecode_errors: list[float] = field(default_factory=list)
    recall_by_category: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    missed: list[Gold] = field(default_factory=list)
    unmatched: list[Issue] = field(default_factory=list)
    matched_time_only: int = 0
    recall_time_only: float = 0.0


def match(pred: list[Issue], gold: list[Gold], window: float = 2.0, strict_category: bool = True,
          judge: Optional[Callable[[list], list]] = None, trace: Optional[list] = None) -> list[tuple[Issue, Gold]]:
    """One-to-one matching. A pair is a candidate when it is inside the time window (and, if strict, in the same
    category). With a judge, a candidate also has to be judged to describe the same issue. Closest in time wins."""
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            dt = abs(p.timecode - g.timecode)
            if dt <= window and (p.category == g.category or not strict_category):
                cands.append((dt, i, j))
    if judge and cands:
        verdicts = judge([(pred[i], gold[j]) for _, i, j in cands])
        if trace is not None:
            trace.extend({"dt": round(dt, 2), "gold_t": gold[j].timecode, "gold": gold[j].description,
                          "pred_t": pred[i].timecode, "pred": pred[i].description, "same": bool(ok)}
                         for (dt, i, j), ok in zip(cands, verdicts))
        cands = [c for c, ok in zip(cands, verdicts) if ok]
    cands.sort()
    used_p, used_g, out = set(), set(), []
    for dt, i, j in cands:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((pred[i], gold[j]))
    return out


def score(name: str, pred: list[Issue], gold: list[Gold], window: float = 2.0, strict_category: bool = True,
          cost: float = 0.0, seconds: float = 0.0, peak_rss: float = 0.0, judge=None,
          trace: Optional[list] = None) -> EpisodeScore:
    m = match(pred, gold, window, strict_category, judge, trace)
    t_only = match(pred, gold, window, False, None)           # time window only, ignoring meaning and category
    matched_g = {id(g) for _, g in m}
    matched_p = {id(p) for p, _ in m}
    by_cat: dict[str, list[int]] = {}
    for g in gold:
        by_cat.setdefault(g.category, []).append(1 if id(g) in matched_g else 0)
    return EpisodeScore(
        name=name, gold=len(gold), predicted=len(pred), matched=len(m),
        recall=len(m) / len(gold) if gold else 1.0,
        precision=len(m) / len(pred) if pred else 1.0,
        false_positive_rate=(len(pred) - len(m)) / len(pred) if pred else 0.0,
        timecode_errors=[abs(p.timecode - g.timecode) for p, g in m],
        recall_by_category={k: sum(v) / len(v) for k, v in by_cat.items()},
        cost_usd=cost, seconds=seconds, peak_rss_mb=peak_rss,
        missed=[g for g in gold if id(g) not in matched_g],
        unmatched=[p for p in pred if id(p) not in matched_p],
        matched_time_only=len(t_only), recall_time_only=len(t_only) / len(gold) if gold else 1.0,
    )


def summarise(scores: list[EpisodeScore]) -> dict:
    g = sum(s.gold for s in scores)
    m = sum(s.matched for s in scores)
    p = sum(s.predicted for s in scores)
    errs = [e for s in scores for e in s.timecode_errors]
    cats: dict[str, list[float]] = {}
    for s in scores:
        for k, v in s.recall_by_category.items():
            cats.setdefault(k, []).append(v)
    return {
        "episodes": len(scores), "gold_notes": g, "predicted": p, "matched": m,
        "recall": round(m / g, 3) if g else None,
        "recall_time_window_only": round(sum(s.matched_time_only for s in scores) / g, 3) if g else None,
        "false_positive_rate": round((p - m) / p, 3) if p else 0.0,
        "median_timecode_error_s": round(statistics.median(errs), 2) if errs else None,
        "p90_timecode_error_s": round(sorted(errs)[int(0.9 * (len(errs) - 1))], 2) if errs else None,
        "recall_by_category": {k: round(sum(v) / len(v), 3) for k, v in cats.items()},
        "total_cost_usd": round(sum(s.cost_usd for s in scores), 4),
        "mean_seconds": round(sum(s.seconds for s in scores) / len(scores), 1) if scores else None,
        "max_peak_rss_mb": round(max((s.peak_rss_mb for s in scores), default=0.0), 0),
    }


def load_examples(root: Path):
    """Foxelli example layout: <series>/<episode>/vN.mp4 with notes.json holding notes per version.
    A note on version N was written while watching vN.mp4, so each cut is scored only against its own notes.
    Yields (name, video_path, [Gold]) for every cut that has at least one note."""
    root = Path(root)
    for nj in sorted(root.glob("*/Episode*/notes.json")):
        d = json.loads(nj.read_text(encoding="utf-8"))
        for v in d["versions"]:
            if not v.get("notes"):
                continue
            gold = [Gold(float(n["time"]), "note", n.get("text", "")) for n in v["notes"]]
            yield f"{d['series']} {d['episode']} v{v['version']}", nj.parent / v["video"], gold
