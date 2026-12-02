"""Stage 5: merge, rank and format the final issue list."""
from __future__ import annotations

import re

from ..schemas import Candidate, Issue, Verdict

_SENT = re.compile(r"(?<=[.!?])\s+")


def one_sentence(text: str, fallback: str) -> str:
    t = (text or fallback or "").strip().replace("\n", " ")
    t = _SENT.split(t)[0].strip() if t else fallback
    if t and t[-1] not in ".!?":
        t += "."
    return t[0].upper() + t[1:] if t else t


def merge(pairs: list[tuple[Candidate, Verdict]], th) -> list[Issue]:
    window = th.merge.window_s
    pairs = sorted(pairs, key=lambda p: (p[0].category, p[0].t))
    groups: list[list[tuple[Candidate, Verdict]]] = []
    for p in pairs:
        if groups and groups[-1][-1][0].category == p[0].category and p[0].t - groups[-1][-1][0].t <= window:
            groups[-1].append(p)
        else:
            groups.append([p])
    issues: list[tuple[float, Issue]] = []
    for g in groups:
        best = max(g, key=lambda p: p[1].confidence)
        c, v = best
        severity = "critical" if any(x[1].severity == "critical" for x in g) else "minor"
        evidence = {"shots": sorted({s for x in g for s in x[0].shots}),
                    "detectors": sorted({x[0].detector for x in g}), "confidence": round(v.confidence, 2)}
        issue = Issue(id="", timecode=round(min(x[0].t for x in g), 2), end=c.end, category=c.category,
                      description=one_sentence(v.description, c.hint), severity=severity, evidence=evidence)
        rank = (2.0 if severity == "critical" else 1.0) + v.confidence + 0.05 * len(g)
        issues.append((rank, issue))
    issues.sort(key=lambda x: -x[0])
    import os
    kept = [i for _, i in issues[: int(os.environ.get("EPISODE_MAX_ISSUES", th.merge.max_issues))]]
    kept.sort(key=lambda i: i.timecode)
    for n, i in enumerate(kept, 1):
        i.id = f"i{n}"
    return kept
