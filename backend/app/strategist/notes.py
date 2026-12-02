"""Parse model replies into notes, merge duplicates across overlapping windows and repeated passes, and keep the
list at a density a strategist would write."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from ..schemas import Candidate, Category

CATS = {"character_consistency", "continuity", "visual_defect", "audio", "story",
        "clarity", "pacing", "shot_choice", "performance", "edit_suggestion"}
ALIASES = {"shot": "shot_choice", "framing": "shot_choice", "voice": "audio", "delivery": "performance",
           "emotion": "performance", "edit": "edit_suggestion", "visual": "visual_defect",
           "consistency": "character_consistency", "logic": "story", "hook": "story", "ending": "story"}
STOP = set("the a an and or of to in on at is are was were it this that for with as by be not but his her their he she they "
           "them there then so too very its it's".split())


@dataclass
class Note:
    t: float
    category: str
    text: str
    severity: str = "minor"
    confidence: float = 0.6
    passes: set[int] = field(default_factory=set)


def parse_time(v, t0: float, t1: float) -> float | None:
    """Accepts 'm:ss.s', 'h:mm:ss', or seconds as a number. Returns absolute seconds clamped to the window."""
    if isinstance(v, (int, float)):
        rel = float(v)
    else:
        s = str(v).strip().lower().rstrip("s").strip()
        m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", s)
        if m:
            h, mi, sec = m.groups()
            rel = int(h or 0) * 3600 + int(mi) * 60 + float(sec)
        else:
            try:
                rel = float(s)
            except ValueError:
                return None
    if rel < 0:
        return None
    return min(t1, t0 + rel) if rel <= (t1 - t0) + 2.0 else None      # more than 2 s past the clip end: not a valid time


def parse_response(text: str, t0: float, t1: float, pass_index: int = 0) -> list[Note]:
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return []
    out: list[Note] = []
    for d in data if isinstance(data, list) else []:
        if not isinstance(d, dict):
            continue
        t = parse_time(d.get("t", d.get("time")), t0, t1)
        raw_note = d.get("note", d.get("text", ""))
        body = "" if raw_note is None else str(raw_note).strip()
        if t is None or len(body) < 6 or body.lower() in ("null", "none", "ok", "n/a"):
            continue                                  # per-shot replies use null for a shot that needs nothing
        cat = str(d.get("category", "")).strip().lower().replace("-", "_").replace(" ", "_")
        cat = cat if cat in CATS else ALIASES.get(cat, "clarity")
        sev = "critical" if str(d.get("severity", "")).lower() == "critical" else "minor"
        try:
            if d.get("problem_score") is not None:
                score = float(d["problem_score"])
                if score < 3:
                    continue                          # below the bar the prompt sets for a note
                conf = min(1.0, max(0.0, score / 10.0))
            else:
                conf = min(1.0, max(0.0, float(d.get("confidence", 0.6))))
        except (TypeError, ValueError):
            conf = 0.6
        out.append(Note(t=t, category=cat, text=body, severity=sev, confidence=conf, passes={pass_index}))
    return out


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", s.lower()) if w not in STOP and len(w) > 2}


def similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def merge_notes(notes: list[Note], window_s: float, sim: float) -> list[Note]:
    """Cluster notes about the same moment. Two notes join a cluster when they are close in time and either say
    similar things or share a category. The cluster keeps its most confident text and remembers which passes found it."""
    clusters: list[list[Note]] = []
    for n in sorted(notes, key=lambda x: x.t):
        placed = False
        for c in reversed(clusters):
            if n.t - c[-1].t > window_s:
                break
            if any(similarity(n.text, m.text) >= sim or (n.category == m.category and abs(n.t - m.t) <= window_s / 2)
                   for m in c):
                c.append(n)
                placed = True
                break
        if not placed:
            clusters.append([n])
    merged = []
    for c in clusters:
        best = max(c, key=lambda x: (x.confidence, len(x.text)))
        passes = set().union(*(m.passes for m in c))
        merged.append(Note(t=min(m.t for m in c) if len(c) > 1 and abs(best.t - min(m.t for m in c)) < 1.0 else best.t,
                           category=best.category, text=best.text,
                           severity="critical" if any(m.severity == "critical" for m in c) else best.severity,
                           confidence=best.confidence, passes=passes))
    return merged


def apply_consensus(notes: list[Note], n_passes: int, min_support: int) -> list[Note]:
    kept = []
    for n in notes:
        support = len(n.passes)
        if support < min_support:
            continue
        # agreement raises confidence: a note several independent runs produced is more likely a real issue
        n.confidence = round(min(1.0, n.confidence * (0.7 + 0.3 * support / max(1, n_passes))), 3)
        kept.append(n)
    return kept


def limit_density(notes: list[Note], duration: float, max_per_min: float, min_total: int,
                  weights: dict | None = None) -> list[Note]:
    """Keep the strongest notes. `weights` scales a category's rank: pacing and shot-choice notes were the most
    frequent and the least often matched, so they rank a little lower than clarity, voice and performance notes."""
    cap = max(min_total, math.ceil(duration / 60.0 * max_per_min))
    if len(notes) <= cap:
        return sorted(notes, key=lambda n: n.t)
    w = weights or {}
    ranked = sorted(notes, key=lambda n: -(w.get(n.category, 1.0) * n.confidence + (0.15 if n.severity == "critical" else 0.0)
                                           + 0.05 * len(n.passes)))
    return sorted(ranked[:cap], key=lambda n: n.t)


def to_candidates(notes: list[Note]) -> list[Candidate]:
    return [Candidate(t=n.t, category=n.category, detector="strategist", score=n.confidence, hint=n.text,
                      severity_hint=n.severity, shots=[]) for n in notes]
