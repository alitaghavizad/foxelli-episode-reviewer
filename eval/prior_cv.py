"""Leave-one-series-out test of whether shot features predict where strategists leave notes.
Reads eval/results/shot_features.json (made by learn_prior.py). Offline, no model calls."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn_prior import FEATURES  # noqa: E402

rows = json.loads((Path(__file__).parent / "results" / "shot_features.json").read_text())
series = sorted({r["series"] for r in rows})
X_all = np.array([[r[f] for f in FEATURES] for r in rows], float)
y_all = np.array([1 if r["noted"] else 0 for r in rows])
ser_all = np.array([r["series"] for r in rows])
cut_all = np.array([r["cut"] for r in rows])
print(f"{len(rows)} shots from {len(set(cut_all))} cuts, {y_all.sum()} noted ({y_all.mean():.0%})")

aucs, recalls, random_recalls = [], [], []
pooled_p, pooled_y = np.zeros(len(rows)), y_all
for held in series:
    tr, te = ser_all != held, ser_all == held
    sc = StandardScaler().fit(X_all[tr])
    clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(sc.transform(X_all[tr]), y_all[tr])
    p = clf.predict_proba(sc.transform(X_all[te]))[:, 1]
    pooled_p[te] = p
    auc = roc_auc_score(y_all[te], p) if 0 < y_all[te].sum() < te.sum() else float("nan")
    aucs.append(auc)
    # top-K recall: pick the K shots the model likes most in each held-out cut; what share of notes fall inside?
    rec, rnd = [], []
    for cut in sorted(set(cut_all[te])):
        m = (cut_all == cut) & te
        idx = np.where(m)[0]
        k = max(3, math.ceil(0.25 * len(idx)))
        order = idx[np.argsort(-pooled_p[idx])][:k]
        notes_total = sum(rows[i]["noted"] for i in idx)
        notes_hit = sum(rows[i]["noted"] for i in order)
        rec.append((notes_hit, notes_total))
        rnd.append((notes_total * k / len(idx), notes_total))
    r = sum(a for a, _ in rec) / sum(b for _, b in rec)
    rr = sum(a for a, _ in rnd) / sum(b for _, b in rnd)
    recalls.append(r)
    random_recalls.append(rr)
    print(f"held out {held[:28]:28s} AUC={auc:.2f}  notes inside the top-25% shots: model {r:.0%} vs random {rr:.0%}")

print(f"\nmean AUC {np.nanmean(aucs):.2f} (0.50 = no signal)")
print(f"top-25% shots hold {np.mean(recalls):.0%} of notes (random {np.mean(random_recalls):.0%})")
if 0 < y_all.sum() < len(y_all):
    print(f"pooled out-of-series AUC {roc_auc_score(pooled_y, pooled_p):.2f}")
sc = StandardScaler().fit(X_all)
clf = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(sc.transform(X_all), y_all)
print("\nfeature weights (standardised; positive = more notes):")
for f, w in sorted(zip(FEATURES, clf.coef_[0]), key=lambda x: -abs(x[1])):
    print(f"  {f:16s} {w:+.2f}")
