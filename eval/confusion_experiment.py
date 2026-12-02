"""Confusion experiment: can model UNCERTAINTY about a shot predict where strategists wrote "not clear" notes?

For every shot of a cut we show a blind first-time viewer (no series context) one frame per shot and ask who, where
and what, three times at high temperature. Where the three answers disagree, or the model says "unclear" or reports
low confidence, a first-time viewer would probably be confused too. We then test those signals against the shots that
carry strategist notes, and compare with a trivial duration baseline.

Usage: GEMINI_API_KEY=... python eval/confusion_experiment.py microdrama-review-examples
Raw replies and features are cached under eval/results/ (git-ignored), so re-running the analysis costs nothing."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import load_thresholds  # noqa: E402
from app.media import ingest, shots as shotmod  # noqa: E402
from app.schemas import Usage  # noqa: E402

RESULTS = Path(__file__).parent / "results"
CACHE = RESULTS / "confusion_features.json"
CUTS = [c for c in os.environ.get("CONFUSION_CUTS", "").split("|") if c]   # substrings of cut names; empty = all
SAMPLES = 3
CLARITY_RX = re.compile(r"not clear|unclear|what is|whats|what's|what s|who |why |purpose|nothing is clear|\?", re.I)

PROMPT = """You are a viewer watching a vertical short drama for the very first time. You know nothing about the story, the
characters or the show. Below are the shots of one episode in order, one frame per shot. For EACH shot answer from the
picture and the shots before it only:
- "who": the main person or subject (describe their look), or "unclear" if you cannot tell who or what it is
- "where": the location, or "unclear" if you cannot tell where we are
- "doing": what is happening, in at most 8 words, or "unclear" if you cannot tell
- "sure": 0 to 10, how sure you are that a first-time viewer would understand this shot (10 = completely)
Be honest: if a frame is empty, dark, cropped, far away or shows something you cannot identify, say "unclear".
Reply with JSON only: a list with one object per shot: {"shot": id, "who": text, "where": text, "doing": text, "sure": number}."""


def load_cuts(root: Path):
    for nj in sorted(root.glob("*/Episode*/notes.json")):
        d = json.loads(nj.read_text(encoding="utf-8"))
        for v in d["versions"]:
            name = f"{d['series']} {d['episode']} v{v['version']}"
            if v["notes"] and (not CUTS or any(c.lower() in name.lower() for c in CUTS)):
                yield name, nj.parent / v["video"], v["notes"]


def frames_for(video: Path, td: Path):
    th = load_thresholds()
    scan = ingest.scan_frames(video, th.shots.analysis_width)
    shots = shotmod.detect_shots(scan, th.shots)
    shotmod.extract_keyframes(video, shots, td / "kf")
    out = []
    for sh in shots:
        if not sh.keyframes:
            continue
        img = cv2.imread(sh.keyframes[len(sh.keyframes) // 2])
        if img is None:
            continue
        h, w = img.shape[:2]
        sc = 512 / max(h, w)
        if sc < 1:
            img = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            out.append((sh, buf.tobytes()))
    return out


def sample_once(client, frames, usage: Usage, k: int):
    parts = [("text", PROMPT)]
    for sh, jpg in frames:
        parts.append(("text", f"Shot {sh.id}:"))
        parts.append(("image", jpg))
    parts.append(("text", "Answer for every shot now."))
    local = Usage()
    txt = client.complete(parts, local, 1.0)
    usage.tokens_in += local.tokens_in
    usage.tokens_out += local.tokens_out
    usage.cost_usd += local.cost_usd
    m = re.search(r"\[.*\]", txt, re.S)
    try:
        data = json.loads(m.group(0)) if m else []
    except ValueError:
        data = []
    return {int(d["shot"]): d for d in data if isinstance(d, dict) and "shot" in d}


def embed(client, texts: list[str]) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), 100):
        r = client._client.models.embed_content(model="gemini-embedding-001", contents=texts[i:i + 100])
        vecs += [e.values for e in r.embeddings]
    v = np.array(vecs, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def build_features(root: Path) -> list[dict]:
    from app.vision.gemini import GeminiVisionClient
    client = GeminiVisionClient(os.environ["GEMINI_API_KEY"])
    usage = Usage()
    rows: list[dict] = []
    for name, video, notes in load_cuts(root):
        with tempfile.TemporaryDirectory() as td:
            frames = frames_for(video, Path(td))
        with ThreadPoolExecutor(max_workers=SAMPLES) as ex:
            samples = list(ex.map(lambda k: sample_once(client, frames, usage, k), range(SAMPLES)))
        slug = re.sub(r"[^A-Za-z0-9]+", "_", name)
        (RESULTS / "debug" / "confusion").mkdir(parents=True, exist_ok=True)
        (RESULTS / "debug" / "confusion" / f"{slug}.json").write_text(json.dumps(samples), encoding="utf-8")
        rows += features_for(client, name, frames, samples, notes)
        print(f"{name}: {len(frames)} shots, {sum(1 for s in samples if s)} usable samples, cost so far ${usage.cost_usd:.3f}", flush=True)
    print(f"total model cost ${usage.cost_usd:.3f}")
    return rows


def features_for(client, name, frames, samples, notes) -> list[dict]:
    fields = ("who", "where", "doing")
    texts, index = [], {}
    for sh, _ in frames:
        for si, s in enumerate(samples):
            a = s.get(sh.id)
            for f in fields:
                index[(sh.id, si, f)] = len(texts)
                texts.append(str(a.get(f, "")) if a else "")
    emb = embed(client, texts)
    times = [n["time"] for n in notes]
    rows = []
    for sh, _ in frames:
        feats = {}
        for f in fields:
            idx = [index[(sh.id, si, f)] for si, s in enumerate(samples) if s.get(sh.id)]
            if len(idx) >= 2:
                sims = [float(emb[a] @ emb[b]) for ai, a in enumerate(idx) for b in idx[ai + 1:]]
                feats[f"dis_{f}"] = 1.0 - float(np.mean(sims))
            else:
                feats[f"dis_{f}"] = 0.0
        answers = [s[sh.id] for s in samples if s.get(sh.id)]
        sure = [float(a.get("sure", 5)) for a in answers] or [5.0]
        unclear = sum(1 for a in answers for f in fields if "unclear" in str(a.get(f, "")).lower())
        in_shot = [n for n in notes if sh.start - 0.5 <= n["time"] < sh.end + 0.5]
        rows.append({"cut": name, "shot": sh.id, "dur": sh.end - sh.start, **feats,
                     "dis_all": float(np.mean([feats[f"dis_{f}"] for f in fields])), "unsure": 10.0 - float(np.mean(sure)),
                     "sure_spread": float(np.std(sure)), "unclear": unclear / max(1, len(answers) * len(fields)),
                     "any_note": int(bool(in_shot)), "clarity_note": int(any(CLARITY_RX.search(n["text"]) for n in in_shot))})
    return rows


def analyse(rows: list[dict]) -> None:
    from sklearn.metrics import roc_auc_score
    cuts = sorted({r["cut"] for r in rows})
    signals = ["dis_all", "dis_who", "dis_where", "dis_doing", "unsure", "sure_spread", "unclear", "dur"]
    print(f"\n{len(rows)} shots, {sum(r['any_note'] for r in rows)} with a note, {sum(r['clarity_note'] for r in rows)} with a clarity note")

    def auc_within(sig, label, rows_subset):
        """Mean of per-cut AUCs, so differences in how many notes a cut has do not leak in."""
        vals = []
        for c in cuts:
            r = [x for x in rows_subset if x["cut"] == c]
            y = [x[label] for x in r]
            if 0 < sum(y) < len(y):
                vals.append(roc_auc_score(y, [x[sig] for x in r]))
        return float(np.mean(vals)) if vals else float("nan")

    print(f"\n{'signal':12s} {'AUC: clarity note':>18s} {'AUC: any note':>15s}   (0.50 = no signal; mean over cuts)")
    for s in signals:
        print(f"{s:12s} {auc_within(s, 'clarity_note', rows):18.2f} {auc_within(s, 'any_note', rows):15.2f}")

    # Duration is a confound: longer shots simply hold more notes. Compare within similar-length shots.
    durs = np.array([r["dur"] for r in rows])
    q = np.quantile(durs, [1 / 3, 2 / 3])
    print("\nWithin similar shot length (terciles), AUC for the clarity-note label:")
    for s in ("dis_all", "unsure", "unclear"):
        out = []
        for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 1e9)):
            sub = [r for r in rows if lo < r["dur"] <= hi]
            y = [r["clarity_note"] for r in sub]
            out.append(roc_auc_score(y, [r[s] for r in sub]) if 0 < sum(y) < len(y) else float("nan"))
        print(f"  {s:10s} short {out[0]:.2f}  medium {out[1]:.2f}  long {out[2]:.2f}")

    # Top-K: of the 25% most confusing shots by the model, what share of clarity notes do they hold, vs time they take?
    print("\nTop 25% of shots per cut by each signal: share of clarity notes held vs share of running time used")
    for s in ("dis_all", "unsure", "unclear", "dur"):
        hit = tot = 0
        cover = total_t = 0.0
        for c in cuts:
            r = sorted([x for x in rows if x["cut"] == c], key=lambda x: -x[s])
            k = max(3, int(round(0.25 * len(r))))
            hit += sum(x["clarity_note"] for x in r[:k])
            tot += sum(x["clarity_note"] for x in r)
            cover += sum(x["dur"] for x in r[:k])
            total_t += sum(x["dur"] for x in r)
        print(f"  {s:10s} holds {hit / max(tot, 1):4.0%} of clarity-note shots using {cover / total_t:4.0%} of the running time")


def main(root: Path) -> int:
    if CACHE.exists():
        rows = json.loads(CACHE.read_text())
    else:
        rows = build_features(root)
        CACHE.write_text(json.dumps(rows), encoding="utf-8")
    analyse(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "microdrama-review-examples")))
