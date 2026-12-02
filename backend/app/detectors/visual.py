"""Stage 3 (visual): cheap candidate detectors. High recall; the verification stage supplies precision.
Each detector returns a list of Candidate and never raises for missing optional models."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..media import mp
from ..media.ingest import grab_frame_at
from ..media.shots import find_flashes, hist_distance
from ..pipeline.context import Ctx
from ..schemas import Candidate


def save_frames(ctx: Ctx, indices: list[int], tag: str) -> list[str]:
    out = []
    d = ctx.workdir / "evidence"
    for idx in indices:
        idx = max(0, idx)
        p = grab_frame_at(ctx.video, idx / ctx.scan.fps, d / f"{tag}_{idx}.jpg")
        if p:
            out.append(p)
    return out


def _mid(sh) -> int:
    return (sh.start_frame + sh.end_frame) // 2


def _shot_frames(ctx: Ctx, a: int, b: int) -> list[str]:
    sa, sb = ctx.shots[a], ctx.shots[b]
    return [sa.keyframes[len(sa.keyframes) // 2]] * bool(sa.keyframes) + [sb.keyframes[len(sb.keyframes) // 2]] * bool(sb.keyframes)


# --------------------------------------------------------------------------- character consistency
def character_consistency(ctx: Ctx) -> list[Candidate]:
    th = ctx.th
    out: list[Candidate] = []
    bible = ctx.bible
    if bible is None:
        return out
    grey_low = getattr(th.face, "drift_grey_low", 0.10)
    same_thr = th.face.same_character_cosine
    seen: set[tuple] = set()
    ids = sorted(bible.by_shot)
    for i, a in enumerate(ids):
        for b in ids[i + 1:i + 4]:                      # compare with the next few shots that have faces
            for oa in bible.by_shot[a][:2]:
                for ob in bible.by_shot[b][:2]:
                    if oa.emb is None or ob.emb is None:
                        continue
                    cos = float(np.dot(oa.emb, ob.emb))
                    t = ctx.shots[b].start
                    out_d = (np.nan if oa.outfit is None or ob.outfit is None else hist_distance(oa.outfit, ob.outfit))
                    hair_d = (np.nan if oa.hair is None or ob.hair is None else hist_distance(oa.hair, ob.hair))
                    sim_context = (not np.isnan(out_d) and out_d < 0.45) or (not np.isnan(hair_d) and hair_d < 0.45)
                    if grey_low < cos < same_thr and (sim_context or ctx.face_backend and ctx.face_backend.strong):
                        score = float(np.clip(0.5 + 0.5 * (same_thr - cos) / (same_thr - grey_low), 0, 1))
                        if ("face", a, b) not in seen:
                            seen.add(("face", a, b))
                            out.append(Candidate(
                                t=t, category="character_consistency", detector="face_drift", score=score,
                                hint=f"face of the character in shot {a} looks different in shot {b} (similarity {cos:.2f})",
                                shots=[a, b], evidence_frames=[oa.frame, ob.frame], severity_hint="critical"))
                    elif cos >= same_thr:
                        if not np.isnan(out_d) and out_d > th.outfit.hist_distance and ("outfit", a, b) not in seen:
                            seen.add(("outfit", a, b))
                            out.append(Candidate(
                                t=t, category="character_consistency", detector="outfit_change",
                                score=float(np.clip(out_d, 0, 1)),
                                hint=f"outfit of the same character changes between shot {a} and shot {b}",
                                shots=[a, b], evidence_frames=[oa.frame, ob.frame]))
                        if not np.isnan(hair_d) and hair_d > th.outfit.hair_distance and ("hair", a, b) not in seen:
                            seen.add(("hair", a, b))
                            out.append(Candidate(
                                t=t, category="character_consistency", detector="hair_change",
                                score=float(np.clip(hair_d, 0, 1)),
                                hint=f"hair of the same character changes between shot {a} and shot {b}",
                                shots=[a, b], evidence_frames=[oa.frame, ob.frame]))
    return out


# --------------------------------------------------------------------------- continuity
def _orb_layout(pa: str, pb: str, min_matches: int):
    a, b = cv2.imread(pa, cv2.IMREAD_GRAYSCALE), cv2.imread(pb, cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return None
    orb = cv2.ORB_create(1000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < min_matches:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if mask is None:
        return None
    return 1.0 - float(mask.sum()) / len(good), len(good)


def continuity(ctx: Ctx) -> list[Candidate]:
    th = ctx.th.continuity
    out: list[Candidate] = []
    sc = ctx.scan
    for a in range(len(ctx.shots) - 1):
        sa, sb = ctx.shots[a], ctx.shots[a + 1]
        ha = sc.hist[sa.start_frame:sa.end_frame + 1].mean(axis=0)
        hb = sc.hist[sb.start_frame:sb.end_frame + 1].mean(axis=0)
        same_scene = (1.0 - hist_distance(ha, hb)) > th.same_scene_corr
        la = float(sc.gray[sa.start_frame:sa.end_frame + 1].mean()) / 255.0
        lb = float(sc.gray[sb.start_frame:sb.end_frame + 1].mean()) / 255.0
        ca = sc.mean_rgb[sa.start_frame:sa.end_frame + 1].mean(axis=0)
        cb = sc.mean_rgb[sb.start_frame:sb.end_frame + 1].mean(axis=0)
        dl, dc = abs(la - lb), float(np.linalg.norm((ca - ca.mean()) - (cb - cb.mean())))
        frames = _shot_frames(ctx, a, a + 1)
        lay = _orb_layout(frames[0], frames[1], int(th.min_matches)) if len(frames) == 2 else None
        # ORB geometry is robust to exposure changes, so it also identifies "same place, different light".
        same_place = same_scene or (lay is not None and lay[0] < 0.5)
        if same_place and (dl > th.brightness_delta or dc > th.color_shift):
            out.append(Candidate(
                t=sb.start, category="continuity", detector="lighting_jump",
                score=float(np.clip(max(dl / (2 * th.brightness_delta), dc / (2 * th.color_shift)), 0.3, 1.0)),
                hint=f"lighting or colour of the scene jumps between shot {a} and shot {a + 1}",
                shots=[a, a + 1], evidence_frames=frames))
        if same_scene and lay and lay[0] > th.layout_outlier_ratio:
            out.append(Candidate(
                t=sb.start, category="continuity", detector="layout_change",
                score=float(np.clip(lay[0], 0.3, 0.9)),
                hint=f"objects in the scene appear to move or change between shot {a} and shot {a + 1}",
                shots=[a, a + 1], evidence_frames=frames))
    return out


# --------------------------------------------------------------------------- visual defects
def temporal_glitch(ctx: Ctx) -> list[Candidate]:
    th = ctx.th.glitch
    sc = ctx.scan
    out: list[Candidate] = []
    last_t = -1e9
    for idx in find_flashes(sc, ctx.th.shots):
        t = idx / sc.fps
        sh = ctx.shot_at(t)
        out.append(Candidate(
            t=t, category="visual_defect", detector="flash_frame", score=0.8,
            hint="a single frame is corrupted or flashes inside a shot",
            shots=[sh.id] if sh else [], evidence_frames=save_frames(ctx, [idx - 1, idx, idx + 1], f"flash{idx}"),
            severity_hint="critical"))
        last_t = max(last_t, t)
    for sh in ctx.shots:
        s, e = sh.start_frame + 2, sh.end_frame
        if e - s < 8:
            continue
        d = sc.diffs[s:e + 1]
        med = float(np.median(d))
        mad = float(np.median(np.abs(d - med))) * 1.4826 + 1e-4
        lum = sc.gray[s:e + 1].mean(axis=(1, 2)) / 255.0
        for k in np.argsort(-d)[:3]:
            z = (d[k] - med) / mad
            if z > th.diff_z and d[k] > 0.025:
                idx = s + int(k)
                t = idx / sc.fps
                if t - last_t < th.min_gap_s:
                    continue
                last_t = t
                flicker = abs(lum[k] - lum[max(0, k - 1)]) > 0.05
                out.append(Candidate(
                    t=t, category="visual_defect", detector="temporal_glitch",
                    score=float(np.clip(0.4 + z / 60.0, 0.4, 0.95)),
                    hint=("brightness flicker inside a shot" if flicker else "sudden warping or glitch inside a shot"),
                    shots=[sh.id], evidence_frames=save_frames(ctx, [idx - 1, idx, idx + 1], f"glitch{sh.id}")))
    return out


def _seg_ratios(hand) -> list[float]:
    p = np.array([[l.x, l.y, l.z] for l in hand], dtype=np.float32)
    palm = np.linalg.norm(p[5] - p[17]) + 1e-6
    ratios = []
    for chain in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        for u, v in zip(chain, chain[1:]):
            ratios.append(float(np.linalg.norm(p[u] - p[v]) / palm))
    return ratios


def hands(ctx: Ctx) -> list[Candidate]:
    th = ctx.th.hands
    out: list[Candidate] = []
    for sh in ctx.shots:
        for kf in sh.keyframes[:3]:
            img = cv2.imread(kf)
            if img is None:
                continue
            res = mp.detect_hands(img, max_hands=th.max_hands_per_frame)
            if res is None:
                ctx.extras["hands_unavailable"] = True
                return out
            n_faces = max(1, len(ctx.bible.by_shot.get(sh.id, []))) if ctx.bible else 1
            if len(res) > 2 * n_faces:
                out.append(Candidate(t=sh.start + 0.5 * (sh.end - sh.start), category="visual_defect",
                                     detector="extra_hands", score=0.6,
                                     hint=f"more hands than people visible in shot {sh.id}", shots=[sh.id],
                                     evidence_frames=[kf], severity_hint="critical"))
            for h in res:
                r = _seg_ratios(h)
                bad = sum(1 for x in r if x < th.segment_ratio_low or x > th.segment_ratio_high)
                if bad >= 3:
                    out.append(Candidate(t=sh.start + 0.5 * (sh.end - sh.start), category="visual_defect",
                                         detector="hand_geometry", score=float(np.clip(0.4 + 0.1 * bad, 0, 0.9)),
                                         hint=f"a hand in shot {sh.id} has distorted finger proportions",
                                         shots=[sh.id], evidence_frames=[kf], severity_hint="critical"))
                    break
    return out


def face_distortion(ctx: Ctx) -> list[Candidate]:
    th = ctx.th.face_distortion
    out: list[Candidate] = []

    def d(p, q):
        return float(np.hypot(p.x - q.x, p.y - q.y))

    for sh in ctx.shots:
        for kf in sh.keyframes[:3]:
            img = cv2.imread(kf)
            if img is None:
                continue
            res = mp.detect_faces_mesh(img)
            if res is None:
                ctx.extras["face_mesh_unavailable"] = True
                return out
            for lm in res[0]:
                nose, rc, lc = lm[1], lm[234], lm[454]
                yaw = d(nose, rc) / (d(nose, rc) + d(nose, lc) + 1e-6)
                if not 0.38 < yaw < 0.62:               # only judge near-frontal faces
                    continue
                eye_r, eye_l = d(lm[33], lm[133]), d(lm[362], lm[263])
                asym = abs(eye_r - eye_l) / (eye_r + eye_l + 1e-6)
                if asym > th.asymmetry:
                    out.append(Candidate(t=sh.start + 0.5 * (sh.end - sh.start), category="visual_defect",
                                         detector="face_asymmetry", score=float(np.clip(asym * 2, 0.4, 0.9)),
                                         hint=f"a face in shot {sh.id} looks distorted (eyes differ in size)",
                                         shots=[sh.id], evidence_frames=[kf], severity_hint="critical"))
                    break
    return out
