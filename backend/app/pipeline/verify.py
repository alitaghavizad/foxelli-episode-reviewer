"""Stage 4: verification. A vision model judges small, high-resolution evidence packets for each candidate.
Cost is capped: when the cap is reached the remaining candidates are dropped and the result is marked degraded."""
from __future__ import annotations

import os

import cv2

from ..config import load_models_cfg
from ..schemas import Candidate, Usage, Verdict
from ..vision.base import EvidencePacket, VisionClient, price_for

VISUAL = ("character_consistency", "continuity", "visual_defect")


def needs_visual_verify(c: Candidate) -> bool:
    return c.category in VISUAL and bool(c.evidence_frames)


def _jpeg(path: str, max_w: int = 640) -> bytes | None:
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def packet_for(c: Candidate, context: str) -> EvidencePacket:
    imgs = [b for b in (_jpeg(p) for p in c.evidence_frames[:3]) if b]
    return EvidencePacket(candidate=c, images=imgs, context=context)


def verify_candidates(cands: list[Candidate], client: VisionClient, usage: Usage, th, context: str,
                      progress=None) -> tuple[list[tuple[Candidate, Verdict]], int]:
    """Returns (accepted pairs, number dropped)."""
    cfg = load_models_cfg()
    cap = float(os.environ.get("EPISODE_COST_CAP", cfg["limits"]["cost_cap_usd"]))
    max_n = int(cfg["limits"]["max_candidates_verified"])
    min_conf = th.verify.min_confidence

    accepted: list[tuple[Candidate, Verdict]] = []
    dropped = 0
    visual = sorted([c for c in cands if needs_visual_verify(c)], key=lambda c: -c.score)
    other = [c for c in cands if not needs_visual_verify(c)]

    # Non-visual candidates (audio, story, whole-video findings) are measured or already model-judged.
    for c in other:
        # Strategist notes are already ranked and density-limited; their score is a problem level, not a probability.
        if c.detector == "strategist" or c.score >= min_conf:
            accepted.append((c, Verdict(confirmed=True, confidence=c.score, description=c.hint,
                                        severity=c.severity_hint)))
        else:
            dropped += 1

    if len(visual) > max_n:
        dropped += len(visual) - max_n
        visual = visual[:max_n]
        usage.degraded, usage.degraded_reason = True, f"only the {max_n} strongest visual candidates were verified"

    pin, _ = price_for(cfg["models"]["verify"])
    per_item = (cfg["tokens"]["image"] * 3 + cfg["tokens"]["prompt_overhead"]) * pin / 1e6
    batch = 8
    for i in range(0, len(visual), batch):
        part = visual[i:i + batch]
        if usage.cost_usd + per_item * len(part) > cap:
            dropped += len(visual) - i
            usage.degraded = True
            usage.degraded_reason = "cost cap reached; remaining candidates were not verified"
            break
        verdicts = client.verify([packet_for(c, context) for c in part], usage)
        for c, v in zip(part, verdicts):
            if v.confirmed and v.confidence >= min_conf:
                accepted.append((c, v))
            else:
                dropped += 1
        if progress:
            progress(min(1.0, (i + len(part)) / max(1, len(visual))))
    return accepted, dropped
