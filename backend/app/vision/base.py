"""VisionClient interface. The pipeline only talks to this, so the provider can be swapped by config."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..config import load_models_cfg
from ..schemas import Candidate, EpisodeInfo, Shot, Usage, Verdict


# A multimodal prompt is a list of (kind, data): ("text", str), ("image", jpeg bytes), ("video", mp4 bytes).
Part = tuple[str, "str | bytes"]


@dataclass
class EvidencePacket:
    candidate: Candidate
    images: list[bytes] = field(default_factory=list)   # JPEG bytes
    context: str = ""                                    # bible excerpt, shot facts


class VisionClient(Protocol):
    name: str

    def verify(self, packets: list[EvidencePacket], usage: Usage) -> list[Verdict]: ...

    def review_video(self, video: Path, info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        """Whole-episode pass (video plus audio). Returns extra candidates for verification."""

    def story(self, transcript_hint: str, shots: list[Shot], info: EpisodeInfo, usage: Usage) -> list[Candidate]: ...

    def check_key(self) -> None: ...

    def complete(self, parts: list[Part], usage: Usage, temperature: float = 0.4, model: str | None = None) -> str:
        """Send a multimodal prompt, return the model's JSON text. Used by the strategist pass."""


def active_model() -> str:
    """The reviewer model: EPISODE_MODEL (experiments) or config/models.yaml."""
    import os
    return os.environ.get("EPISODE_MODEL") or load_models_cfg()["models"]["bulk"]


def price_for(model: str) -> tuple[float, float]:
    p = load_models_cfg()["prices_usd_per_million_tokens"].get(model) or {"input": 0.0, "output": 0.0}
    return float(p["input"]), float(p["output"])


def add_usage(usage: Usage, model: str, tokens_in: int, tokens_out: int) -> None:
    pin, pout = price_for(model)
    usage.tokens_in += tokens_in
    usage.tokens_out += tokens_out
    usage.calls += 1
    usage.cost_usd += (tokens_in * pin + tokens_out * pout) / 1e6


def estimate_cost(duration_s: float, n_shots_guess: int | None = None, n_cast: int = 0) -> dict:
    """Pre-run estimate from the token assumptions in models.yaml. Shown to the user before the run.
    Dominated by the strategist pass: video tokens for every window, repeated for every pass."""
    from ..strategist.windows import plan_windows
    cfg = load_models_cfg()
    t, st, lim = cfg["tokens"], cfg["strategist"], cfg["limits"]
    model = active_model()
    pin, pout = price_for(model)
    wins = plan_windows(duration_s, st["window_s"], st["overlap_s"])
    video_s = sum(b - a for a, b in wins)
    passes = int(st["passes"])
    per_pass_in = video_s * t["video_per_second"] + len(wins) * (2500 + n_cast * t["image"])
    per_pass_out = len(wins) * 700
    shots = n_shots_guess or max(3, int(duration_s / 3))
    cands = min(lim["max_candidates_verified"], max(6, shots // 3))
    verify_in = cands * (2 * t["image"] + t["prompt_overhead"] // 4) + t["prompt_overhead"] * 3
    tin = int(passes * per_pass_in + verify_in)
    tout = int(passes * per_pass_out + cands * t["output_per_verdict"])
    cost = (tin * pin + tout * pout) / 1e6
    calls = passes * len(wins) + max(1, cands // 8)
    return {
        "model": model, "tokens_in": tin, "tokens_out": tout, "cost_usd": round(cost, 4),
        "cost_cap_usd": lim["cost_cap_usd"], "calls_estimate": calls, "passes": passes, "windows": len(wins),
        "seconds_estimate": round(20 + (passes * len(wins) / 4.0) * 22 + duration_s * 0.12, 0),
        "note": "Estimate from configured token assumptions; actual usage is shown after the run.",
    }
