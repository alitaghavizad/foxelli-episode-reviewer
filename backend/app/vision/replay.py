"""Replays saved strategist replies (EPISODE_DEBUG_DIR dumps) instead of calling a model. Lets post-processing,
ranking and scoring be tuned offline and free. Only `complete` is supported; everything else returns nothing."""
from __future__ import annotations

import re
from pathlib import Path

from ..schemas import Candidate, EpisodeInfo, Shot, Usage, Verdict
from ..strategist.prompts import LENSES
from .base import EvidencePacket


class ReplayClient:
    name = "replay"

    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def check_key(self) -> None:
        return None

    def complete(self, parts, usage: Usage, temperature: float = 0.4, model: str | None = None) -> str:
        text = "\n".join(str(d) for k, d in parts if k == "text")
        for marker, name in (("FRAME REVIEW.", "frames"), ("AUDIO REVIEW.", "audio")):
            if marker in text:
                f = self.dir / f"{name}.txt"
                return f.read_text(encoding="utf-8").split("=== RESPONSE ===")[1] if f.exists() else "[]"
        m = re.search(r"seconds ([0-9.]+) to ([0-9.]+) of a", text)
        lens = next((i for i, (n, _) in enumerate(LENSES) if f"Review lens: {n}." in text), 0)
        t0 = int(float(m.group(1))) if m else 0
        f = self.dir / f"pass{lens}_win{t0}.txt"
        return f.read_text(encoding="utf-8").split("=== RESPONSE ===")[1] if f.exists() else "[]"

    def verify(self, packets: list[EvidencePacket], usage: Usage) -> list[Verdict]:
        return [Verdict(confirmed=p.candidate.score >= 0.5, confidence=p.candidate.score, description=p.candidate.hint,
                        severity=p.candidate.severity_hint) for p in packets]

    def review_video(self, video, info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        return []

    def story(self, transcript_hint: str, shots: list[Shot], info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        return []
