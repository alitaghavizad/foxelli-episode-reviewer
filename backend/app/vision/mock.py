"""Deterministic offline client. No network. Used for development, tests and the evaluation harness."""
from __future__ import annotations

from pathlib import Path

from ..schemas import Candidate, EpisodeInfo, Shot, Usage, Verdict
from .base import EvidencePacket, add_usage


class MockVisionClient:
    name = "mock"

    def __init__(self, min_score: float = 0.5, model: str = "gemini-3.8-flash", responder=None):
        self.min_score = min_score
        self.model = model
        self.responder = responder          # optional callable(parts, call_index) -> JSON text, for tests
        self.calls: list[list] = []

    def complete(self, parts, usage: Usage, temperature: float = 0.4, model: str | None = None) -> str:
        self.calls.append(parts)
        n_img = sum(1 for k, _ in parts if k == "image")
        n_vid = sum(len(d) for k, d in parts if k in ("video", "audio"))
        add_usage(usage, self.model, 600 + 560 * n_img + n_vid // 1000, 150)
        return self.responder(parts, len(self.calls) - 1) if self.responder else "[]"

    def check_key(self) -> None:
        return None

    def verify(self, packets: list[EvidencePacket], usage: Usage) -> list[Verdict]:
        out = []
        for p in packets:
            c = p.candidate
            ok = c.score >= self.min_score
            out.append(Verdict(confirmed=ok, confidence=c.score, description=c.hint or f"{c.category} issue",
                               severity=c.severity_hint))
        add_usage(usage, self.model, 400 * len(packets) + 560 * sum(len(p.images) for p in packets), 60 * len(packets))
        return out

    def review_video(self, video: Path, info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        return []

    def story(self, transcript_hint: str, shots: list[Shot], info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        return []
