from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Category = Literal[
    "character_consistency", "continuity", "visual_defect", "audio", "story",
    # Added after reading Foxelli's real notes: most of them are editorial, not defects.
    "clarity", "pacing", "shot_choice", "performance", "edit_suggestion",
]
Severity = Literal["critical", "minor"]


class Shot(BaseModel):
    id: int
    start: float
    end: float
    start_frame: int
    end_frame: int
    keyframes: list[str] = Field(default_factory=list)  # image paths


class Candidate(BaseModel):
    t: float
    end: Optional[float] = None
    category: Category
    detector: str
    score: float = 0.5               # 0..1, detector confidence
    hint: str = ""                    # what the detector saw, used as fallback description
    shots: list[int] = Field(default_factory=list)
    evidence_frames: list[str] = Field(default_factory=list)  # image paths
    severity_hint: Severity = "minor"


class Verdict(BaseModel):
    confirmed: bool
    confidence: float = 0.5
    description: str = ""
    severity: Severity = "minor"


class Issue(BaseModel):
    id: str
    timecode: float
    end: Optional[float] = None
    category: Category
    description: str
    severity: Severity
    evidence: dict = Field(default_factory=dict)


class StageUsage(BaseModel):
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    note: str = ""


class Usage(BaseModel):
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    per_stage: dict[str, StageUsage] = Field(default_factory=dict)
    degraded: bool = False
    degraded_reason: str = ""


class EpisodeInfo(BaseModel):
    duration: float
    fps: float
    width: int
    height: int
    frames: int
    shots: int
    has_audio: bool


class ReviewResult(BaseModel):
    episode: EpisodeInfo
    issues: list[Issue]
    usage: Usage
    candidates_found: int = 0
    candidates_verified: int = 0
    candidates_dropped: int = 0
