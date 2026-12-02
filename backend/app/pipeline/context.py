from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..schemas import EpisodeInfo, Shot, Usage
from ..media.ingest import Scan


@dataclass
class Ctx:
    video: Path
    workdir: Path
    info: EpisodeInfo
    scan: Scan
    shots: list[Shot]
    th: Any                           # thresholds namespace
    usage: Usage
    audio_path: Optional[Path] = None
    bible: Any = None                 # pipeline.bible.Bible
    face_backend: Any = None
    extras: dict = field(default_factory=dict)

    def shot_at(self, t: float) -> Optional[Shot]:
        for s in self.shots:
            if s.start <= t < s.end:
                return s
        return self.shots[-1] if self.shots else None
