"""In-memory job store. One review runs at a time (memory bound). The API key is never stored on a Job."""
from __future__ import annotations

import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .schemas import ReviewResult

JOB_TTL_S = 3600


@dataclass
class Job:
    id: str
    workdir: Path
    video: Path
    created: float = field(default_factory=time.time)
    status: str = "queued"            # queued | running | done | error
    events: list[dict] = field(default_factory=list)
    result: Optional[ReviewResult] = None
    error: str = ""

    def emit(self, stage: str, pct: float, msg: str) -> None:
        self.events.append({"stage": stage, "pct": round(pct, 3), "message": msg, "t": time.time()})


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.run_lock = threading.Semaphore(1)
        self.sweep(force=True)

    def new(self) -> Job:
        jid = uuid.uuid4().hex[:16]
        wd = self.root / jid
        wd.mkdir(parents=True)
        job = Job(jid, wd, wd / "upload.mp4")
        self.jobs[jid] = job
        return job

    def get(self, jid: str) -> Optional[Job]:
        return self.jobs.get(jid)

    def busy(self) -> bool:
        return any(j.status in ("queued", "running") for j in self.jobs.values())

    def delete(self, jid: str) -> None:
        job = self.jobs.pop(jid, None)
        if job:
            shutil.rmtree(job.workdir, ignore_errors=True)

    def sweep(self, force: bool = False) -> None:
        """Remove expired jobs. With force (startup) also remove leftover directories from a previous run."""
        now = time.time()
        for jid, job in list(self.jobs.items()):
            if job.status in ("done", "error") and now - job.created > JOB_TTL_S:
                self.delete(jid)
        if force:
            for d in self.root.iterdir():
                if d.is_dir() and d.name not in self.jobs:
                    shutil.rmtree(d, ignore_errors=True)
