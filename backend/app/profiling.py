"""Per-stage wall time and peak resident memory (section 17 of the spec)."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

import psutil

from .schemas import StageUsage, Usage


class _Sampler(threading.Thread):
    def __init__(self, interval: float = 0.05):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.interval = interval
        self.peak = self._rss()
        self._stop = threading.Event()

    def _rss(self) -> float:
        total = self.proc.memory_info().rss
        for c in self.proc.children(recursive=True):
            try:
                total += c.memory_info().rss
            except psutil.Error:
                pass
        return total / 1e6

    def run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss())
            time.sleep(self.interval)

    def finish(self) -> float:
        self._stop.set()
        self.peak = max(self.peak, self._rss())
        return self.peak


@contextmanager
def stage(usage: Usage, name: str, note: str = ""):
    s = _Sampler()
    s.start()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        peak = s.finish()
        prev = usage.per_stage.get(name)
        usage.per_stage[name] = StageUsage(
            seconds=round((prev.seconds if prev else 0.0) + dt, 3),
            peak_rss_mb=round(max(peak, prev.peak_rss_mb if prev else 0.0), 1),
            note=note,
        )
        usage.peak_rss_mb = max(usage.peak_rss_mb, peak)
