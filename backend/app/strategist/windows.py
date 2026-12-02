"""Split an episode into overlapping windows and cut a small clip for each."""
from __future__ import annotations

import subprocess
from pathlib import Path


def plan_windows(duration: float, window_s: float, overlap_s: float, min_tail_s: float = 12.0) -> list[tuple[float, float]]:
    """Overlapping windows covering [0, duration]. A tail shorter than min_tail_s is folded into the last window."""
    if duration <= window_s * 1.25:
        return [(0.0, float(duration))]
    stride = window_s - overlap_s
    wins: list[tuple[float, float]] = []
    t = 0.0
    while t < duration:
        end = min(duration, t + window_s)
        wins.append((round(t, 2), round(end, 2)))
        if end >= duration:
            break
        t += stride
    if len(wins) >= 2 and wins[-1][1] - wins[-1][0] < min_tail_s:
        wins[-2] = (wins[-2][0], wins[-1][1])
        wins.pop()
    return wins


def make_clip(video: Path, t0: float, t1: float, out: Path, width: int = 360, fps: int = 12) -> bytes:
    """Re-encode one window as a small mp4 (video plus mono audio). The model samples frames itself, so a low
    resolution keeps upload size and latency down without changing what it can judge about framing and pacing."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(video),
           "-vf", f"scale={width}:-2,fps={fps}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError("could not cut a clip for the review window")
    data = out.read_bytes()
    out.unlink(missing_ok=True)
    return data


def make_audio(video: Path, out: Path, kbps: int = 48) -> bytes:
    """The whole soundtrack as a small mono mp3, for the audio-only pass (about 32 tokens per second)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "22050",
                        "-c:a", "libmp3lame", "-b:a", f"{kbps}k", str(out)], capture_output=True, timeout=300)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError("could not extract the soundtrack")
    data = out.read_bytes()
    out.unlink(missing_ok=True)
    return data
