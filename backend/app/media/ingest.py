"""Stage 0: probe the file, extract audio, and scan every frame once for cheap signatures."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..schemas import EpisodeInfo


class IngestError(ValueError):
    pass


@dataclass
class Scan:
    """Per-frame signatures from one sequential pass (small, kept in memory)."""
    fps: float
    gray: np.ndarray          # (N, h, w) uint8 downscaled grayscale
    hist: np.ndarray          # (N, bins) float32 normalised HSV histograms
    mean_rgb: np.ndarray      # (N, 3) float32 in 0..1
    diffs: np.ndarray = field(default_factory=lambda: np.zeros(0))  # mean abs frame diff, 0..1

    @property
    def n(self) -> int:
        return len(self.gray)


def probe(path: Path) -> dict:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        raise IngestError(f"could not read video: {e}") from e
    return json.loads(out)


def episode_info(meta: dict, shots: int = 0) -> EpisodeInfo:
    v = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise IngestError("no video stream")
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    dur = float(meta.get("format", {}).get("duration") or v.get("duration") or 0)
    frames = int(v.get("nb_frames") or round(dur * fps))
    has_audio = any(s.get("codec_type") == "audio" for s in meta.get("streams", []))
    return EpisodeInfo(duration=dur, fps=fps or 24.0, width=int(v["width"]), height=int(v["height"]),
                       frames=frames, shots=shots, has_audio=has_audio)


def validate(info: EpisodeInfo, max_duration_s: float) -> None:
    if info.duration <= 0:
        raise IngestError("video has no duration")
    if info.duration > max_duration_s:
        raise IngestError(f"video is {info.duration:.0f}s, the limit is {max_duration_s:.0f}s")


def extract_audio(path: Path, out_wav: Path) -> bool:
    r = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)],
        capture_output=True, timeout=300,
    )
    return r.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000


def scan_frames(path: Path, width: int = 160) -> Scan:
    """One sequential pass. ffmpeg decodes and downsizes (much faster and lighter than decoding full-size frames
    in OpenCV: a 155 s 1440x2560 episode took 84 s and 3 GB that way)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IngestError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if vw <= 0 or vh <= 0:
        raise IngestError("cannot read video size")
    h = max(8, int(round(width * vh / vw / 2)) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", f"scale={width}:{h}:flags=area",
           "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=width * h * 3 * 8)
    size = width * h * 3
    grays, hists, rgbs, diffs_l = [], [], [], []
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            small = np.frombuffer(buf, np.uint8).reshape(h, width, 3)
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            # frame difference per frame in uint8: whole-array float copies cost gigabytes on long episodes
            diffs_l.append(float(cv2.absdiff(g, grays[-1]).mean()) / 255.0 if grays else 0.0)
            grays.append(g)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
            hists.append(hist / max(hist.sum(), 1))
            rgbs.append(small[:, :, ::-1].reshape(-1, 3).mean(axis=0) / 255.0)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if not grays:
        raise IngestError("no frames decoded")
    gray = np.stack(grays)
    diffs = np.asarray(diffs_l, dtype=np.float32)
    return Scan(fps=fps, gray=gray, hist=np.stack(hists).astype(np.float32),
                mean_rgb=np.stack(rgbs).astype(np.float32), diffs=diffs)


def grab_frames(path: Path, indices: list[int], outdir: Path, prefix: str, max_width: int = 768) -> dict[int, str]:
    """Extract specific frames as JPEGs in ONE decoding pass (select filter). Returns {frame_index: file path}."""
    outdir.mkdir(parents=True, exist_ok=True)
    idx = sorted({max(0, int(i)) for i in indices})
    if not idx:
        return {}
    result: dict[int, str] = {}
    for start in range(0, len(idx), 60):                      # keep the filter expression a reasonable length
        chunk = idx[start:start + 60]
        expr = "+".join(f"eq(n,{i})" for i in chunk)
        pattern = outdir / f"{prefix}_tmp_%04d.jpg"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-an",
                        "-vf", f"select='{expr}',scale='min({max_width},iw)':-2", "-fps_mode", "passthrough", "-frames:v", str(len(chunk)),
                        "-q:v", "3", str(pattern)],
                       capture_output=True, timeout=600)
        for k, i in enumerate(chunk, 1):
            tmp = outdir / f"{prefix}_tmp_{k:04d}.jpg"
            if tmp.exists():
                final = outdir / f"{prefix}_{i}.jpg"
                tmp.replace(final)
                result[i] = str(final)
    return result


def grab_frame_at(path: Path, t: float, out: Path, max_width: int = 768) -> str | None:
    """One frame at a timestamp using a fast seek (does not decode the whole file)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-an", "-frames:v", "1",
                    "-vf", f"scale='min({max_width},iw)':-2", "-q:v", "3", str(out)], capture_output=True, timeout=120)
    return str(out) if out.exists() and out.stat().st_size > 0 else None
