"""Synthetic test episodes with known defects. Used by tests and the evaluation harness before real data exists.
Faces are not synthesised; face detectors are covered by unit tests on embeddings instead."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

W, H, FPS, SR = 360, 640, 24, 16000


@dataclass
class ShotSpec:
    dur: float
    scene: int = 0                 # same scene id => same textured background
    brightness: float = 1.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    obj_x: float = 0.3             # position of a coloured block (the "prop")
    amp: float = 0.2               # audio amplitude (0 => silent)
    freq: float = 220.0
    glitch_at: float | None = None # seconds into the shot where one frame is corrupted
    drop_audio_at: float | None = None
    moving: bool = True


@dataclass
class Episode:
    shots: list[ShotSpec]
    notes: list[dict] = field(default_factory=list)   # ground truth: {timecode, category, severity}


def _scene_bg(scene: int) -> np.ndarray:
    rng = np.random.default_rng(100 + scene)
    base = rng.integers(40, 200, size=3)
    bg = np.full((H, W, 3), base, np.uint8)
    for _ in range(80):                                 # texture so feature matching works
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        c = tuple(int(v) for v in rng.integers(20, 235, size=3))
        cv2.circle(bg, (x, y), int(rng.integers(6, 30)), c, -1)
    return bg


def render(ep: Episode, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    silent = out.with_suffix(".silent.mp4")
    vw = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    audio_parts = []
    rng = np.random.default_rng(1)
    for sp in ep.shots:
        bg = _scene_bg(sp.scene).astype(np.float32)
        n = int(sp.dur * FPS)
        for i in range(n):
            fr = bg.copy()
            x = int((sp.obj_x + (0.1 * np.sin(i / 10.0) if sp.moving else 0.0)) * W)
            cv2.rectangle(fr, (x, 300), (x + 60, 420), (30, 60, 220), -1)
            fr = np.clip(fr * sp.brightness * np.array(sp.tint, np.float32), 0, 255).astype(np.uint8)
            if sp.glitch_at is not None and i == int(sp.glitch_at * FPS):
                fr = rng.integers(0, 255, size=fr.shape, dtype=np.uint8)
            vw.write(fr)
        t = np.arange(int(sp.dur * SR)) / SR
        a = sp.amp * np.sin(2 * np.pi * sp.freq * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
        if sp.drop_audio_at is not None:
            a[int(sp.drop_audio_at * SR):] = 0.0
        audio_parts.append(a.astype(np.float32))
    vw.release()
    wav = out.with_suffix(".wav")
    wavfile.write(str(wav), SR, (np.concatenate(audio_parts) * 32767).astype(np.int16))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(wav), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], check=True, timeout=300)
    silent.unlink(missing_ok=True)
    wav.unlink(missing_ok=True)
    out.with_suffix(".notes.json").write_text(json.dumps(ep.notes, indent=2), encoding="utf-8")
    return out


def episode_with_defects() -> Episode:
    """22 s, 5 shots. Defects: lighting jump at 6.0, quiet shot at 12.0, loud shot at 16.0, glitch frame at 17.5,
    audio dies at 20.0."""
    shots = [
        ShotSpec(6.0, scene=0, amp=0.15),
        ShotSpec(6.0, scene=0, brightness=1.55, amp=0.15),                  # lighting jump at 6.0
        ShotSpec(4.0, scene=1, amp=0.02, freq=330),                         # much quieter from 12.0
        ShotSpec(3.0, scene=3, amp=0.4, freq=330, glitch_at=1.5),           # louder at 16.0 + glitch at 17.5
        ShotSpec(3.0, scene=2, amp=0.4, freq=180, drop_audio_at=1.0),       # audio dies at 19.0
    ]
    notes = [
        {"timecode": 6.0, "category": "continuity", "severity": "minor"},
        {"timecode": 12.0, "category": "audio", "severity": "minor"},
        {"timecode": 16.0, "category": "audio", "severity": "minor"},
        {"timecode": 17.5, "category": "visual_defect", "severity": "critical"},
        {"timecode": 20.0, "category": "audio", "severity": "critical"},
    ]
    return Episode(shots, notes)


def make_default(outdir: Path) -> Path:
    return render(episode_with_defects(), outdir / "synthetic_defects.mp4")


if __name__ == "__main__":
    import sys
    print(make_default(Path(sys.argv[1] if len(sys.argv) > 1 else "eval/data/synthetic")))
