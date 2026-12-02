"""Stage 3 (audio): loudness jumps, abrupt cuts, missing audio, voice changes, lip-sync, talking-without-voice.
Pure numpy/scipy so it runs on a small CPU instance."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

from ..media import mp
from ..pipeline.context import Ctx
from ..schemas import Candidate

HOP = 320   # 20 ms at 16 kHz
WIN = 640


@dataclass
class AudioData:
    sr: int
    x: np.ndarray        # float32 mono in -1..1
    db: np.ndarray       # frame level in dBFS, one value per HOP
    duration: float

    def level(self, t0: float, t1: float, pct: float = 90) -> float:
        a, b = int(t0 * 1000 / 20), max(int(t1 * 1000 / 20), int(t0 * 1000 / 20) + 1)
        seg = self.db[a:b]
        return float(np.percentile(seg, pct)) if seg.size else -120.0


def load_audio(path: Path | None) -> AudioData | None:
    if path is None or not Path(path).exists():
        return None
    sr, x = wavfile.read(str(path))
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype != np.float32 or np.abs(x).max() > 1.5:
        x = x / 32768.0
    n = (len(x) - WIN) // HOP + 1
    if n <= 0:
        return None
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-12)
    return AudioData(sr, x, 20 * np.log10(rms + 1e-9), len(x) / sr)


def _segments(db: np.ndarray, thr: float, min_len: float = 0.4, gap: float = 0.3) -> list[tuple[float, float]]:
    on = db > thr
    segs, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if not v and start is not None:
            segs.append([start * 0.02, i * 0.02])
            start = None
    if start is not None:
        segs.append([start * 0.02, len(on) * 0.02])
    merged: list[list[float]] = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a >= min_len]


def speech_segments(audio: AudioData, th) -> list[tuple[float, float]]:
    return _segments(audio.db, th.audio.speech_db)


def loudness_and_cuts(ctx: Ctx, audio: AudioData | None) -> list[Candidate]:
    th = ctx.th.audio
    out: list[Candidate] = []
    if audio is None:
        if ctx.info.has_audio is False:
            out.append(Candidate(t=0.0, category="audio", detector="no_audio", score=0.7,
                                 hint="the episode has no audio track", severity_hint="critical"))
        return out
    if float(np.percentile(audio.db, 95)) < th.silence_db:
        out.append(Candidate(t=0.0, category="audio", detector="silent_track", score=0.8,
                             hint="the audio track is silent", severity_hint="critical"))
        return out
    # loudness jump between adjacent shots
    for a in range(len(ctx.shots) - 1):
        sa, sb = ctx.shots[a], ctx.shots[a + 1]
        la, lb = audio.level(sa.start, sa.end), audio.level(sb.start, sb.end)
        if min(la, lb) > th.silence_db and abs(la - lb) > th.loudness_jump_db:
            out.append(Candidate(t=sb.start, category="audio", detector="loudness_jump",
                                 score=float(np.clip(abs(la - lb) / (2 * th.loudness_jump_db), 0.4, 1.0)),
                                 hint=f"volume jumps by {abs(la - lb):.0f} dB between shot {a} and shot {a + 1}",
                                 shots=[a, a + 1]))
    # abrupt cuts: a large drop (or rise) within ~60 ms, away from silence
    db = audio.db
    k = 3
    for i in range(k, len(db) - k):
        before, after = db[i - k:i].mean(), db[i:i + k].mean()
        if before > th.speech_db and before - after > th.cut_discontinuity_db * 1.6:
            t = i * 0.02
            sh = ctx.shot_at(t)
            at_cut = sh is not None and abs(t - sh.start) < 0.15
            out.append(Candidate(t=t, category="audio", detector="abrupt_cut",
                                 score=0.55 if at_cut else 0.7,
                                 hint="the sound is cut off abruptly" + (" at a shot change" if at_cut else ""),
                                 shots=[sh.id] if sh else []))
    return _dedupe(out, 0.4)


def _dedupe(cands: list[Candidate], window: float) -> list[Candidate]:
    cands.sort(key=lambda c: c.t)
    kept: list[Candidate] = []
    for c in cands:
        if kept and kept[-1].detector == c.detector and c.t - kept[-1].t < window:
            if c.score > kept[-1].score:
                kept[-1] = c
            continue
        kept.append(c)
    return kept


def _mel_fb(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    def hz2mel(h):
        return 2595 * np.log10(1 + h / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    pts = mel2hz(np.linspace(hz2mel(80), hz2mel(sr / 2 - 200), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


def _f0(x: np.ndarray, sr: int) -> float:
    """Median pitch by autocorrelation over 40 ms frames; 0 when unvoiced."""
    vals = []
    n = int(0.04 * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    for s in range(0, max(len(x) - n, 1), n):
        f = x[s:s + n]
        if len(f) < n or np.abs(f).max() < 0.01:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        if seg.size and seg.max() > 0.3 * ac[0]:
            vals.append(sr / (lo + int(np.argmax(seg))))
    return float(np.median(vals)) if vals else 0.0


def voice_embedding(x: np.ndarray, sr: int) -> np.ndarray:
    _, _, Z = stft(x, sr, nperseg=512, noverlap=256)
    mel = np.log(_mel_fb(sr, 512) @ (np.abs(Z) ** 2) + 1e-9)
    mel = mel - mel.mean(axis=0, keepdims=True)     # remove loudness
    f0 = _f0(x, sr)
    return np.concatenate([mel.mean(axis=1), mel.std(axis=1), [np.log(f0 + 1) if f0 else 0.0]]).astype(np.float32)


def voice_change(ctx: Ctx, audio: AudioData | None) -> list[Candidate]:
    th = ctx.th.audio
    if audio is None:
        return []
    segs = [s for s in speech_segments(audio, ctx.th) if s[1] - s[0] >= 0.6]
    if len(segs) < 2:
        return []
    embs = np.stack([voice_embedding(audio.x[int(a * audio.sr):int(b * audio.sr)], audio.sr) for a, b in segs])
    std = embs.std(axis=0) + 1e-3
    z = (embs - embs.mean(axis=0)) / std
    out: list[Candidate] = []
    chars = ctx.bible.characters if ctx.bible else []

    def chars_at(t: float) -> set[int]:
        sh = ctx.shot_at(t)
        return {o.character for o in (ctx.bible.by_shot.get(sh.id, []) if ctx.bible and sh else [])}

    for i in range(len(segs) - 1):
        dist = float(np.linalg.norm(z[i] - z[i + 1]) / np.sqrt(z.shape[1]))
        shared = chars_at(segs[i][0]) & chars_at(segs[i + 1][0])
        if dist > th.voice_distance and (shared or not chars):
            out.append(Candidate(
                t=segs[i + 1][0], category="audio", detector="voice_change",
                score=float(np.clip(0.4 + 0.2 * (dist - th.voice_distance), 0.4, 0.9)),
                hint="the voice of the speaker changes between consecutive lines", severity_hint="critical"))
    return out


def lipsync(ctx: Ctx, audio: AudioData | None, fps_sample: float = 8.0, max_frames: int = 240) -> list[Candidate]:
    """Correlate mouth opening (face-mesh jawOpen) with the audio envelope in shots that show a face."""
    th = ctx.th.audio
    if audio is None or ctx.bible is None:
        return []
    out: list[Candidate] = []
    cap = cv2.VideoCapture(str(ctx.video))
    used = 0
    for sh in ctx.shots:
        if not ctx.bible.by_shot.get(sh.id) or sh.end - sh.start < 1.0:
            continue
        t0, t1 = sh.start, min(sh.end, sh.start + 6.0)
        times = np.arange(t0, t1, 1.0 / fps_sample)
        if used + len(times) > max_frames:
            break
        jaw, env = [], []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * ctx.scan.fps))
            ok, fr = cap.read()
            if not ok:
                continue
            res = mp.detect_faces_mesh(fr)
            if res is None:
                ctx.extras["face_mesh_unavailable"] = True
                cap.release()
                return out
            if not res[1]:
                continue
            jaw.append(res[1][0].get("jawOpen", 0.0))
            env.append(audio.level(t, t + 0.12, 80))
            used += 1
        if len(jaw) < 8:
            continue
        jaw, env = np.array(jaw), np.array(env)
        speech = (env > th.speech_db).mean()
        mouth_moves = jaw.std() > 0.06
        if mouth_moves and speech < 0.1:
            out.append(Candidate(t=t0, category="audio", detector="missing_voice", score=0.65,
                                 hint=f"a character speaks on screen in shot {sh.id} but there is no voice",
                                 shots=[sh.id], severity_hint="critical"))
        elif mouth_moves and speech > 0.3 and jaw.std() > 1e-6 and env.std() > 1e-6:
            r = float(np.corrcoef(jaw, env)[0, 1])
            if r < th.lipsync_min_corr:
                out.append(Candidate(t=t0, category="visual_defect", detector="lipsync",
                                     score=float(np.clip(0.5 - r, 0.4, 0.85)),
                                     hint=f"lip movement does not match the speech in shot {sh.id}",
                                     shots=[sh.id]))
    cap.release()
    return out
