"""Face detection and embedding. Primary: OpenCV YuNet + SFace (permissive licences, CPU, small).
Fallback when the model files are missing: Haar cascade + a colour/texture descriptor (weak, flagged in logs)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import MODELS_DIR

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"


@dataclass
class Face:
    x: int
    y: int
    w: int
    h: int
    score: float
    emb: Optional[np.ndarray] = None
    landmarks: Optional[np.ndarray] = None   # 5 points: eyes, nose, mouth corners

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceBackend:
    name = "base"
    strong = False

    def detect(self, img: np.ndarray, min_conf: float = 0.8) -> list[Face]:
        raise NotImplementedError


class YuNetSFace(FaceBackend):
    name = "yunet+sface"
    strong = True

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.det = cv2.FaceDetectorYN.create(str(models_dir / YUNET), "", (320, 320), 0.7, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(models_dir / SFACE), "")

    def detect(self, img: np.ndarray, min_conf: float = 0.8) -> list[Face]:
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, rows = self.det.detect(img)
        faces: list[Face] = []
        for r in (rows if rows is not None else []):
            if float(r[-1]) < min_conf:
                continue
            x, y, fw, fh = [int(round(float(v))) for v in r[:4]]
            if fw < 24 or fh < 24:
                continue
            try:
                emb = _unit(self.rec.feature(self.rec.alignCrop(img, r)))
            except cv2.error:
                emb = None
            faces.append(Face(x, y, fw, fh, float(r[-1]), emb, r[4:14].reshape(5, 2).astype(np.float32)))
        return faces


class HaarFallback(FaceBackend):
    name = "haar-fallback"
    strong = False

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(self, img: np.ndarray, min_conf: float = 0.8) -> list[Face]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(32, 32))
        faces = []
        for (x, y, w, h) in found:
            crop = cv2.resize(gray[y:y + h, x:x + w], (24, 24)).astype(np.float32)
            crop = crop - crop.mean()
            faces.append(Face(int(x), int(y), int(w), int(h), 0.9, _unit(crop.ravel())))
        return faces


def load_backend(models_dir: Path = MODELS_DIR) -> FaceBackend:
    if (models_dir / YUNET).exists() and (models_dir / SFACE).exists():
        return YuNetSFace(models_dir)
    return HaarFallback()


def region_hist(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Optional[np.ndarray]:
    """Normalised HSV histogram of a region, or None when the region is too small or outside the frame."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return (hist / max(hist.sum(), 1)).astype(np.float32)
