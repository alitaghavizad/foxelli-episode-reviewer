"""MediaPipe Tasks wrappers (hand and face landmarkers). Lazily created; absent model files disable the detector."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..config import MODELS_DIR

HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"
_cache: dict = {}


def _image(bgr: np.ndarray):
    import mediapipe as mp
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def hand_landmarker(models_dir: Path = MODELS_DIR, max_hands: int = 4):
    key = ("hand", str(models_dir), max_hands)
    if key not in _cache:
        path = models_dir / HAND_MODEL
        if not path.exists():
            _cache[key] = None
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(path)), num_hands=max_hands,
                min_hand_detection_confidence=0.5)
            _cache[key] = vision.HandLandmarker.create_from_options(opts)
    return _cache[key]


def face_landmarker(models_dir: Path = MODELS_DIR, max_faces: int = 2):
    key = ("face", str(models_dir), max_faces)
    if key not in _cache:
        path = models_dir / FACE_MODEL
        if not path.exists():
            _cache[key] = None
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(path)), num_faces=max_faces,
                output_face_blendshapes=True, min_face_detection_confidence=0.5)
            _cache[key] = vision.FaceLandmarker.create_from_options(opts)
    return _cache[key]


def detect_hands(bgr: np.ndarray, models_dir: Path = MODELS_DIR, max_hands: int = 4) -> Optional[list]:
    lm = hand_landmarker(models_dir, max_hands)
    if lm is None:
        return None
    return lm.detect(_image(bgr)).hand_landmarks


def detect_faces_mesh(bgr: np.ndarray, models_dir: Path = MODELS_DIR):
    """Returns (landmarks list, blendshape dict list) or None when the model is unavailable."""
    lm = face_landmarker(models_dir)
    if lm is None:
        return None
    res = lm.detect(_image(bgr))
    shapes = [{b.category_name: b.score for b in bs} for bs in (res.face_blendshapes or [])]
    return res.face_landmarks, shapes


def close_all() -> None:
    for v in _cache.values():
        if v is not None:
            try:
                v.close()
            except Exception:
                pass
    _cache.clear()
