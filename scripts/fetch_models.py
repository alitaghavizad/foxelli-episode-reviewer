"""Download the detector model files into backend/models. Run once (the Dockerfile runs it at build time).
Sources are the upstream projects' official release locations. Licences: YuNet (MIT), SFace (Apache-2.0),
MediaPipe hand and face landmarkers (Apache-2.0). Re-check before changing any model."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "backend" / "models"
FILES = {
    "face_detection_yunet_2023mar.onnx":
        ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", 100_000),
    "face_recognition_sface_2021dec.onnx":
        ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx", 30_000_000),
    "hand_landmarker.task":
        ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", 5_000_000),
    "face_landmarker.task":
        ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", 2_000_000),
}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, (url, min_size) in FILES.items():
        out = DEST / name
        if out.exists() and out.stat().st_size >= min_size:
            print(f"ok      {name}")
            continue
        print(f"fetch   {name}")
        urllib.request.urlretrieve(url, out)
        if out.stat().st_size < min_size:
            print(f"FAILED  {name}: file is too small, the download is probably an error page", file=sys.stderr)
            out.unlink(missing_ok=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
