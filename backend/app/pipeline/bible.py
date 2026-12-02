"""Stage 2: the episode bible. Faces are clustered across ALL shots into characters, with outfit and hair
descriptors per shot, so any shot can be compared with any other shot (not only its neighbour)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..media.faces import FaceBackend, region_hist
from ..schemas import Shot


@dataclass
class FaceObs:
    shot_id: int
    frame: str
    t: float
    bbox: tuple[int, int, int, int]
    emb: Optional[np.ndarray]
    outfit: Optional[np.ndarray]
    hair: Optional[np.ndarray]
    area_ratio: float
    character: int = -1


@dataclass
class Character:
    id: int
    obs: list[FaceObs] = field(default_factory=list)

    def shots(self) -> list[int]:
        return sorted({o.shot_id for o in self.obs})

    def centroid(self) -> Optional[np.ndarray]:
        embs = [o.emb for o in self.obs if o.emb is not None]
        if not embs:
            return None
        c = np.mean(embs, axis=0)
        n = np.linalg.norm(c)
        return c / n if n else c


@dataclass
class Bible:
    characters: list[Character] = field(default_factory=list)
    by_shot: dict[int, list[FaceObs]] = field(default_factory=dict)

    def summary(self) -> str:
        return "; ".join(f"character {c.id} appears in shots {c.shots()}" for c in self.characters) or "no faces found"


def build_bible(shots: list[Shot], backend: FaceBackend, fps: float, th) -> Bible:
    bible = Bible()
    for sh in shots:
        obs_list: list[FaceObs] = []
        for kf in sh.keyframes:
            img = cv2.imread(kf)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            t = sh.start + 0.5 * (sh.end - sh.start)
            for f in backend.detect(img, th.face.min_conf):
                x, y, w, h = f.bbox
                outfit = region_hist(img, x - int(0.6 * w), y + int(1.15 * h), x + int(1.6 * w), y + int(2.4 * h))
                hair = region_hist(img, x - int(0.1 * w), y - int(0.45 * h), x + int(1.1 * w), y + int(0.2 * h))
                obs_list.append(FaceObs(sh.id, kf, t, f.bbox, f.emb, outfit, hair, (w * h) / float(iw * ih)))
        # keep the most prominent face per keyframe-set as the shot's dominant faces (max 3)
        obs_list.sort(key=lambda o: -o.area_ratio)
        bible.by_shot[sh.id] = obs_list[:3]

    thr = th.face.same_character_cosine
    for sh in shots:
        for o in bible.by_shot.get(sh.id, []):
            best, best_sim = None, -1.0
            for c in bible.characters:
                cen = c.centroid()
                if cen is None or o.emb is None:
                    continue
                sim = float(np.dot(cen, o.emb))
                if sim > best_sim:
                    best, best_sim = c, sim
            if best is not None and best_sim >= thr:
                o.character = best.id
                best.obs.append(o)
            else:
                c = Character(id=len(bible.characters), obs=[o])
                o.character = c.id
                bible.characters.append(c)
    return bible
