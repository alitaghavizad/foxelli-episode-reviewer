"""Optional series context: the series bible (series.json) and cast reference images. The brief says only the video
is provided, so everything here is optional and the review works without it."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

BIBLE_FIELDS = ("logline", "concept", "genre", "tone", "visual_style", "world", "non_negotiables", "central_question")


@dataclass
class SeriesContext:
    name: str = ""
    text: str = ""                                            # compact bible text for the prompt
    cast: list[tuple[str, bytes]] = field(default_factory=list)   # (character name, jpeg bytes)

    @property
    def empty(self) -> bool:
        return not self.text and not self.cast


def _clean(s: str) -> str:
    return " ".join(str(s).replace("�", "-").split())


def bible_text(data: dict, max_chars: int) -> str:
    """Compact the bible into prompt text, keeping the parts that decide how an episode should look and feel."""
    bible = data.get("bible", data)
    lines = [f"Series: {data.get('series', 'unknown')}"]
    # Characters come first: notes often say "he is not as mysterious as before", which needs their description.
    # The old order put long bible fields first and the character descriptions were cut off by the size cap.
    for c in data.get("characters", [])[:10]:
        if isinstance(c, dict):
            lines.append(f"Character - {_clean(c.get('name', ''))}: {_clean(c.get('description', ''))[:300]}")
    for key in BIBLE_FIELDS:
        v = bible.get(key)
        if v:
            lines.append(f"{key.replace('_', ' ').capitalize()}: {_clean(v)[:420]}")
    text = "\n".join(lines)
    return text[:max_chars]


def _jpeg(raw: bytes, max_side: int = 384) -> bytes | None:
    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    h, w = arr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else None


def from_parts(series_json: bytes | None, images: dict[str, bytes], max_chars: int, max_images: int) -> SeriesContext:
    """Build a context from uploaded bytes. `images` maps a display name (usually the file stem) to image bytes."""
    ctx = SeriesContext()
    if series_json:
        try:
            data = json.loads(series_json.decode("utf-8", errors="replace"))
            if isinstance(data, dict):
                ctx.name = str(data.get("series", ""))
                ctx.text = bible_text(data, max_chars)
        except (ValueError, TypeError):
            pass                                              # an unreadable bible is ignored, not fatal
    for name, raw in list(images.items())[:max_images]:
        j = _jpeg(raw)
        if j:
            ctx.cast.append((name, j))
    return ctx


def from_dir(series_dir: Path, max_chars: int, max_images: int) -> SeriesContext:
    """Foxelli layout: <series>/series.json and <series>/cast/*.jpg."""
    sj = series_dir / "series.json"
    imgs = {p.stem: p.read_bytes() for p in sorted((series_dir / "cast").glob("*.jpg"))} if (series_dir / "cast").exists() else {}
    return from_parts(sj.read_bytes() if sj.exists() else None, imgs, max_chars, max_images)
