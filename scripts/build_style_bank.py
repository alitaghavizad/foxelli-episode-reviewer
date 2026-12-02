"""Build config/style_examples.json: a small bank of real strategist notes used as few-shot style examples.
The file is git-ignored (Foxelli's notes are confidential). The reviewer excludes the series being evaluated.
Usage: python scripts/build_style_bank.py microdrama-review-examples"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PER_SERIES = 8


def usable(text: str) -> bool:
    t = text.strip()
    return 35 <= len(t) <= 230 and not re.search(r"https?://|\bprevious frames\b", t)


def main(root: Path) -> int:
    by_series: dict[str, list[str]] = {}
    for nj in sorted(root.glob("*/Episode*/notes.json")):
        d = json.loads(nj.read_text(encoding="utf-8"))
        for v in d["versions"]:
            for n in v["notes"]:
                t = " ".join(n["text"].replace("�", "'").split())
                if usable(t) and t not in by_series.setdefault(d["series"], []):
                    by_series[d["series"]].append(t)
    picked: dict[str, list[str]] = {}
    for series, texts in by_series.items():
        step = max(1, len(texts) // PER_SERIES)         # spread over the episode, not just the first notes
        picked[series] = texts[::step][:PER_SERIES]
    items, i = [], 0
    while any(picked.values()):                          # interleave series so any prefix is varied
        for series in list(picked):
            if picked[series]:
                items.append({"series": series, "text": picked[series].pop(0)})
        i += 1
    out = Path(__file__).resolve().parents[1] / "config" / "style_examples.json"
    out.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(items)} examples from {len(by_series)} series to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "microdrama-review-examples")))
