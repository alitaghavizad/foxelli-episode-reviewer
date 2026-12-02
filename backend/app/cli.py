"""Run a review from the command line with the offline mock client: python -m app.cli video.mp4"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .pipeline.review import run_review
from .vision.mock import MockVisionClient


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--keep", action="store_true", help="keep the work directory")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as td:
        res = run_review(Path(a.video), MockVisionClient(), Path(td) / "job",
                         lambda s, p, m: print(f"[{p:4.0%}] {s}: {m}", file=sys.stderr))
    print(json.dumps(res.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
