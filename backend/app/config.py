"""Loads config/models.yaml and config/thresholds.yaml. Everything tunable lives in those files."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("EPISODE_CONFIG_DIR", ROOT / "config"))
MODELS_DIR = Path(os.environ.get("EPISODE_MODELS_DIR", ROOT / "backend" / "models"))


def _ns(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    return obj


@lru_cache(maxsize=1)
def load_models_cfg() -> dict:
    with open(CONFIG_DIR / "models.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_thresholds() -> SimpleNamespace:
    with open(CONFIG_DIR / "thresholds.yaml", encoding="utf-8") as f:
        return _ns(yaml.safe_load(f))
