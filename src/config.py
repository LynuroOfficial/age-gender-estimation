"""Load the YAML config and apply command-line overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def override(cfg: dict, section: str, key: str, value) -> dict:
    """Return a copy of cfg with cfg[section][key] = value (ignored when value is None)."""
    if value is None:
        return cfg
    cfg = copy.deepcopy(cfg)
    cfg[section][key] = value
    return cfg
