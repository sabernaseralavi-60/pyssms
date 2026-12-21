"""Shared helpers of the article's analyses: paths, data home, JSON output (aggregates only)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ARTICLE = HERE.parent
ROOT = ARTICLE.parents[1]
RESULTS = ARTICLE / "results"
sys.path.insert(0, str(ROOT / "src"))

NGSIM_FREEWAY = ("US-101/0750am-0805am", "US-101/0805am-0820am", "US-101/0820am-0835am",
                 "I-80/0400pm-0415pm", "I-80/0500pm-0515pm", "I-80/0515pm-0530pm")


def data_home() -> str:
    """``TRAJFLOW_DATA_HOME`` (default: ``data_raw`` of the repository)."""
    return os.environ.get("TRAJFLOW_DATA_HOME", str(ROOT / "data_raw"))


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating | float):
        return None if not np.isfinite(x) else float(x)
    return x


def save(name: str, obj: Any) -> Path:
    """Write ``results/<name>.json`` (NaN and inf as null)."""
    p = RESULTS / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_plain(obj), indent=1) + "\n", encoding="utf-8")
    return p


def load(name: str) -> Any:
    """Read ``results/<name>.json``."""
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def tag(rec: str) -> str:
    """File-safe name of a recording id."""
    return rec.replace("/", "_")
