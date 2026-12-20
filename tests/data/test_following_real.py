"""Opt-in checks on locally licensed data (``pytest -m data``; never in CI).

Set ``PYSSMS_DATA_HOME`` to the folder that holds the unpacked data sets (for example the
git-ignored ``data_raw``). Nothing is copied or written; only aggregates are asserted.

The gap of :func:`trajflow.following.following_pairs` is compared with the data sets' own headway
columns: highD ``dhw`` and exiD ``leadDHW``. This checks that our reading of the leader ids, the
centres and the lengths matches the provider's own computation; it is software agreement, not a
validation of either quantity.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from trajflow import io
from trajflow.following import following_pairs

pytestmark = pytest.mark.data
_ENV = os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME")
HOME = Path(_ENV) if _ENV else None


def _file(rel: str) -> Path:
    if HOME is None or not (HOME / rel).exists():
        pytest.skip(f"PYSSMS_DATA_HOME/{rel} not available")
    return HOME / rel


def test_highd_gap_matches_dhw():
    f = _file("highD-dataset-v1.0/data/01_tracks.csv")
    tr = io.read_levelx(
        f, recording_meta_csv=str(f).replace("_tracks", "_recordingMeta"),
        extra_columns=("precedingId", "xAcceleration", "yAcceleration", "dhw"),
    )  # fmt: skip
    p = following_pairs(tr)
    diff = p.gap - tr.column("dhw")[p.row_f]
    assert len(p) > 100_000
    assert np.median(np.abs(diff)) < 0.02
    assert np.quantile(np.abs(diff), 0.95) < 0.1


def test_exid_gap_matches_lead_dhw():
    f = _file("exiD-dataset-v2.1/data/00_tracks.csv")
    tr = io.read_levelx(
        f, recording_meta_csv=str(f).replace("_tracks", "_recordingMeta"),
        extra_columns=("leadId", "leadDHW"),
    )  # fmt: skip
    p = following_pairs(tr, lateral_max=0.5)
    ref = tr.column("leadDHW")[p.row_f]
    diff = p.gap - ref
    assert len(p) > 10_000
    assert np.median(np.abs(diff)) < 0.1
