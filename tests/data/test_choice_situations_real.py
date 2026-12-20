"""Opt-in: choice situations on highD and NGSIM (``pytest -m data``); counts only."""

import os

import numpy as np
import pytest

from trajflow import catalog
from trajflow.behavior.lane_change import (
    MNL,
    MOBIL_ATTRIBUTES,
    PRESETS,
    ClassifierChoice,
    LaneTopology,
    MOBILChoice,
    choice_situations,
    compare_choice_models,
    detect_lane_changes,
)
from trajflow.ml import GroupCV

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))
SIDES = ("leftPrecedingId", "leftAlongsideId", "leftFollowingId", "rightPrecedingId",
         "rightAlongsideId", "rightFollowingId")  # fmt: skip


def _need(name):
    if not HOME or catalog.dataset_folder(name, HOME) is None:
        pytest.skip(f"{name} not in PYSSMS_DATA_HOME")


def test_highd_neighbours_agree_with_provider_and_models_compare():
    _need("highD")
    p = PRESETS["highD"]
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=p["extra_columns"] + SIDES)
    ev = detect_lane_changes(tr, **p["detect"])
    top = LaneTopology.from_highd(tr)
    assert top.order == {1: (3, 2), 2: (5, 6)}
    cs = choice_situations(tr, ev, top)
    c = cs.columns
    assert cs.counts["change"] > 50 and cs.counts["stay"] > 1000
    # our lead (lag) is highD's preceding (following) or alongside vehicle on that side
    order = np.lexsort((tr.t, tr.uid))
    key = tr.uid[order].astype(np.int64) * 100000 + np.round(tr.t[order] * 25).astype(np.int64)
    side = c["alternative"] != "stay"
    want = c["chooser"][side].astype(np.int64) * 100000 + np.round(c["time"][side] * 25).astype(
        np.int64
    )
    rows = order[np.searchsorted(key, want)]
    ok = []
    for a, r, lead, lag in zip(
        c["alternative"][side], rows, c["lead_uid"][side], c["lag_uid"][side], strict=True
    ):
        col = {
            k: int(tr.columns[f"{a}{k}"][r]) for k in ("PrecedingId", "AlongsideId", "FollowingId")
        }
        ok.append(
            lead in (col["PrecedingId"], col["AlongsideId"])
            and lag in (col["FollowingId"], col["AlongsideId"])
        )
    assert np.mean(ok) > 0.99
    out = compare_choice_models(
        {
            "mnl": (MNL(), cs.choice_data()),
            "mobil": (MOBILChoice(), cs.choice_data(MOBIL_ATTRIBUTES, constants=False)),
            "ml": (ClassifierChoice(), cs.choice_data()),
        },
        GroupCV("chooser", 5),
    )
    bacc = {k: v["aggregate"]["test_balanced_accuracy"]["mean"] for k, v in out["models"].items()}
    assert all(0 <= b <= 1 for b in bacc.values())


def test_ngsim_us101_auxiliary_lane_and_ramps():
    _need("NGSIM")
    tr = catalog.recording("NGSIM", "US-101/0750am-0805am", HOME).read(
        extra_columns=("lane_id",), coordinates="local"
    )
    top = LaneTopology.from_ngsim(tr)
    assert top.order[1] == (1, 2, 3, 4, 5, 6)
    lo, hi = top.extent[6]
    slo, shi = top.section[1]
    assert lo > slo + 50 and hi < shi - 50  # the auxiliary lane exists between the ramps only
    cs = choice_situations(tr, detect_lane_changes(tr, **PRESETS["NGSIM"]["detect"]), top)
    assert cs.counts["dropped"]["excluded_lane"] > 0  # ramp merges belong to gap acceptance
    assert set(cs.describe()["choice_set_sizes"]) == {2, 3}
