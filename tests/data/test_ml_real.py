"""Opt-in: leakage-checked splits drive calibration on real highD episodes (``pytest -m data``).

Software behaviour only (folds, groups and records); no claim about calibrated parameters.
"""

import json
import os

import numpy as np
import pytest

from trajflow import catalog
from trajflow.behavior.car_following import episode_data, get_model
from trajflow.following import episode_table, following_pairs

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))


def _episodes(rec, k):
    tr = catalog.recording("highD", rec, HOME).read(extra_columns=("precedingId",))
    pairs = following_pairs(tr, max_step=0.05).longer_than(10.0)
    return [episode_data(pairs, int(e)) for e in episode_table(pairs)["episode"][:k]]


def test_cross_calibration_on_two_highd_recordings():
    from trajflow.fitting import cross_calibrate, episode_design
    from trajflow.ml import GroupCV, LeaveOneGroupOut

    if not HOME or catalog.dataset_folder("highD", HOME) is None:
        pytest.skip("highD not in PYSSMS_DATA_HOME")
    eps = _episodes(1, 6) + _episodes(2, 6)
    d = episode_design(eps, recording=[1] * 6 + [2] * 6, dataset="highD")
    assert np.unique(d.group("vehicle")).size == len(
        {(r, e.follower) for r, e in zip(d.group("recording"), eps, strict=True)}
    )
    kw = {"optimizer": "random", "budget": 20, "seeds": (0,), "free": ["T", "s0"]}
    logo = cross_calibrate(get_model("IDM"), eps, LeaveOneGroupOut("recording"), d, **kw)
    assert [f.test["n_episodes"] for f in logo.folds] == [6, 6]
    assert all(np.isfinite(r["test_rmse_gap"]) for r in logo.table())
    cv = cross_calibrate(get_model("IDM"), eps, GroupCV("vehicle", 3), d, **kw)
    assert sum(f.test["n_episodes"] for f in cv.folds) == 12
    json.dumps(cv.record(), allow_nan=True)
