"""Opt-in: lane-change detection on highD and exiD (``pytest -m data``); counts only."""

import os

import numpy as np
import pytest

from trajflow import catalog
from trajflow.behavior.lane_change import PRESETS, detect_lane_changes

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))


def _need(name):
    if not HOME or catalog.dataset_folder(name, HOME) is None:
        pytest.skip(f"{name} not in PYSSMS_DATA_HOME")


def test_highd_side_agrees_with_lane_order():
    _need("highD")
    p = PRESETS["highD"]
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=p["extra_columns"])
    ev = detect_lane_changes(tr, **p["detect"])
    assert len(ev) > 50 and ev.settings["handedness"] == "left"
    # highD: lane ids grow towards the median in the upper direction (ids < 5 here) and away
    # from it in the lower one, so a change to a larger id is left above and right below
    upper = ev.from_lane < 5
    expect_left = np.where(upper, ev.to_lane > ev.from_lane, ev.to_lane < ev.from_lane)
    assert np.array_equal(ev.side == "left", expect_left)


def test_exid_flag_not_lanelet_and_offset_points_left():
    _need("exiD")
    p = PRESETS["exiD"]
    tr = catalog.recording("exiD", 30, HOME).read(extra_columns=p["extra_columns"])
    flag = detect_lane_changes(tr, **p["detect"])
    lanelet = detect_lane_changes(tr, "lane_id", column="lanelet_id", min_shift=0.0)
    assert len(flag) > 0 and sum(lanelet.rejected.values()) + len(lanelet) > 3 * len(flag)
    geo = detect_lane_changes(tr, "flag", min_shift=0.0, span=4.0, window=1.5)
    g = {
        (u, round(t, 2)): (s, sh)
        for u, t, s, sh in zip(geo.uid, geo.t_cross, geo.side, geo.shift, strict=True)
    }
    agree = []
    for u, t, s in zip(flag.uid, flag.t_cross, flag.side, strict=True):
        k = (u, round(t, 2))
        rows = np.flatnonzero((tr.uid == u) & (np.abs(tr.t - t) <= 4))
        bend = np.degrees(np.ptp(np.unwrap(np.arctan2(tr.vy[rows], tr.vx[rows]))))
        if k in g and bend < 2 and abs(g[k][1]) > 1.5:
            agree.append(g[k][0] == s)
    assert len(agree) >= 5 and np.mean(agree) >= 0.9


def test_highd_lateral_profiles():
    from trajflow.behavior.lane_change import compare_lateral_profiles, lateral_profiles

    _need("highD")
    p = PRESETS["highD"]
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=p["extra_columns"])
    ev = detect_lane_changes(tr, **p["detect"], span=8.0)
    cmp = compare_lateral_profiles(lateral_profiles(tr, ev))
    tab = {r["model"]: r for r in cmp["table"]}
    assert all(r["n_converged"] >= 0.9 * len(ev) for r in tab.values())
    assert tab["quintic"]["aic_median"] < tab["linear"]["aic_median"]
    d = cmp["fits"]["quintic"].describe()
    assert d["n_used"] > 20 and 3.0 < d["duration_q"][1] < 12.0
