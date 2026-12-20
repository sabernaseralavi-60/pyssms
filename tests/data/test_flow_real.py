"""Opt-in: virtual detectors and Edie on highD and NGSIM (``pytest -m data``); aggregates only."""

import os

import numpy as np
import pytest

from trajflow import catalog
from trajflow.behavior.lane_change import PRESETS, LaneTopology
from trajflow.context import LaneSet, RoadCoordinates
from trajflow.flow import Region, VirtualDetector, edie, edie_grid, passages

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))


def _need(name):
    if not HOME or catalog.dataset_folder(name, HOME) is None:
        pytest.skip(f"{name} not in PYSSMS_DATA_HOME")


def test_highd_detector_and_edie_agree():
    _need("highD")
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=PRESETS["highD"]["extra_columns"])
    top = LaneTopology.from_highd(tr)
    lanes = LaneSet.from_topology(top)
    got = lanes.assign(tr)
    assert np.mean(got["lane"] == np.asarray(tr.column("lane_id"))) > 0.99
    d = 2  # lower carriageway
    rc = RoadCoordinates.from_axis(top.axis[d], handedness=top.handedness)
    lo, hi = top.section[d]
    keep = np.isin(tr.column("lane_id"), top.order[d])
    sub = tr.select(keep)
    mid = 0.5 * (lo + hi)
    sv = passages(sub, VirtualDetector.across(rc, mid, 30.0), lane_column="lane_id")
    t0, t1 = float(sub.t.min()) + 60, float(sub.t.max()) - 60
    agg = sv.aggregate(t1 - t0, start=t0, end=t1, by_lane=False)
    e = edie(sub, Region.rectangle(t0, t1, mid - 100, mid + 100), road=rc)
    assert e.flow == pytest.approx(agg.flow[0], rel=0.05)
    assert e.speed == pytest.approx(agg.harmonic_mean_speed[0], rel=0.05)
    g = edie_grid(sub, np.arange(t0, t1, 60.0), np.linspace(lo + 20, hi - 20, 5), road=rc)
    assert np.all(np.isfinite(g.speed))


def test_ngsim_lane_set_and_detectors():
    _need("NGSIM")
    tr = catalog.recording("NGSIM", "US-101/0750am-0805am", HOME).read(
        extra_columns=("lane_id",), coordinates="local"
    )
    top = LaneTopology.from_ngsim(tr)
    rc = RoadCoordinates.from_axis(top.axis[1], handedness=top.handedness)
    lo, hi = top.section[1]
    sv = passages(tr, VirtualDetector.across(rc, 0.5 * (lo + hi), 40.0), lane_column="lane_id")
    agg = sv.aggregate(300.0)
    assert len(sv) > 1000 and np.nanmax(agg.flow) * 3600 < 3000


def test_highd_counts_conservation_and_fd():
    pytest.importorskip("scipy")
    from trajflow.flow import FDPoints, cumulative_counts, fit_fd, stationary_periods

    _need("highD")
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=PRESETS["highD"]["extra_columns"])
    top = LaneTopology.from_highd(tr)
    d = 2
    rc = RoadCoordinates.from_axis(top.axis[d], handedness=top.handedness)
    lo, hi = top.section[d]
    sub = tr.select(np.isin(tr.column("lane_id"), top.order[d]))
    st = np.linspace(lo + 40, hi - 40, 3)
    c = cumulative_counts(sub, st, road=rc)
    tt = np.linspace(c.t0 + 30, c.t_end - 30, 50)
    from trajflow.flow import conservation

    r = conservation(sub, c, tt, road=rc)
    # 7 users on rec. 1 appear between the stations after t0 (tracks starting inside)
    assert r["max_abs_difference"] <= 10
    users = c.trip_times(0, 2, by_user=True)
    assert 8 < users["trip"].mean() < 14  # 332 m at about 30 m/s
    # the entries shift the curves' labels: curve trip times are then too short
    assert c.trip_times(0, 2)["trip"].mean() < users["trip"].mean() - 5
    p = stationary_periods(c, 30.0, window=3)
    g = edie_grid(sub, np.arange(c.t0, c.t_end, 30.0), np.linspace(st[0], st[-1], 3), road=rc)
    pts = FDPoints.from_grid(g, min_time=10.0).per_lane(len(top.order[d]))
    f = fit_fd(pts, "triangular", fixed={"kj": 0.13})
    assert 20 < f.params["vf"] < 45
    assert len(p) >= 1 and np.all(p.rate * 3600 < 4000)


def test_highd_headways_lanes_and_overtakings():
    pytest.importorskip("scipy")
    from trajflow.behavior.lane_change import detect_lane_changes
    from trajflow.flow import (
        compare_distributions,
        count_dispersion,
        desired_speeds,
        lane_change_rates,
        lane_flow_distribution,
        overtakings,
        space_headways,
    )

    _need("highD")
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=PRESETS["highD"]["extra_columns"])
    top = LaneTopology.from_highd(tr)
    d = 2
    rc = RoadCoordinates.from_axis(top.axis[d], handedness=top.handedness)
    lo, hi = top.section[d]
    sub = tr.select(np.isin(tr.column("lane_id"), top.order[d]))
    sv = passages(sub, VirtualDetector.across(rc, 0.5 * (lo + hi), 30.0), lane_column="lane_id")
    left = top.order[d][0]
    h = sv.headway[sv.lane == left]
    cmp = compare_distributions(h[np.isfinite(h)], ("exponential", "lognormal", "branston"))
    assert cmp.best == "branston"  # rec. 1: following and free drivers mixed
    assert count_dispersion(sv.t[sv.lane == left], 60.0).index > 1  # platoons
    lf = lane_flow_distribution(sv.aggregate(60.0), order=top.order[d])
    assert sum(lf.describe()["overall_share"].values()) == pytest.approx(1.0)
    ds = desired_speeds(sv, threshold=5.0, model="normal")
    assert ds.n_free + ds.n_constrained + ds.n_excluded == len(sv)
    assert 25 < ds.quantile(0.5) < 55
    ov = overtakings(sub, lo + 40, hi - 40, road=rc)
    assert ov.n_overtakings > 0 and 0.1 < ov.describe()["per_vehicle_km"] < 10
    ev = detect_lane_changes(sub, **PRESETS["highD"]["detect"])
    t0, t1 = float(sub.t.min()) + 60, float(sub.t.max()) - 60
    regs = [Region.rectangle(a, a + 120, lo + 20, hi - 20) for a in np.arange(t0, t1 - 120, 120)]
    r = lane_change_rates(sub, ev, regs, road=rc)
    assert int(r.n_changes.sum()) + r.n_outside == len(ev)
    sh = space_headways(sub, np.arange(t0, t1, 30.0), road=rc, lane_column="lane_id",
                        s_lo=lo, s_hi=hi)
    assert len(sh) > 50 and float(sh.gap.min()) > 0
