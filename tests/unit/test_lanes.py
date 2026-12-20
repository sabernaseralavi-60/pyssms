import json

import numpy as np
import pytest

from trajflow.behavior.lane_change import LaneChangeEvents
from trajflow.context import RoadCoordinates
from trajflow.flow import (
    Region,
    VirtualDetector,
    edie,
    lane_change_rates,
    lane_flow_distribution,
    lane_use,
    overtakings,
    passages,
)
from trajflow.testing import synthetic_stream


def two_lanes():
    a1 = np.arange(0.0, 600.0, 2.0)
    a2 = np.arange(0.0, 600.0, 4.0)
    a = np.r_[a1, a2]
    v = np.r_[np.full(a1.size, 20.0), np.full(a2.size, 30.0)]
    lanes = np.r_[np.ones(a1.size, int), np.full(a2.size, 2)]
    return synthetic_stream(a, v, lanes)


def test_lane_flow_distribution_shares_and_order():
    tr = two_lanes()
    rc = RoadCoordinates.from_axis((1.0, 0.0))
    sv = passages(tr, VirtualDetector.across(rc, 250.0), lane_column="lane_id")
    agg = sv.aggregate(60.0, start=13.0, end=553.0)
    d = lane_flow_distribution(agg)
    assert d.lanes == (1, 2) and d.flow.shape == (9, 2)
    np.testing.assert_allclose(d.flow[:, 0], 0.5)
    np.testing.assert_allclose(d.flow[:, 1], 0.25)
    np.testing.assert_allclose(d.share[:, 0], 2 / 3)
    r = lane_flow_distribution(agg, order=(2, 1))
    assert r.lanes == (2, 1)
    np.testing.assert_allclose(r.share[:, 0], 1 / 3)
    b = d.binned(np.array([0.5, 1.0]))
    assert b["n"].tolist() == [9] and b["mean_share"][0, 1] == pytest.approx(1 / 3)
    assert d.describe()["overall_share"]["1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        lane_flow_distribution(agg, order=(1,))
    with pytest.raises(ValueError):
        lane_flow_distribution(sv.aggregate(60.0, by_lane=False))
    json.dumps(d.describe())


def test_lane_use_by_speed():
    tr = two_lanes()
    rc = RoadCoordinates.from_axis((1.0, 0.0))
    sv = passages(tr, VirtualDetector.across(rc, 250.0), lane_column="lane_id")
    u = lane_use(sv, [0.0, 25.0, 40.0])
    assert u.counts[0].tolist() == [int(np.sum(sv.lane == 1)), 0]
    assert u.counts[1].tolist() == [0, int(np.sum(sv.lane == 2))]
    assert u.share[1, 1] == 1.0 and u.settings["n_outside"] == 0
    u2 = lane_use(sv, [0.0, 3.0, 10.0], values=sv.length, quantity="length")
    assert u2.counts[1].sum() == len(sv)
    json.dumps(u.describe())


def _event(tr, uid, t_cross, side):
    rows = np.flatnonzero(tr.uid == uid)
    rows = rows[np.argsort(tr.t[rows])]
    k = int(np.searchsorted(tr.t[rows], t_cross)) - 1
    return rows[k], rows[k + 1], side


def _events(tr, spec):
    ev = [_event(tr, *s) for s in spec]
    n = len(ev)
    rb = np.array([e[0] for e in ev], np.intp)
    ra = np.array([e[1] for e in ev], np.intp)
    return LaneChangeEvents(
        np.asarray(tr.uid[rb], np.int64), np.array([s[1] for s in spec], float),
        np.full(n, np.nan), np.full(n, np.nan), np.ones(n, np.int64), np.full(n, 2, np.int64),
        np.array([e[2] for e in ev]), np.ones(n), np.zeros(n, np.int64), rb, ra, {},
        {"method": "test"})


def test_lane_change_rates_exact_counts_and_state():
    tr = synthetic_stream(np.arange(0.0, 200.0, 2.0), 20.0)
    # uid i arrives at 2 (i - 1); s = 20 (t - a)
    ev = _events(tr, [(11, 25.02, "left"), (21, 45.02, "right"), (31, 75.02, "left"),
                      (91, 190.02, "left")])
    s_ev = 20 * (np.array([25.02, 45.02, 75.02]) - np.array([20.0, 40.0, 60.0]))
    assert np.all(s_ev < 400)  # 100, 100, 300 m
    regs = [Region.rectangle(20, 100, 0, 200), Region.rectangle(20, 100, 200, 400)]
    r = lane_change_rates(tr, ev, regs)
    assert r.n_changes.tolist() == [2, 1] and r.n_left.tolist() == [1, 1]
    assert r.n_outside == 1
    np.testing.assert_allclose(r.area, 80 * 200)
    np.testing.assert_allclose(r.rate, np.array([2, 1]) / 16000)
    np.testing.assert_allclose(r.rate_per_km_h, np.array([2, 1]) / 16000 * 3.6e6)
    e = edie(tr, regs[0])
    assert r.flow[0] == pytest.approx(e.flow) and r.density[0] == pytest.approx(0.025)
    assert r.per_vehicle_km[0] == pytest.approx(2 / e.total_distance * 1000)
    json.dumps(r.describe())
    bad = _events(tr, [(11, 25.02, "left")])
    object.__setattr__(bad, "uid", np.array([12]))
    with pytest.raises(ValueError):
        lane_change_rates(tr, bad, regs)


def test_overtakings_match_brute_force():
    rng = np.random.default_rng(1)
    a = np.sort(rng.uniform(0, 300, 120))
    v = rng.uniform(12, 32, 120)
    tr = synthetic_stream(a, v, s_range=(-50, 600))
    o = overtakings(tr, 100.0, 400.0)
    tin, tout = a + 100 / v, a + 400 / v
    ii, jj = np.meshgrid(np.arange(120), np.arange(120), indexing="ij")
    inv = (tin[ii] < tin[jj]) & (tout[ii] > tout[jj])  # j overtakes i
    assert o.n_overtakings == int(inv.sum()) > 0
    uid = np.arange(1, 121)
    by_uid = dict(zip(o.uid.tolist(), o.overtook.tolist(), strict=True))
    assert [by_uid[u] for u in uid] == inv.sum(axis=0).tolist()
    by_uid = dict(zip(o.uid.tolist(), o.overtaken.tolist(), strict=True))
    assert [by_uid[u] for u in uid] == inv.sum(axis=1).tolist()
    np.testing.assert_allclose(np.sort(o.t_out), np.sort(tout))
    d = o.describe()
    assert d["per_vehicle_km"] == pytest.approx(o.n_overtakings / (120 * 0.3))
    plat = synthetic_stream(np.arange(0, 100, 2.0), 20.0)
    assert overtakings(plat, 100.0, 400.0).n_overtakings == 0
    with pytest.raises(ValueError):
        overtakings(tr, 400.0, 100.0)
