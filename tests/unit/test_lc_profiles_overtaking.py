"""Lane-change lateral profiles, overtaking gap acceptance, never-accepting drivers, map repair."""

import json

import numpy as np
import pytest

from trajflow import maps
from trajflow.behavior.gap_acceptance import (
    MaximumLikelihood,
    meeting_times,
    offered_gaps,
    overtaking_gaps,
    overtaking_maneuvers,
    relative_gap,
)
from trajflow.behavior.lane_change import (
    LATERAL_PROFILES,
    Logistic,
    compare_lateral_profiles,
    detect_lane_changes,
    fit_lateral_profile,
    fit_lateral_profiles,
    lateral_profiles,
)
from trajflow.flow.headways import fit_distribution
from trajflow.testing import (
    ConformanceError,
    check_lateral_profile,
    synthetic_overtaking,
)
from trajflow.trajectories import from_arrays

DT = 0.04


def _changes(shape, durations, noise=0.0, seed=0, width=3.5):
    rng = np.random.default_rng(seed)
    cols = [[], [], [], [], []]
    for u, d in enumerate(durations):
        t = np.arange(0, 24, DT)
        y = width * shape.fraction((t - 12.0) / d) + rng.normal(0, noise, t.size)
        for c, v in zip(cols, (t, np.full(t.size, u), 25 * t, y, np.where(y < width / 2, 1, 2)),
                        strict=True):  # fmt: skip
            c.append(v)
    t, u, x, y, lane = (np.concatenate(c) for c in cols)
    return from_arrays(t, u, x, y, length=4.5, width=1.8, columns={"lane_id": lane})


# ---------------------------------------------------------------- lateral profiles
@pytest.mark.parametrize("name", list(LATERAL_PROFILES))
def test_builtin_shapes_conform(name):
    assert check_lateral_profile(name)["name"] == name


def test_profiles_recover_durations_and_pick_the_true_shape():
    dur = [3.0, 4.5, 6.0]
    for true in ("quintic", "cosine"):
        tr = _changes(LATERAL_PROFILES[true](), dur)
        ev = detect_lane_changes(tr, span=8.0)
        pr = lateral_profiles(tr, ev)
        assert len(pr) == 3 and pr.settings["span"] == 8.0
        cmp = compare_lateral_profiles(pr)
        best = {r["model"]: r["n_best"] for r in cmp["table"]}
        assert best[true] == 3
        f = cmp["fits"][true]
        assert np.allclose(f.values["duration"], dur, atol=0.02)
        assert np.allclose(f.values["width"], 3.5, atol=0.01)
        assert np.allclose(f.t_start, 12.0 - np.array(dur) / 2, atol=0.02)
        json.dumps(f.describe())
    # peak lateral speed and acceleration of the cosine: pi/2 W / T and pi^2/2 W / T^2
    assert f.values["v_lat_peak"][1] == pytest.approx(np.pi / 2 * 3.5 / 4.5, rel=0.01)
    assert f.values["a_lat_peak"][1] == pytest.approx(np.pi**2 / 2 * 3.5 / 4.5**2, rel=0.02)
    assert f.durations.size == 3


def test_noisy_profiles_and_duration_distribution():
    rng = np.random.default_rng(3)
    dur = np.exp(rng.normal(np.log(4.5), 0.25, 40))
    tr = _changes(LATERAL_PROFILES["quintic"](), dur, noise=0.03, seed=1)
    f = fit_lateral_profiles(lateral_profiles(tr, detect_lane_changes(tr, span=8.0)), "quintic")
    assert np.median(np.abs(f.values["duration"] - dur)) < 0.25
    fit = fit_distribution(f.durations, "lognormal")
    assert json.dumps(fit.describe())


def test_truncation_short_samples_and_options():
    tr = _changes(LATERAL_PROFILES["cosine"](), [7.0])
    tr = from_arrays(tr.t, tr.uid, tr.x, tr.y, length=4.5, width=1.8,
                     columns={"lane_id": tr.column("lane_id"), "lat": tr.y})  # fmt: skip
    ev = detect_lane_changes(tr, span=8.0, lateral_column="lat")
    short = fit_lateral_profiles(lateral_profiles(tr, ev, span=3.0), "cosine")
    assert short.values["truncated"][0] and short.durations.size == 0
    assert short.describe()["n_truncated"] == 1
    r = fit_lateral_profile([0, 1, 2], [0, 1, 2])
    assert not r["converged"] and np.isnan(r["duration"])
    with pytest.raises(ValueError):
        Logistic(q=0.6)
    lg = fit_lateral_profiles(lateral_profiles(tr, ev), Logistic(q=0.02))
    assert lg.settings["shape"] == {"q": 0.02}


def test_custom_shape_registers_and_broken_shape_fails():
    class Cubic:
        name, bounded, peak_rate, peak_curvature, settings = "cubic", True, 1.5, 6.0, {}

        def fraction(self, z):
            s = np.clip(np.asarray(z, float) + 0.5, 0, 1)
            return 3 * s**2 - 2 * s**3

        def rate(self, z):
            s = np.asarray(z, float) + 0.5
            return np.where((s > 0) & (s < 1), 6 * s * (1 - s), 0.0)

        def curvature(self, z):
            s = np.asarray(z, float) + 0.5
            return np.where((s > 0) & (s < 1), 6 - 12 * s, 0.0)

    LATERAL_PROFILES.register("cubic_test", Cubic)
    try:
        assert check_lateral_profile("cubic_test")["name"] == "cubic"
    finally:
        LATERAL_PROFILES.unregister("cubic_test")

    class Bad(Cubic):
        peak_rate = 1.0  # below the true maximum 1.5

    with pytest.raises(ConformanceError):
        check_lateral_profile(Bad)
    with pytest.raises(TypeError):
        LATERAL_PROFILES.register("bad", object)


# ---------------------------------------------------------------- overtaking
def test_relative_gap_and_meetings():
    assert relative_gap(10.0, 20.0, 25.0) == pytest.approx(10 / 1.8)
    tr, sub, tru = synthetic_overtaking(n_subjects=20, duration=900.0, seed=2)
    p = int(sub["passive"][3])
    m = meeting_times(tr, p)
    assert np.allclose(m["t"], tru["meetings"][p], atol=1e-9)
    # successive meetings = oncoming headways / (1 + vp / vo)
    tau = np.sort(np.unique(tr.t[tr.uid == m["uid"][0]]))[0]
    assert tau >= 0 and np.all(np.diff(m["t"]) > 0)


def test_overtaking_gaps_and_maneuvers():
    tr, sub, tru = synthetic_overtaking(n_subjects=120, duration=2000.0, seed=4)
    obs = overtaking_gaps(tr, sub["overtaker"], sub["passive"], sub["arrival"],
                          sub["departure"], observed=(0.0, 2300.0))  # fmt: skip
    ref = offered_gaps(sub["overtaker"], sub["arrival"], sub["departure"],
                       {o: tru["meetings"][p] for o, p in
                        zip(sub["overtaker"], sub["passive"], strict=True)},
                       (0.0, 2300.0), end=sub["arrival"] + 299.5)  # fmt: skip
    assert np.allclose(obs.size, ref.size) and np.array_equal(obs.accepted, ref.accepted)
    cov = obs.covariates
    assert np.allclose(cov["passive_distance"], 20.0 * obs.size)
    assert np.allclose(cov["oncomer_speed"][np.isfinite(cov["oncomer_speed"])], 25.0)
    # a driver who accepts at the start of a gap sees the closing oncomer (20 m behind the
    # passive vehicle): distance = size * (vp + vo) + 20 (up to 3 m: the overtaker speeds up
    # within the 0.5 s sample after it departs)
    acc = obs.accepted & np.isfinite(cov["oncomer_distance"])
    assert np.allclose(cov["oncomer_distance"][acc], obs.size[acc] * 45.0 + 20.0, atol=3.0)
    rej = ~obs.accepted & np.isfinite(cov["oncomer_distance"])
    assert np.allclose(cov["oncomer_distance"][rej], obs.size[rej] * 45.0 + 20.0, atol=0.5)
    json.dumps(obs.describe())
    ok = np.isfinite(sub["departure"])
    mv = overtaking_maneuvers(tr, sub["overtaker"][ok], sub["passive"][ok],
                              sub["departure"][ok], sub["departure"][ok] + 8.0)  # fmt: skip
    assert np.allclose(mv["used_time"], 8.0)
    assert np.allclose(mv["used_distance"], 26.0 * 8.0, atol=1.0)
    fin = np.isfinite(mv["net_gap"])
    assert fin.sum() > 10 and np.all(mv["net_gap"][fin] < mv["gross_gap"][fin])
    # net gap = gross gap minus the 20 m headway closed at vp + 6 + vo (the overtaker departs
    # just after the opening meeting and drives 6 m/s faster)
    assert np.allclose(mv["gross_gap"][fin] - mv["net_gap"][fin], 20.0 / 51.0, atol=0.01)


def test_never_overtaking_share_is_recovered():
    est = []
    for seed in range(2):
        _, sub, tru = synthetic_overtaking(n_subjects=800, duration=12000.0, seed=seed)
        obs = offered_gaps(sub["overtaker"], sub["arrival"], sub["departure"],
                           {o: tru["meetings"][p] for o, p in
                            zip(sub["overtaker"], sub["passive"], strict=True)},
                           (0.0, 12300.0), end=sub["arrival"] + 299.5)  # fmt: skip
        r = MaximumLikelihood(never=True).fit(obs)
        est.append((r.critical_gap, r.details["sigma"], r.details["p_never"]))
        plain = MaximumLikelihood().fit(obs)
        assert plain.details["loglik"] < r.details["loglik"]
        assert np.isfinite(r.details["se_logit_never"]) and r.settings["never"]
    med, sig, p = np.mean(est, axis=0)
    assert abs(med - 12.0) < 0.8 and abs(sig - 0.3) < 0.05 and abs(p - 0.2) < 0.03
    with pytest.raises(ValueError, match="right_censored"):
        MaximumLikelihood(never=True, right_censored=False)


def test_hoogendoorn_table_12_1_one_offer_per_driver():
    """Uniform critical gaps (7-13 s) and uniform offered gaps (5-15 s), one offer per driver:
    the share accepted equals the critical-gap distribution, and ML recovers it.
    """  # noqa: D205
    rng = np.random.default_rng(7)
    n = 6000
    offered = rng.uniform(5, 15, n)
    crit = rng.uniform(7, 13, n)
    acc = offered >= crit
    # one lag per driver: stream = one passage at arrival + offered; departure at arrival
    arr = np.arange(n) * 100.0
    obs = offered_gaps(np.arange(n), arr, np.where(acc, arr, np.nan),
                       {i: [arr[i] + offered[i]] for i in range(n)}, (0.0, n * 100.0),
                       end=arr + offered + 1.0)  # fmt: skip
    for lo, hi, share in ((9, 11, 0.5), (7, 9, 1 / 6), (11, 13, 5 / 6)):
        m = (offered >= lo) & (offered < hi)
        assert abs(acc[m].mean() - share) < 0.05
    r = MaximumLikelihood("normal").fit(obs)
    assert abs(r.critical_gap - 10.0) < 0.15 and abs(r.details["sd"] - 6 / 12**0.5) < 0.3


# ---------------------------------------------------------------- map topology repair
def _ll(i, x0, x1, y0):
    xs = np.linspace(x0, x1, 5)
    return maps.Lanelet(i, np.c_[xs, np.full(5, y0 + 3.5)], np.c_[xs, np.full(5, y0)],
                        tuple(range(5)), tuple(range(5)), {"subtype": "road"})  # fmt: skip


def _map():
    lls = {1: _ll(1, 0, 50, -1.75), 2: _ll(2, 52, 100, -1.75), 3: _ll(3, 52, 100, 1.75)}
    return maps.LaneletMap({}, {}, lls, [], {"tol": 0.05})


def test_repair_topology_geometric_and_observed():
    m = _map()
    assert m.successors(1) == []
    g = maps.repair_topology(m, "geometric")
    assert g.successors(1) == [2] and g.predecessors(2) == [1]
    assert g.settings["topology_repair"][0]["n_added"] == 1 and m.successors(1) == []
    assert maps.repair_topology(m, "geometric", tol=1.0).successors(1) == []
    assert g.translated(1.0, 0.0).successors(1) == [2]
    json.dumps(g.describe())
    # 4 vehicles stay in the lane, 3 change to the neighbour lane in the gap (x = 51)
    t = np.arange(0, 4, 0.04)
    rows = []
    for u in range(7):
        x = 25.0 * t
        y = np.where((u >= 4) & (x > 51), 3.5, 0.0)
        rows.append((t, np.full(t.size, u), x, y))
    tr = from_arrays(*(np.concatenate(c) for c in zip(*rows, strict=True)), length=4.5,
                     width=1.8, kind="car")  # fmt: skip
    o = maps.repair_topology(m, traj=tr)
    assert o.successors(1) == [2] and 3 not in o.successors(1)
    assert maps.repair_topology(m, traj=tr, min_count=5).successors(1) == []
    with pytest.raises(ValueError):
        maps.repair_topology(m, "observed")
    with pytest.raises(ValueError):
        maps.repair_topology(m, "nearest")
