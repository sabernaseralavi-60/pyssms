import json
import math

import numpy as np
import pytest

from trajflow.behavior.car_following import LeaderInput, simulate_platoon, simulate_ring
from trajflow.flow import (
    WAVE_SPEED_ESTIMATORS,
    SpeedField,
    SpeedObservations,
    VirtualDetector,
    adaptive_smoothing,
    breakdowns,
    edie_grid,
    hysteresis_loop,
    hysteresis_loops,
    newell_shift,
    newell_shifts,
    oscillations,
    passages,
    stochastic_capacity,
    wave_speed,
)
from trajflow.following import FollowingPairs
from trajflow.testing import (
    ConformanceError,
    check_wave_speed_estimator,
    synthetic_stream,
    synthetic_wave_field,
)

C_CONG = -16 / 3.6
PHI = (1 + 5**0.5) / 2


def detector_obs(c=C_CONG, period=300.0, spacing=1000.0, interval=60.0):
    tt = np.arange(0, 3600, 1.0)
    ts, ss, vs = [], [], []
    for s in np.arange(0, 5001, spacing):
        xi = tt - s / c
        w = 2 * np.pi * xi / period
        v = 10 - 4 * (np.cos(w) + 0.5 * np.cos(w / PHI))
        vb = v.reshape(-1, int(interval)).mean(1)
        ts.append(np.arange(interval / 2, 3600, interval))
        ss.append(np.full(vb.size, s))
        vs.append(vb)
    return SpeedObservations.from_arrays(np.concatenate(ts), np.concatenate(ss), np.concatenate(vs))


# ------------------------------------------------------------------ adaptive smoothing
def test_asm_reconstructs_congested_wave_better_than_isotropic():
    truth = synthetic_wave_field(C_CONG, 300.0, 4.0, 10.0, t=(0, 3600, 10.0), s=(0, 5001, 100.0))
    obs = detector_obs()
    asm = adaptive_smoothing(obs, truth.t, truth.s, sigma=500, tau=30)
    iso = adaptive_smoothing(obs, truth.t, truth.s, sigma=500, tau=30, c_free=1e9, c_cong=-1e9)
    inner = (truth.t > 600) & (truth.t < 3000)
    mid = np.isin(truth.s, [500, 1500, 2500, 3500, 4500])

    def rmse(f):
        return float(np.sqrt(np.mean((f.speed[inner][:, mid] - truth.speed[inner][:, mid]) ** 2)))

    assert rmse(asm) < 1.2 < 3.0 < rmse(iso)
    assert np.all((asm.congestion >= 0) & (asm.congestion <= 1))
    assert asm.settings["c_cong"] == C_CONG and asm.settings["n_obs"] == len(obs)
    assert wave_speed(asm).speed * 3.6 == pytest.approx(-16, abs=1.0)
    json.dumps(asm.describe())


def test_asm_constant_field_and_free_weight():
    obs = SpeedObservations.from_arrays([0, 0, 60, 60], [0, 500, 0, 500], [30.0] * 4)
    f = adaptive_smoothing(obs, [0, 30, 60], [0, 250, 500], sigma=250, tau=30)
    np.testing.assert_allclose(f.speed, 30.0)
    assert np.all(f.congestion < 0.01)
    far = adaptive_smoothing(obs, [0.0], [5000.0], sigma=100, tau=30)
    assert np.isnan(far.speed).all()


def test_asm_rejects_bad_parameters():
    obs = SpeedObservations.from_arrays([0], [0], [10])
    with pytest.raises(ValueError):
        adaptive_smoothing(obs, [0], [0], sigma=100, tau=10, c_cong=5.0)
    with pytest.raises(ValueError):
        adaptive_smoothing(obs, [1, 0], [0], sigma=100, tau=10)
    with pytest.raises(ValueError):
        SpeedObservations(np.zeros(2), np.zeros(2), np.zeros(1), np.ones(2))


def test_observations_from_trajectories_grid_and_detectors():
    tr = synthetic_stream(np.arange(0, 60, 4.0), 20.0, s_range=(0, 400), dt=0.5)
    o = SpeedObservations.from_trajectories(tr, every=2)
    assert 0.45 * len(tr) <= len(o) <= 0.55 * len(tr) + 15
    np.testing.assert_allclose(o.v, 20.0)
    g = edie_grid(tr, np.arange(20, 80, 10.0), np.arange(0, 401, 100.0))
    og = SpeedObservations.from_grid(g, weight="time")
    np.testing.assert_allclose(og.v, 20.0)
    assert og.settings["weight"] == "time" and np.all(og.weight > 0)
    sf = SpeedField.from_grid(g)
    assert sf.speed.shape == (5, 4) and sf.series(150.0).shape == (5,)
    aggs = [(s, passages(tr, VirtualDetector((s, 5.0), (s, -5.0)))
             .aggregate(10.0, start=20.0, end=70.0)) for s in (100.0, 300.0)]
    od = SpeedObservations.from_detectors(aggs, weight="count")
    assert set(od.s) == {100.0, 300.0}
    np.testing.assert_allclose(od.v, 20.0)


# ------------------------------------------------------------------ wave speed
@pytest.mark.parametrize("name", ["cross_correlation", "shear"])
def test_builtin_estimators_conform(name):
    r = check_wave_speed_estimator(WAVE_SPEED_ESTIMATORS[name])
    assert len(r) == 2


def test_wave_speed_pairs_and_options():
    f = synthetic_wave_field(s=(0, 600, 100.0))
    r = wave_speed(f, max_distance=300, min_distance=100)
    assert r.n_pairs == 12 and np.all(r.pairs["lag"] < 0)  # seen downstream first
    ds = r.pairs["s_b"] - r.pairs["s_a"]
    np.testing.assert_allclose(r.pairs["lag"], ds / C_CONG, atol=0.6)
    with pytest.raises(ValueError):
        wave_speed(f, max_distance=10)
    with pytest.raises(KeyError):
        wave_speed(f, "nope")


def test_register_custom_estimator_and_failing_check():
    from trajflow.flow.waves import WaveSpeed

    def fixed(field, **_):
        return WaveSpeed(1.0, 1.0, 1.0, 0, {}, "fixed")

    WAVE_SPEED_ESTIMATORS.register("fixed_test", fixed)
    try:
        assert wave_speed(synthetic_wave_field(), "fixed_test").speed == 1.0
        with pytest.raises(ConformanceError):
            check_wave_speed_estimator(fixed)
    finally:
        WAVE_SPEED_ESTIMATORS.unregister("fixed_test")


def test_ring_stop_and_go_wave_moves_upstream_consistently():
    r = simulate_ring("idm", 60, 1200.0, duration=1500, dt=0.2, perturbation=2.0, seed=1,
                      record_every=5)
    m = r.t > 600
    obs = SpeedObservations.from_arrays(np.repeat(r.t[m], r.v.shape[1]),
                                        np.mod(r.x[m], r.circumference).ravel(), r.v[m].ravel())
    f = adaptive_smoothing(obs, np.arange(650, 1450, 2.0), np.arange(0, 1200, 50.0), sigma=25,
                           tau=2)
    c = wave_speed(f, max_distance=200)
    assert -25 / 3.6 < c.speed < -5 / 3.6 and c.correlation > 0.9
    assert wave_speed(f, "shear", max_distance=200).speed == pytest.approx(c.speed, rel=0.05)
    o = oscillations(f.t, f.series(600.0))
    assert o.period == pytest.approx(r.circumference / abs(c.speed), rel=0.1)


# ------------------------------------------------------------------ Newell shifts
def test_newell_shift_exact():
    t = np.arange(0, 60, 0.1)
    xl = 5 * t + 3 * np.sin(t / 5)
    xf = np.interp(t - 1.3, t, xl) - 7.0
    r = newell_shift(t[20:], xl[20:], xf[20:])
    assert r.tau == pytest.approx(1.3, abs=1e-9) and r.delta == pytest.approx(7.0, abs=1e-6)
    assert r.wave_speed == pytest.approx(-7.0 / 1.3) and r.rmse < 1e-9
    with pytest.raises(ValueError):
        newell_shift([0, 1], [0, 1], [0, 1])


def _pairs_from_platoon(p, leader_uid=0):
    n = p.gap.shape[1]
    rows = {k: [] for k in ("follower", "leader", "t", "gap", "v_f", "v_l", "episode")}
    for i in range(n):
        rows["follower"].append(np.full(p.t.size, i + 1))
        rows["leader"].append(np.full(p.t.size, i if i else leader_uid))
        rows["t"].append(p.t)
        rows["gap"].append(p.gap[:, i])
        rows["v_f"].append(p.v[:, i + 1])
        rows["v_l"].append(p.v[:, i])
        rows["episode"].append(np.full(p.t.size, i))
    c = {k: np.concatenate(v) for k, v in rows.items()}
    z = np.zeros(c["t"].size)
    zi = np.zeros(c["t"].size, np.int64)
    return FollowingPairs(c["follower"].astype(np.int64), c["leader"].astype(np.int64), c["t"],
                          c["gap"], z, c["v_f"], c["v_l"], z, z, c["episode"].astype(np.int64),
                          zi, zi)


def test_newell_shifts_recover_platoon_parameters():
    t = np.arange(0, 120, 0.1)
    v = 8 + 4 * np.cos(2 * np.pi * t / 40)
    x = 8 * t + 4 * 40 / (2 * np.pi) * np.sin(2 * np.pi * t / 40)
    p = simulate_platoon("newell", LeaderInput(t, x, v), 3,
                         params={"tau": 1.2, "delta": 2.5, "v_free": 30.0}, length=5.0)
    pairs = _pairs_from_platoon(p)
    lengths = {0: 5.0, 1: 5.0, 2: 5.0}
    r = newell_shifts(pairs, lengths=lengths, tau_max=3.0)
    assert len(r) == 3
    np.testing.assert_allclose(r.tau, 1.2, atol=0.11)
    np.testing.assert_allclose(r.delta, 7.5, atol=0.4)
    d = r.describe()
    assert d["wave_speed_harmonic_mean"] == pytest.approx(-7.5 / 1.2, rel=0.08)
    json.dumps(d)
    nolen = newell_shifts(pairs, tau_max=3.0)
    assert np.isnan(nolen.wave_speed).all()
    assert len(newell_shifts(pairs, max_speed=5.0)) == 0
    assert len(newell_shifts(pairs, min_duration=500.0)) == 0


# ------------------------------------------------------------------ oscillations
def test_oscillations_period_cycles_and_amplitude():
    t = np.arange(0, 1200, 1.0)
    v = 15 - 5 * np.cos(2 * np.pi * t / 120) + 0.01 * t
    o = oscillations(t, v)
    assert o.period == pytest.approx(120, rel=0.01)
    np.testing.assert_allclose(o.periods, 120, atol=1.0)
    np.testing.assert_allclose(o.amplitudes, 5, atol=0.4)
    assert o.trough_times.size == o.periods.size + 1
    json.dumps(o.describe())
    flat = oscillations(t, np.full(t.size, 3.0), band=0.1)
    assert flat.trough_times.size == 0
    with pytest.raises(ValueError):
        oscillations(t, v, detrend="cubic")
    with pytest.raises(ValueError):
        oscillations(t[[0, 1, 3]], v[:3])


# ------------------------------------------------------------------ breakdowns, capacity
def series():
    t = np.arange(0, 7200, 300.0)
    q = np.full(t.size, 0.50)
    v = np.full(t.size, 30.0)
    q[8:10] = 0.55
    v[10:16] = 8.0
    q[10:16] = 0.48
    q[3] = 0.53
    v[4] = 15.0  # short dip
    return t, q, v


def test_breakdowns_events_drop_and_classes():
    b = breakdowns(*series())
    assert len(b) == 1 and b.start[0] == 3000 and b.end[0] == 4800
    assert b.flow_before[0] == pytest.approx((0.5 + 0.55 + 0.55) / 3)
    assert b.flow_max_before[0] == 0.55 and b.discharge_flow[0] == pytest.approx(0.48)
    assert b.capacity_drop[0] == pytest.approx(1 - 0.48 / ((0.5 + 0.55 + 0.55) / 3))
    assert "".join(b.state) == "FFFFCFFFFBCCCCCCFFFFFFFF"
    q, cap = b.classification()
    assert q.size == 17 and cap.sum() == 1
    json.dumps(b.describe())
    assert len(breakdowns(*series(), min_intervals=7)) == 0


def test_breakdown_until_end_and_validation():
    t, q, v = series()
    v[18:] = 5.0
    b = breakdowns(t, q, v)
    assert len(b) == 2 and math.isnan(b.end[1])
    with pytest.raises(ValueError):
        breakdowns(t, q[:-1], v)


def test_product_limit_hand_example():
    q = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    cap = np.array([0, 0, 1, 0, 0, 1, 1], bool)
    sc = stochastic_capacity(q, cap, distribution=None)
    np.testing.assert_allclose(sc.values, [3, 6, 7])
    np.testing.assert_allclose(sc.survival, [4 / 5, 4 / 5 * 1 / 2, 0])
    assert sc.median == 6.0
    np.testing.assert_allclose(sc.cdf([2.9, 3.0, 6.5, 8.0]), [0, 0.2, 0.6, 1.0])
    with pytest.raises(ValueError):
        sc.cdf(3.0, parametric=True)
    with pytest.raises(ValueError):
        stochastic_capacity(q, np.zeros(7, bool))


@pytest.mark.parametrize("dist", ["weibull", "normal"])
def test_censored_ml_recovers_capacity(dist):
    rng = np.random.default_rng(1)
    cap = 2000 * rng.weibull(12, 4000) / 3600
    dem = rng.uniform(1000, 2200, 4000) / 3600
    sc = stochastic_capacity(np.minimum(cap, dem), cap <= dem, distribution=dist)
    med_true = 2000 / 3600 * math.log(2) ** (1 / 12)
    assert sc.median == pytest.approx(med_true, rel=0.02)
    if dist == "weibull":
        assert sc.params["shape"] == pytest.approx(12, rel=0.1)
        assert sc.params["scale"] == pytest.approx(2000 / 3600, rel=0.01)
    assert float(sc.cdf(med_true, parametric=True)) == pytest.approx(0.5, abs=0.05)
    json.dumps(sc.describe())


# ------------------------------------------------------------------ hysteresis
def test_hysteresis_loop_area_orientation_and_branches():
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    v, s = 10 + 5 * np.cos(th), 20 + 4 * np.sin(th)
    h = hysteresis_loop(v, s)
    assert h.area == pytest.approx(math.pi * 20, rel=1e-3) and h.orientation == "counterclockwise"
    assert h.mean_difference < 0 and h.v_min == pytest.approx(5.0, abs=1e-3)
    hc = hysteresis_loop(v, 40 - s)
    assert hc.orientation == "clockwise" and hc.mean_difference > 0
    with pytest.raises(ValueError):
        hysteresis_loop([1, 2], [1, 2])


def test_hysteresis_loops_from_pairs():
    t = np.arange(0, 60, 0.5)
    v = 10 - 6 * np.sin(np.pi * t / 60)
    g = 5 + 1.5 * v + np.where(t > 30, 2.0, 0.0)
    z = np.zeros(t.size)
    zi = np.zeros(t.size, np.int64)
    pairs = FollowingPairs(np.full(t.size, 2, np.int64), np.full(t.size, 1, np.int64), t, g, z,
                           v, v, z, z, zi, zi, zi)
    r = hysteresis_loops(pairs)
    assert len(r) == 1 and r.loops[0].mean_difference == pytest.approx(2.0, abs=0.3)
    assert r.loops[0].orientation == "clockwise"
    assert len(hysteresis_loops(pairs, min_drop=7.0)) == 0
    json.dumps(r.describe())
