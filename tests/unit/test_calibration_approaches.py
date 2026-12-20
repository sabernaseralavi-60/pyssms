import json

import numpy as np
import pytest

from trajflow.behavior.car_following import (
    IDM,
    EpisodeData,
    Krauss,
    LeaderInput,
    Newell,
    simulate_platoon,
)
from trajflow.behavior.car_following.human import HumanDriver
from trajflow.behavior.car_following.library import VanAerde
from trajflow.fitting import (
    APPROACHES,
    PlatoonData,
    calibrate,
    compare_settings,
    data_step,
    evaluate,
    fit_likelihood,
    measurement_error,
    next_speeds,
    one_step,
    platoon_data,
    recovery_study,
    supports_local,
    transition_logpdf,
    transition_nll,
)
from trajflow.following import FollowingPairs

TRUTH = {"T": 1.5, "a": 1.2}


def _leader(dt=0.1, dur=60.0):
    t = np.arange(0, dur, dt)
    vl = 15 + 5 * np.sin(t / 6)
    x = 30 + np.r_[0, np.cumsum(0.5 * (vl[1:] + vl[:-1]) * dt)]
    return LeaderInput(t, x, vl)


def _episode(model=None, params=TRUTH, lead=None, k=0):
    lead = lead or _leader()
    sim = (model or IDM()).simulate(lead, 0.0, 15.0, params)
    return EpisodeData(k, k + 1, lead, sim.x, sim.v, sim.gap, sim.a)


def test_approaches_listed():
    assert APPROACHES == ("global", "local", "platoon")


def test_next_speeds_acceleration_model():
    m = IDM()
    s, v, vl = np.array([20.0, 5.0]), np.array([15.0, 10.0]), np.array([14.0, 8.0])
    exp = np.maximum(0, v + m.acceleration(s, v, vl, TRUTH) * 0.1)
    assert np.allclose(next_speeds(m, s, v, vl, 0.1, TRUTH), exp)


def test_one_step_comparison_alignment():
    ep = _episode()
    c = one_step(IDM(), ep, TRUTH)
    assert np.isnan(c.observed["gap"]).all() and c.n_valid("gap") == 0
    assert c.n_valid("speed") == ep.v.size - 1
    # with the true model the one-step prediction matches the ballistic simulation exactly
    assert np.allclose(c.simulated["speed"][:-1], ep.v[1:], atol=1e-9)
    assert np.allclose(c.observed["acceleration"][:-1], np.diff(ep.v) / ep.dt)


def test_local_refuses_map_without_next_speed():
    assert not supports_local(Newell()) and supports_local(Krauss()) and supports_local(IDM())
    ep = _episode()
    with pytest.raises(ValueError, match="local"):
        calibrate(Newell(), [ep], budget=5, approach="local")


def test_vanaerde_next_speed_matches_its_map():
    m = VanAerde()
    ep = _episode()
    sim = m.simulate(ep.leader, 0.0, 15.0)
    ns = next_speeds(m, ep.leader.x_rear[:-1] - sim.x[:-1], sim.v[:-1], ep.leader.v[:-1],
                     ep.dt, m.defaults())  # fmt: skip
    assert np.allclose(ns, sim.v[1:])


def test_krauss_next_speed_is_expected_value():
    m = Krauss()
    p = m.check({"eps": 0.8})
    gap, v, vl, dt = np.array([30.0, 3.0]), np.array([10.0, 0.05]), np.array([10.0, 0.0]), 0.5
    u = m._v_des(gap, v, vl, dt, p)
    eta = np.random.default_rng(0).random((200000, 1))
    mc = np.maximum(0, u - p["eps"] * p["a"] * dt * eta).mean(axis=0)
    assert np.allclose(m.next_speed(gap, v, vl, dt, p), mc, atol=3e-3)
    assert u[1] < p["eps"] * p["a"] * dt  # the clipped branch is exercised


@pytest.mark.parametrize("state", [(30.0, 10.0, 10.0), (3.0, 0.05, 0.0), (2.0, 0.0, 0.0)])
def test_krauss_transition_density_integrates_to_one(state):
    m = Krauss()
    y = np.linspace(-2, 15, 40001)
    g, v, vl = (np.full(y.size, x) for x in state)
    dens = np.exp(m.transition_logpdf(y, g, v, vl, 0.5, 0.05, {"eps": 0.8}))
    assert np.trapezoid(dens, y) == pytest.approx(1.0, abs=2e-3)


def test_global_local_platoon_recover_truth():
    ep = _episode()
    for ap in ("global", "local"):
        r = calibrate(IDM(), [ep], budget=300, free=["T", "a"], init="defaults", approach=ap)
        assert r.best.best_params["T"] == pytest.approx(1.5, abs=0.01)
        assert r.best.best_params["a"] == pytest.approx(1.2, abs=0.02)
        assert r.config["approach"] == ap
    pl = simulate_platoon(IDM(), _leader(), 4, params=TRUTH, gaps=[20, 22, 25, 21], speeds=15)
    pdat = PlatoonData.from_platoon(pl, episode=7)
    r = calibrate(IDM(), [pdat], budget=300, free=["T", "a"], init="defaults",
                  approach="platoon")  # fmt: skip
    assert r.best.best_params["T"] == pytest.approx(1.5, abs=0.01)
    assert r.data["n_followers"] == [4] and r.data["episodes"] == [7]
    json.dumps(r.record())
    ev = evaluate(IDM(), [pdat], TRUTH, approach="platoon")
    assert ev["rmse_gap"] == pytest.approx(0, abs=1e-6) and ev["n_episodes"] == 4
    loc = evaluate(IDM(), [ep], TRUTH, measures=("speed",), approach="local")
    assert loc["rmse_speed"] == pytest.approx(0, abs=1e-9)


def test_compare_settings_reports_approach():
    ep = _episode()
    a = calibrate(IDM(), [ep], budget=10, free=["T"], init="defaults")
    b = calibrate(IDM(), [ep], budget=10, free=["T"], init="defaults", approach="local")
    assert "approach" in compare_settings(a, b)


def test_data_step_checks():
    ep = _episode()
    pdat = PlatoonData.from_platoon(simulate_platoon(IDM(), _leader(), 2, params=TRUTH))
    with pytest.raises(ValueError, match="platoon"):
        data_step([pdat])
    with pytest.raises(ValueError, match="PlatoonData"):
        data_step([ep], "platoon")
    other = PlatoonData.from_platoon(simulate_platoon(IDM(), _leader(dt=0.2), 2, params=TRUTH))
    with pytest.raises(ValueError, match="time steps"):
        data_step([pdat, other], "platoon")
    with pytest.raises(ValueError, match="approach"):
        data_step([ep], "nope")


def _pairs_from_platoon(pl, drop=None):
    rows = {k: [] for k in ("follower", "leader", "t", "gap", "v_f", "v_l", "a_f")}
    for i in range(pl.gap.shape[1]):
        keep = np.ones(pl.t.size, bool)
        if drop is not None and i == 1:
            keep[drop] = False
        rows["follower"].append(np.full(keep.sum(), i + 1))
        rows["leader"].append(np.full(keep.sum(), i))
        rows["t"].append(pl.t[keep])
        rows["gap"].append(pl.gap[keep, i])
        rows["v_f"].append(pl.v[keep, i + 1])
        rows["v_l"].append(pl.v[keep, i])
        rows["a_f"].append(pl.a[keep, i])
    c = {k: np.concatenate(v) for k, v in rows.items()}
    n = c["t"].size
    z = np.zeros(n)
    return FollowingPairs(c["follower"].astype(np.int64), c["leader"].astype(np.int64), c["t"],
                          c["gap"], z, c["v_f"], c["v_l"], c["a_f"], z.copy(),
                          np.zeros(n, np.int64), np.zeros(n, np.int64),
                          np.zeros(n, np.int64))  # fmt: skip


def test_platoon_data_from_pairs_matches_simulation():
    pl = simulate_platoon(IDM(), _leader(), 3, params=TRUTH, gaps=[20, 22, 25], speeds=15,
                          length=[4.5, 5.0, 4.0])  # fmt: skip
    pdat = platoon_data(_pairs_from_platoon(pl), [0, 1, 2, 3], [4.5, 5.0, 4.0])
    assert np.allclose(pdat.gap, pl.gap) and np.allclose(pdat.v, pl.v[:, 1:])
    assert np.allclose(pdat.leader.v, pl.v[:, 0])
    r = calibrate(IDM(), [pdat], budget=200, free=["T"], fixed={"a": 1.2}, init="defaults",
                  approach="platoon")  # fmt: skip
    assert r.best.best_params["T"] == pytest.approx(1.5, abs=0.01)
    # a missing sample of one link: the longest common run is used
    cut = platoon_data(_pairs_from_platoon(pl, drop=200), [0, 1, 2, 3], [4.5, 5.0, 4.0])
    assert cut.leader.t.size == pl.t.size - 201
    with pytest.raises(ValueError, match="no observations"):
        platoon_data(_pairs_from_platoon(pl), [0, 2], [4.0])


def test_transition_nll_gaussian_formula():
    ep = _episode()
    rng = np.random.default_rng(0)
    noisy = EpisodeData(0, 1, ep.leader, ep.x, ep.v + 0.03 * rng.standard_normal(ep.v.size),
                        ep.gap, ep.a)  # fmt: skip
    c = one_step(IDM(), noisy, TRUTH)
    e = c.error("speed")
    exp = -np.sum(-0.5 * (e / 0.05) ** 2 - np.log(0.05) - 0.5 * np.log(2 * np.pi))
    assert transition_nll(IDM(), [noisy], TRUTH, 0.05) == pytest.approx(exp)
    with pytest.raises(ValueError, match="sigma"):
        transition_logpdf(IDM(), [noisy], TRUTH, 0.0)
    with pytest.raises(ValueError, match="transition"):
        transition_logpdf(Newell(), [noisy], None, 0.1)


def test_fit_likelihood_gaussian_and_krauss():
    lead = _leader()
    sim = IDM().simulate(lead, 0.0, 15.0, TRUTH)
    rng = np.random.default_rng(1)
    v_obs = sim.v + np.r_[0.0, 0.02 * rng.standard_normal(sim.v.size - 1)]
    ep = EpisodeData(0, 1, lead, sim.x, v_obs, sim.gap, sim.a)
    f = fit_likelihood(IDM(), [ep], free=["T"], starts=2)
    assert f.free == ("T", "sigma") and f.k == 2 and f.n == sim.v.size - 1
    assert f.aic == pytest.approx(2 * f.nll + 4) and f.bic == pytest.approx(
        2 * f.nll + 2 * np.log(f.n))
    assert f.estimates["sigma"] > 0.02  # the speed errors enter both sides of the step
    json.dumps(f.as_dict())
    kr = Krauss(seed=3).simulate(lead, 0, 15, {"eps": 0.6, "tau": 1.2})
    ke = EpisodeData(0, 1, lead, kr.x, kr.v + 0.05 * rng.standard_normal(kr.v.size), kr.gap,
                     kr.a)  # fmt: skip
    fk = fit_likelihood(Krauss(), [ke], free=["eps", "tau"], starts=3)
    assert fk.hessian_ok
    for name, tv in (("eps", 0.6), ("tau", 1.2)):
        assert abs(fk.estimates[name] - tv) < 4 * fk.se[name]
    assert fk.estimates["sigma"] == pytest.approx(0.05, rel=0.3)
    fixed = fit_likelihood(Krauss(), [ke], free=["tau"], fixed={"eps": 0.6}, sigma=0.05, starts=1)
    assert fixed.free == ("tau",) and fixed.sigma == 0.05
    with pytest.raises(ValueError, match="both free and fixed"):
        fit_likelihood(Krauss(), [ke], free=["tau"], fixed={"tau": 1.0})


def test_measurement_error_and_recovery():
    ep = _episode()
    m0 = measurement_error(ep, 0.0)
    assert np.allclose(m0.gap, ep.gap) and np.allclose(m0.v[1:-1], ep.v[1:-1], atol=0.05)
    m1 = measurement_error(ep, 0.2, seed=4)
    assert np.allclose(m1.gap, m1.leader.x_rear - m1.x)
    assert np.array_equal(m1.v, measurement_error(ep, 0.2, seed=4).v)
    assert np.std(measurement_error(ep, 0.2, 4, smooth=9).v - ep.v) < np.std(m1.v - ep.v)
    with pytest.raises(ValueError, match="smooth"):
        measurement_error(ep, 0.1, smooth=2)
    rec = recovery_study(IDM(), [ep], TRUTH, ["T", "a"], sigmas=(0.0, 0.1),
                         approaches=("global", "local"), n_rep=2, budget=150)  # fmt: skip
    assert len(rec.rows) == 2 * 2 * 2
    summ = {(r["approach"], r["sigma_x"], r["param"]): r for r in rec.summary()}
    assert abs(summ[("global", 0.0, "T")]["bias"]) < 0.02
    # noise hurts the local approach (speeds from differenced positions) more than the global one
    assert summ[("local", 0.1, "a")]["rmse"] > summ[("global", 0.1, "a")]["rmse"]
    json.dumps({"rows": rec.rows, "summary": rec.summary(), "settings": rec.settings})


def test_recovery_with_driver_errors_and_ml():
    ep = _episode()
    hum = HumanDriver(V_s=0.1, sigma_r=0.01)
    rec = recovery_study(IDM(), [ep], TRUTH, ["T"], approaches=("global", "ml"), n_rep=2,
                         budget=60, human=hum)  # fmt: skip
    assert rec.settings["human"]["V_s"] == 0.1 and len(rec.rows) == 4
    a = recovery_study(IDM(), [ep], TRUTH, ["T"], approaches=("global",), n_rep=1, budget=30,
                       human=hum, seed=5)  # fmt: skip
    b = recovery_study(IDM(), [ep], TRUTH, ["T"], approaches=("global",), n_rep=1, budget=30,
                       human=hum, seed=5)  # fmt: skip
    assert a.rows == b.rows
    kr = recovery_study(Krauss(seed=1), [ep], {"eps": 0.5, "tau": 1.2}, ["tau"],
                        approaches=("ml",), n_rep=2)  # fmt: skip
    vals = [r["value"] for r in kr.rows]
    assert vals[0] != vals[1]  # a fresh dawdling seed per replication
    with pytest.raises(ValueError, match="approaches"):
        recovery_study(IDM(), [ep], TRUTH, ["T"], approaches=("platoon",))
