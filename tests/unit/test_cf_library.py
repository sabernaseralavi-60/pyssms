import numpy as np
import pytest

import trajflow.behavior.car_following as cf
from trajflow.behavior.car_following.base import LeaderInput
from trajflow.behavior.car_following.models import OVM
from trajflow.testing import check_car_following_model

NEW = ["fvdm", "ghr", "iidm", "acc", "krauss"]


def _leader(v=15.0, duration=60.0, dt=0.1, x0=40.0):
    t = np.arange(0.0, duration + dt / 2, dt)
    return LeaderInput(t, x0 + v * t, np.full(t.size, v))


@pytest.mark.parametrize("name", NEW)
def test_conformance_and_registry(name):
    assert cf.MODELS[name] is type(cf.get_model(name))
    check_car_following_model(cf.MODELS[name])


@pytest.mark.parametrize("name", ["fvdm", "iidm", "acc", "krauss"])
def test_equilibrium_consistent(name):
    vd = cf.desired_speed(name)
    v = np.linspace(0.05, 0.95, 9) * vd
    s = cf.equilibrium_gap(name, v)
    assert np.isfinite(s).all()
    assert np.allclose(cf.equilibrium_speed(name, s), v, rtol=1e-7, atol=1e-7)
    if cf.has_acceleration(name):
        assert np.abs(cf.get_model(name).acceleration(s, v, v)).max() < 1e-7


def test_fvdm_reduces_to_ovm_and_matches_jiang_criterion():
    g, v, vl = np.linspace(3, 60, 7), np.linspace(0, 30, 7), np.linspace(30, 0, 7)
    p = {"v0": 30.0, "tau": 0.8, "delta_s": 10.0, "beta": 1.2}
    assert np.allclose(cf.FVDM().acceleration(g, v, vl, {**p, "lam": 0.0}),
                       OVM().acceleration(g, v, vl, p))  # fmt: skip
    for lam in (0.0, 0.3, 1.0):
        q = {**p, "lam": lam}
        for speed in (5.0, 15.0, 25.0):
            s = float(cf.equilibrium_gap("fvdm", speed, q))
            h = 1e-5
            dv = (OVM().optimal_velocity(s + h, p) - OVM().optimal_velocity(s - h, p)) / (2 * h)
            ls = cf.linear_stability("fvdm", speed, q)
            assert ls.long_wave >= 0 if dv <= 1 / (2 * q["tau"]) + lam else ls.long_wave < 0


def test_iidm_closed_form_and_free_road():
    m = cf.IIDM()
    p = m.check(None)
    v = np.linspace(0.0, 0.99 * p["v0"], 15)

    class Numeric(cf.IIDM):
        name = "IIDM-numeric"
        equilibrium_gap = None
        equilibrium_speed = None

    assert np.allclose(cf.equilibrium_gap(Numeric(), v), p["s0"] + v * p["T"], atol=1e-9)
    # below v0 and z < 1: never decelerates; above v0 on a free road: decelerates
    big = np.full(5, 500.0)
    assert (m.acceleration(big, np.linspace(0, p["v0"], 5), np.linspace(0, p["v0"], 5)) >= 0).all()
    assert (m.acceleration(big, np.full(5, 40.0), np.full(5, 40.0)) < 0).all()
    # z >= 1 below v0: same as the IDM's interaction term
    s, vv = np.array([5.0]), np.array([20.0])
    z = (p["s0"] + vv * p["T"]) / s
    assert m.acceleration(s, vv, vv) == pytest.approx(p["a"] * (1 - z * z))


def test_acc_coolness_zero_is_idm_and_cah_softens_braking():
    g, v, vl = np.linspace(3, 60, 9), np.linspace(0, 30, 9), np.linspace(30, 0, 9)
    assert np.allclose(cf.ACC().acceleration(g, v, vl, {"c": 0.0}), cf.IDM().acceleration(g, v, vl))
    # cut-in: small gap, equal speeds -> IDM brakes hard, ACC much less (CAH = 0)
    a_idm = float(cf.IDM().acceleration(8.0, 25.0, 25.0))
    a_acc = float(cf.ACC().acceleration(8.0, 25.0, 25.0))
    assert a_idm < -5 and a_idm < a_acc < 0
    assert cf.equilibrium_gap("acc", 20.0) == pytest.approx(float(cf.IDM().equilibrium_gap(20.0)))


def test_ghr_special_cases_and_no_equilibrium():
    m = cf.GHR()
    p = {"c": 0.5, "m": 0.0, "l": 0.0, "a_max": 10.0, "b_max": 15.0}
    assert float(m.acceleration(30.0, 10.0, 12.0, p)) == pytest.approx(1.0)
    q = {"c": 20.0, "m": 1.0, "l": 2.0, "a_max": 10.0, "b_max": 15.0}
    assert float(m.acceleration(20.0, 10.0, 9.0, q)) == pytest.approx(20 * 10 * -1 / 400)
    assert float(m.acceleration(1.0, 30.0, 0.0, q)) == -15.0  # clipped
    with pytest.raises(ValueError, match="no unique equilibrium"):
        cf.equilibrium_gap("ghr", 10.0)
    with pytest.raises(ValueError):
        cf.fact_sheet("ghr")
    sim = m.simulate(_leader(15.0), 0.0, 12.0, p)
    assert sim.v[-1] == pytest.approx(15.0, abs=1e-3) and not sim.collided


def test_krauss_deterministic_part_and_seeds():
    p = {"eps": 0.0}
    sim = cf.Krauss().simulate(_leader(15.0, 200.0), 0.0, 15.0, p)
    q = cf.Krauss().check(p)
    assert sim.v[-1] == pytest.approx(15.0, abs=1e-6)
    assert sim.gap[-1] == pytest.approx(q["s0"] + 15.0 * q["tau"], abs=1e-3)
    a = cf.Krauss(seed=3).simulate(_leader(), 0.0, 15.0)
    b = cf.Krauss(seed=3).simulate(_leader(), 0.0, 15.0)
    c = cf.Krauss(seed=4).simulate(_leader(), 0.0, 15.0)
    assert np.array_equal(a.x, b.x) and not np.array_equal(a.x, c.x)
    det = cf.Krauss().simulate(_leader(), 0.0, 15.0, p)
    assert a.v.mean() < det.v.mean()  # dawdling slows down
    assert not any(cf.Krauss(seed=s).simulate(_leader(), 0.0, 15.0).collided for s in range(5))


@pytest.mark.parametrize("name", ["fvdm", "iidm", "acc", "krauss"])
def test_fact_sheets(name):
    fs = cf.fact_sheet(name)
    assert fs.desired_speed == pytest.approx(120 / 3.6, rel=1e-6)
    assert fs.capacity > 0 and np.isfinite(fs.time_gap)
    assert (fs.string_stable_speeds is None) == (name == "krauss")


def test_nagel_schreckenberg_deterministic_flow_and_conservation():
    for n_veh in (20, 40, 60, 120, 160):
        ca = cf.nagel_schreckenberg(200, n_veh, steps=200, p=0.0, warmup=600, seed=1)
        rho = n_veh / 200
        assert ca.flow * ca.dt == pytest.approx(min(rho * 5, 1 - rho), abs=1e-12)
    ca = cf.nagel_schreckenberg(300, 60, steps=400, p=0.3, seed=2)
    gaps = np.roll(ca.cells, -1, axis=1) - ca.cells
    gaps[:, -1] += 300
    assert (gaps >= 1).all()  # no two vehicles in one cell, order kept
    assert ((ca.speed_cells >= 0) & (ca.speed_cells <= 5)).all()
    assert np.array_equal(np.diff(ca.cells, axis=0), ca.speed_cells[1:])
    again = cf.nagel_schreckenberg(300, 60, steps=400, p=0.3, seed=2)
    assert np.array_equal(ca.cells, again.cells)
    tr = ca.to_trajectories()
    assert np.unique(tr.uid).size == 60 and ca.density == pytest.approx(60 / (300 * 7.5))
    for bad in ({"n_vehicles": 0}, {"p": 1.5}, {"placement": "x"}):
        kw = {"n_cells": 10, "n_vehicles": 3, "steps": 5, **bad}
        with pytest.raises(ValueError):
            cf.nagel_schreckenberg(**kw)


def test_nasch_randomisation_lowers_flow():
    det = cf.nagel_schreckenberg(400, 60, steps=500, p=0.0, warmup=500, seed=0)
    rnd = cf.nagel_schreckenberg(400, 60, steps=500, p=0.5, warmup=500, seed=0)
    assert rnd.flow < det.flow
