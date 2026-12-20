"""Van Aerde, nonlinear Newell, Wiedemann W-74/W-99 and the human-driver extensions."""

from __future__ import annotations

import numpy as np
import pytest

from trajflow.behavior.car_following import (
    IDM,
    MODELS,
    OVM,
    HumanDriver,
    LeaderInput,
    NewellNonlinear,
    VanAerde,
    Wiedemann74,
    Wiedemann99,
    equilibrium_gap,
    equilibrium_speed,
    hdm,
    simulate_platoon,
    simulate_ring,
)
from trajflow.behavior.car_following.human import _c_table, platoon_neighbours, ring_neighbours
from trajflow.testing import check_car_following_model

T = np.arange(0, 60, 0.1)


def _const(v: float, x0: float) -> LeaderInput:
    return LeaderInput(T, x0 + v * T, np.full(T.size, v))


def _braking() -> LeaderInput:
    v = np.where(T < 20, 25.0, np.maximum(25 - 5 * (T - 20), 5.0))
    x = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.1)] + 60
    return LeaderInput(T, x, v)


@pytest.mark.parametrize("cls", [VanAerde, NewellNonlinear, Wiedemann74, Wiedemann99])
def test_conformance_and_registry(cls: type) -> None:
    assert check_car_following_model(cls)["update"] == "map"
    assert MODELS[cls.name.lower()] is cls


def test_van_aerde_matches_fd_model() -> None:
    from trajflow.flow.fd import VanAerde as FD

    va = VanAerde()
    for p in (None, {"vf": 25.0, "rc": 0.6, "c3": 0.4, "s_jam": 1.0, "length": 4.0}):
        q = va.check(p)
        k = np.linspace(0.005, 0.95 / (q["s_jam"] + q["length"]), 25)
        np.testing.assert_allclose(equilibrium_speed(va, 1 / k - q["length"], q),
                                   FD().speed(k, va.fd_params(q)), atol=1e-7)  # fmt: skip
        kc, qc = va.capacity(q)
        assert FD().capacity(va.fd_params(q)) == pytest.approx((kc, qc))
        v = np.linspace(0, 0.99 * q["vf"], 30)
        np.testing.assert_allclose(equilibrium_speed(va, equilibrium_gap(va, v, q), q), v,
                                   atol=1e-7)  # fmt: skip
    assert float(equilibrium_speed(va, 1.0)) == 0.0
    assert np.isinf(equilibrium_gap(va, 30.0))


def test_van_aerde_acceleration_limit_and_steady_state() -> None:
    va = VanAerde()
    lead = _const(20.0, 200.0)
    sim = va.simulate(lead, 0.0, 0.0)
    assert np.diff(sim.v).max() <= 2.0 * 0.1 + 1e-12
    ge = float(equilibrium_gap(va, 20.0))
    s2 = va.simulate(lead, 200.0 - ge, 20.0)
    assert np.ptp(s2.v) < 1e-9 and np.ptp(s2.gap) < 1e-9


def test_newell_nonlinear_equilibrium_and_delay() -> None:
    nn = NewellNonlinear()
    v = np.linspace(0, 29, 20)
    np.testing.assert_allclose(nn.equilibrium_speed(nn.equilibrium_gap(v)), v, atol=1e-9)
    ge = float(nn.equilibrium_gap(15.0))
    s1 = nn.simulate(_const(15.0, 300.0), 300.0 - ge, 15.0)
    assert np.ptp(s1.v) < 1e-9
    # a leader that stops at t = 10 s: the follower's speed is V of the gap T = 2 s earlier
    vl = np.where(T < 10, 15.0, 0.0)
    xl = 300 + np.cumsum(np.r_[0.0, vl[:-1] * 0.1])
    lead = LeaderInput(T, xl, vl)
    s2 = nn.simulate(lead, 300.0 - ge, 15.0, {"T": 2.0})
    k = 400
    assert s2.v[k] == pytest.approx(float(nn.equilibrium_speed(s2.gap[k - 20], {"T": 2.0})))


def test_wiedemann_boundaries() -> None:
    w = Wiedemann74()
    b = w.boundaries(30.0, 20.0, 16.0)
    ax, abx = 3.5, 3.5 + 4.0 * 4.0
    assert b["s_ABX"] == pytest.approx(abx)
    assert b["s_SDX"] == pytest.approx(ax + 2.5 * (abx - ax))
    assert b["dv_SDV"] == pytest.approx((26.5 / 40) ** 2)
    assert b["dv_OPDV"] == pytest.approx(-((26.5 / 48) ** 2))
    w9 = Wiedemann99()
    b9 = w9.boundaries(30.0, 20.0, 16.0)
    abx9 = 1.5 + 0.9 * 16
    assert b9["s_SDX"] == pytest.approx(abx9 + 10)
    assert b9["dv_SDV"] == pytest.approx((30 - abx9 - 10) / 8 + 1.5)
    assert b9["dv_OPDV"] == pytest.approx(-0.0012 * 900 - 0.6)
    assert list(w.classify([100, 30, 10, 2], [20, 20, 20, 20], [20, 25, 15, 10])) == [
        "free", "free", "braking", "collision"]  # fmt: skip
    with pytest.raises(ValueError):
        equilibrium_gap(w, 10.0)


@pytest.mark.parametrize("cls", [Wiedemann74, Wiedemann99])
def test_wiedemann_approach_and_action_points(cls: type) -> None:
    w = cls()
    lead = _const(15.0, 300.0)
    sim = w.simulate(lead, 0.0, 27.0)
    reg = w.regimes(sim, lead)
    assert not sim.collided
    assert {"free", "approaching", "following"} <= set(reg)
    b0 = sim.params["b0" if cls is Wiedemann74 else "CC7"]
    foll = reg[:-1] == "following"
    assert np.all(np.isin(np.round(sim.a[:-1][foll], 12), [b0, -b0]))
    # the follower settles to oscillations around the leader's speed, inside the boundaries
    tail = sim.v[-150:]
    assert abs(tail.mean() - 15.0) < 1.0 and np.ptp(tail) < 3.0


def test_c_factor_idm_and_fd_invariance() -> None:
    m = IDM()
    tab = _c_table(m, m.check(), 5, np.linspace(0, 30, 9)[1:-1])
    want = [1 / sum(1 / j**2 for j in range(1, k + 1)) for k in range(1, 6)]
    np.testing.assert_allclose(tab, np.repeat(np.array(want)[:, None], 7, 1), atol=1e-6)
    for model in ("idm", OVM()):  # equilibrium kept with multi-anticipation, also for the OVM
        r = simulate_ring(model, 20, 20 * 30.0, duration=30, human=HumanDriver(4, False))
        assert np.ptp(r.v) < 1e-4  # c(v) is interpolated on a speed grid


def test_neighbours() -> None:
    s, vl, av = platoon_neighbours(100.0, 20.0, np.array([90.0, 75.0, 60.0]),
                                   np.array([19.0, 18.0, 17.0]), np.array([5.0, 4.0, 6.0]), 2)
    np.testing.assert_allclose(s[:, 0], [10.0, 10.0, 11.0])
    np.testing.assert_allclose(s[1:, 1], [20.0, 21.0])
    assert av.tolist() == [[True, False], [True, True], [True, True]]
    np.testing.assert_allclose(vl[2], [18.0, 19.0])
    s2, v2, _ = ring_neighbours(np.array([1.0, 2.0, 3.0]), np.array([10.0, 11.0, 12.0]), 2)
    np.testing.assert_allclose(s2, [[1, 4], [2, 3], [3, 5]])
    np.testing.assert_allclose(v2, [[12, 11], [10, 12], [11, 10]])


def test_human_plain_limit_and_extensions() -> None:
    lead = _braking()
    a = simulate_platoon("idm", lead, 5, reaction_time=0.5)
    b = simulate_platoon("idm", lead, 5, reaction_time=0.5, human=HumanDriver(1, False))
    np.testing.assert_array_equal(a.x, b.x)
    c = simulate_platoon("idm", lead, 5, reaction_time=0.5, human=HumanDriver(1, True))
    assert np.abs(c.x - a.x).max() > 1e-3
    e1 = simulate_platoon("idm", lead, 5, human=HumanDriver(1, V_s=0.1, sigma_r=0.01), seed=3)
    e2 = simulate_platoon("idm", lead, 5, human=HumanDriver(1, V_s=0.1, sigma_r=0.01), seed=3)
    e3 = simulate_platoon("idm", lead, 5, human=HumanDriver(1, V_s=0.1, sigma_r=0.01), seed=4)
    np.testing.assert_array_equal(e1.x, e2.x)
    assert np.abs(e1.x - e3.x).max() > 1e-3


def test_hdm_platoon_and_multi_anticipation_damps_braking() -> None:
    lead = _braking()
    h = simulate_platoon("idm", lead, 10, **hdm(), seed=1)
    assert not h.collided.any()
    assert h.settings["human"]["n_a"] == 5 and h.settings["reaction_time"] == 0.6
    one = simulate_platoon("idm", lead, 10, reaction_time=0.6, human=HumanDriver(1))
    five = simulate_platoon("idm", lead, 10, reaction_time=0.6, human=HumanDriver(5))
    assert five.a[:, -1].min() > one.a[:, -1].min()


def test_human_refusals() -> None:
    with pytest.raises(ValueError):
        HumanDriver(0)
    with pytest.raises(ValueError):
        HumanDriver(1, V_s=-0.1)
    with pytest.raises(ValueError):
        simulate_ring("idm", 4, 100.0, duration=1, human=HumanDriver(4))
    with pytest.raises(TypeError):
        simulate_platoon("idm", _braking(), 2, human={"n_a": 2})
