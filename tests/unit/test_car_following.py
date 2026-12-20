"""Car-following models: schema, known analytic properties, simulation behaviour, episodes."""

import numpy as np
import pytest

from trajflow.behavior.car_following import (
    IDM,
    MODELS,
    OVM,
    Gipps,
    LeaderInput,
    Newell,
    episode_data,
    get_model,
)
from trajflow.following import following_pairs
from trajflow.trajectories import from_arrays


def _const_leader(x0=50.0, v=20.0, dur=60.0, dt=0.1):
    t = np.arange(0, dur + dt / 2, dt)
    return LeaderInput(t, x0 + v * t, np.full(t.size, v))


def _braking_leader(x0=40.0, v0=25.0, dec=3.0, dur=30.0, dt=0.04, t_brake=2.0):
    t = np.arange(0, dur + dt / 2, dt)
    tb = np.clip(t - t_brake, 0, None)
    v = np.maximum(v0 - dec * tb, 0.0)
    t_stop = v0 / dec
    s = np.where(tb < t_stop, v0 * tb - 0.5 * dec * tb**2, 0.5 * v0 * t_stop)
    x = x0 + v0 * np.minimum(t, t_brake) + s
    return LeaderInput(t, x, v)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_schema_is_complete_and_checked(name):
    m = get_model(name)
    assert m.name and m.reference and m.update in ("acceleration", "map")
    for p in m.params:
        assert p.unit and p.description and p.lower <= p.default <= p.upper
    assert m.check() == m.defaults()
    first = m.params[0]
    with pytest.raises(ValueError, match="outside"):
        m.check({first.name: first.upper + 1})
    with pytest.raises(ValueError, match="outside"):
        m.check({first.name: float("nan")})
    with pytest.raises(KeyError, match="unknown parameters"):
        m.check({"nope": 1.0})
    d = m.describe()
    assert [p["name"] for p in d["params"]] == list(m.param_names())
    assert set(m.bounds()) == set(m.param_names())


def test_get_model_and_leader_input_errors():
    assert isinstance(get_model("IDM"), IDM)
    with pytest.raises(KeyError, match="unknown car-following model"):
        get_model("wiedemann-99-not-built-in")
    with pytest.raises(ValueError, match="regular"):
        LeaderInput([0, 0.1, 0.3], [0, 1, 2], [1, 1, 1])
    with pytest.raises(ValueError, match="same length"):
        LeaderInput([0, 0.1], [0, 1, 2], [1, 1])
    with pytest.raises(ValueError, match="NaN"):
        LeaderInput([0, 0.1], [0, np.nan], [1, 1])
    lead = _const_leader()
    x, v = lead.at([-1.0, 0.05, 100.0])
    np.testing.assert_allclose(x, [30.0, 51.0, 2050.0])
    np.testing.assert_allclose(v, 20.0)
    with pytest.raises(ValueError, match="scheme"):
        IDM().simulate(lead, 0, 20, scheme="rk4")
    with pytest.raises(ValueError, match="v0"):
        Newell().simulate(lead, 0, -1)


def test_idm_analytic_properties():
    m = IDM()
    p = m.defaults()
    assert m.acceleration(1e9, 0.0, 0.0) == pytest.approx(p["a"])
    assert m.acceleration(1e9, p["v0"], p["v0"]) == pytest.approx(0.0, abs=1e-9)
    v = np.array([5.0, 15.0, 25.0])
    np.testing.assert_allclose(m.acceleration(m.equilibrium_gap(v), v, v), 0.0, atol=1e-12)
    assert m.acceleration(20.0, 20.0, 10.0) < m.acceleration(20.0, 20.0, 20.0)  # closing in


def test_ovm_optimal_velocity():
    m = OVM()
    p = m.defaults()
    assert m.optimal_velocity(0.0) == pytest.approx(0.0, abs=1e-12)
    assert m.optimal_velocity(1e6) == pytest.approx(p["v0"])
    s = np.linspace(0, 60, 50)
    assert np.all(np.diff(m.optimal_velocity(s)) > 0)
    np.testing.assert_allclose(m.acceleration(s, m.optimal_velocity(s), 0.0), 0.0, atol=1e-12)


def test_gipps_free_flow_and_no_collision_when_leader_brakes_within_estimate():
    m = Gipps()
    p = m.defaults()
    assert m.next_speed(1e6, p["V"], p["V"]) == pytest.approx(p["V"])
    assert m.next_speed(1e6, 0.0, 0.0) > 0
    assert m.next_speed(-5.0, 10.0, 0.0) == 0.0  # negative radicand -> safe speed 0
    lead = _braking_leader(dec=3.0)  # harder than nothing, softer than b_hat = 3.2
    sim = m.simulate(lead, 0.0, 25.0)
    assert not sim.collided and sim.v.min() >= 0 and sim.scheme == "native"
    assert sim.gap[-1] > p["s0"] - 1e-6
    np.testing.assert_allclose(
        m.acceleration(30.0, 10.0, 10.0) * p["tau"], m.next_speed(30.0, 10.0, 10.0) - 10.0
    )


def test_newell_shift_and_free_branch():
    m = Newell()
    p = {"v_free": 30.0, "tau": 1.2, "delta": 3.0}
    lead = _const_leader(x0=50.0, v=20.0)
    sim = m.simulate(lead, 0.0, 20.0, p)
    late = lead.t >= 10.0
    expect = lead.x_rear[late] - 20.0 * 1.2 - 3.0
    np.testing.assert_allclose(sim.x[late], expect, atol=1e-9)
    np.testing.assert_allclose(sim.v[late][1:], 20.0, atol=1e-9)
    far = LeaderInput(lead.t, 1e6 + 20.0 * lead.t, np.full(lead.t.size, 20.0))
    free = m.simulate(far, 0.0, 30.0, p)
    np.testing.assert_allclose(np.diff(free.x), 30.0 * lead.dt)
    with pytest.raises(NotImplementedError, match="no acceleration form"):
        m.acceleration(10.0, 10.0, 10.0)


@pytest.mark.parametrize("scheme", ["ballistic", "euler"])
def test_equilibrium_is_kept(scheme):
    m = IDM()
    v = 20.0
    s = float(m.equilibrium_gap(v))
    sim = m.simulate(_const_leader(x0=s, v=v), 0.0, v, scheme=scheme)
    np.testing.assert_allclose(sim.gap, s, atol=1e-6)
    np.testing.assert_allclose(sim.v, v, atol=1e-6)
    assert sim.provenance == "simulated" and sim.params == m.defaults()


@pytest.mark.parametrize("name", ["idm", "ovm"])
def test_schemes_converge_with_step(name):
    m = get_model(name)
    errs = {}
    ref = m.simulate(_braking_leader(dt=0.001), 0.0, 25.0)
    for dt in (0.1, 0.05):
        sim = m.simulate(_braking_leader(dt=dt), 0.0, 25.0)
        errs[dt] = np.abs(sim.x - np.interp(sim.t, ref.t, ref.x)).max()
    assert errs[0.05] < 0.7 * errs[0.1]


def test_stop_without_reversing_and_collision_flag():
    m = IDM()
    lead = _braking_leader(dec=6.0)
    sim = m.simulate(lead, 0.0, 25.0)
    assert sim.v.min() >= 0 and np.all(np.diff(sim.x) >= -1e-12)
    slow = OVM().simulate(lead, 0.0, 25.0, {"tau": 8.0})
    assert slow.collided and np.isfinite(slow.t_collision)
    assert np.all(np.isfinite(slow.x)) and slow.v.min() >= 0
    assert not sim.collided and np.isnan(sim.t_collision)


def test_episode_data_from_following_pairs():
    dt, n = 0.04, 200
    t = np.arange(n) * dt
    v_l = 20.0 + np.sin(t)
    x_l = 30.0 + np.r_[0.0, np.cumsum(0.5 * (v_l[1:] + v_l[:-1]) * dt)]
    x_f = 20.0 * t
    tt = np.r_[t, t]
    tr = from_arrays(
        t=tt, uid=np.r_[np.full(n, 1), np.full(n, 2)], x=np.r_[x_l, x_f], y=np.zeros(2 * n),
        vx=np.r_[v_l, np.full(n, 20.0)], vy=np.zeros(2 * n), heading=np.zeros(2 * n),
        length=np.full(2 * n, 4.5), width=np.full(2 * n, 1.8), kind=np.full(2 * n, "car"),
        columns={"leader_id": np.r_[np.full(n, -1), np.full(n, 1)]},
    )  # fmt: skip
    pairs = following_pairs(tr)
    ep = episode_data(pairs, int(pairs.episode[0]))
    assert ep.follower == 2 and ep.leader.t.size == n and ep.x0 == 0.0 and ep.v0 == 20.0
    np.testing.assert_allclose(ep.leader.x_rear - ep.x, ep.gap)
    np.testing.assert_allclose(ep.gap, x_l - x_f - 4.5, atol=1e-9)
    np.testing.assert_allclose(ep.leader.v, v_l)
    for name in MODELS:
        sim = get_model(name).simulate(ep.leader, ep.x0, ep.v0)
        assert sim.x.shape == ep.x.shape
    with pytest.raises(KeyError, match="no episode"):
        episode_data(pairs, 999)
