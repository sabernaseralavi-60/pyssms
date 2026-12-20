import json
import math

import numpy as np
import pytest

import trajflow.behavior.car_following as cf
from trajflow.behavior.car_following.base import LeaderInput
from trajflow.behavior.car_following.simulation import _Acc
from trajflow.testing import ConformanceError, check_cf_scenario


class IDMNumeric(cf.IDM):
    """IDM without its closed form: forces the bisection."""

    name = "IDM-numeric"
    equilibrium_gap = None


def _leader_const(v, duration=100.0, dt=0.1, x0=1000.0):
    t = np.arange(0.0, duration + dt / 2, dt)
    return LeaderInput(t, x0 + v * t, np.full(t.size, v))


# ---------------------------------------------------------------- equilibrium and FD


def test_generic_equilibrium_matches_idm_closed_form():
    v = np.linspace(0.0, 33.0, 23)
    num = cf.equilibrium_gap(IDMNumeric(), v)
    assert np.allclose(num, cf.IDM().equilibrium_gap(v), rtol=1e-10, atol=1e-10)
    assert np.isinf(cf.equilibrium_gap("idm", [120 / 3.6, 40.0])).all()


@pytest.mark.parametrize("name", ["idm", "ovm", "gipps", "newell"])
def test_equilibrium_speed_inverts_gap(name):
    vd = cf.desired_speed(name)
    v = np.linspace(0.05, 0.95, 10) * vd
    s = cf.equilibrium_gap(name, v)
    assert np.isfinite(s).all()
    assert np.allclose(cf.equilibrium_speed(name, s), v, rtol=1e-7, atol=1e-7)
    if cf.has_acceleration(name):
        m = cf.get_model(name)
        assert np.abs(m.acceleration(s, v, v)).max() < 1e-7


def test_newell_fd_is_triangular():
    p = {"v_free": 30.0, "tau": 1.2, "delta": 2.5}
    fd = cf.equilibrium_fd("newell", p, length=4.5)
    tri = {"vf": 30.0, "w": (2.5 + 4.5) / 1.2, "kj": 1 / (2.5 + 4.5)}
    from trajflow.flow.fd import Triangular

    k = fd.density[1:]
    assert np.allclose(fd.speed[1:], Triangular().speed(k, tri), rtol=1e-9, atol=1e-9)
    kc, qc = fd.capacity
    kc_t, qc_t = Triangular().capacity(tri)
    assert kc == pytest.approx(kc_t, rel=1e-6) and qc == pytest.approx(qc_t, rel=1e-6)
    assert fd.jam_density == pytest.approx(1 / 7.0) and fd.free_speed == 30.0


def test_idm_capacity_against_fine_grid():
    fd = cf.equilibrium_fd("idm")
    s = np.linspace(2.0, 200.0, 400_000)
    v = cf.equilibrium_speed("idm", s)
    i = np.argmax(v / (s + 5.0))
    kc, qc = fd.capacity
    assert qc == pytest.approx(v[i] / (s[i] + 5.0), rel=1e-6)
    assert kc == pytest.approx(1 / (s[i] + 5.0), rel=1e-3)
    assert np.all(np.diff(fd.density) > 0)
    assert np.isnan(fd.speed_at(1.0)) and fd.speed_at(0.0) == pytest.approx(fd.free_speed)


def test_fd_points_fit_recovers_newell():
    pytest.importorskip("scipy")
    from trajflow.flow.fd import fit_fd

    p = {"v_free": 28.0, "tau": 1.4, "delta": 3.0}
    pts = cf.equilibrium_fd("newell", p).points()
    assert pts.settings["model"] == "Newell"
    fit = fit_fd(pts, "triangular", target="flow")
    assert fit.params["vf"] == pytest.approx(28.0, rel=1e-3)
    assert fit.params["kj"] == pytest.approx(1 / 8.0, rel=1e-3)
    assert fit.params["w"] == pytest.approx(8.0 / 1.4, rel=1e-3)


# ---------------------------------------------------------------- stability


def test_ovm_string_stability_matches_bando_criterion():
    o = cf.OVM()
    tau = o.defaults()["tau"]
    for v in np.linspace(1.0, 32.0, 15):
        ls = cf.linear_stability(o, float(v))
        h = 1e-5
        vp = (o.optimal_velocity(ls.gap + h) - o.optimal_velocity(ls.gap - h)) / (2 * h)
        assert ls.local_stable
        assert ls.string_stable == bool(vp <= 1 / (2 * tau))
        assert ls.f_s == pytest.approx(vp / tau, rel=1e-5)
        assert ls.f_v == pytest.approx(-1 / tau, rel=1e-6) and abs(ls.f_l) < 1e-9


def test_linear_and_simulated_string_stability_agree_for_idm():
    for v, stable in ((8.0, False), (28.0, True)):
        ls = cf.linear_stability("idm", v)
        pr = cf.platoon_response("idm", v)
        assert ls.string_stable is stable and pr.string_stable is stable
        assert not pr.collided
    assert (pr.peaks[1:] <= pr.peaks[0]).all()


def test_newell_is_neutral_and_has_no_linear_form():
    pr = cf.platoon_response("newell", 15.0, n=8)
    assert pr.growth == pytest.approx(1.0, abs=1e-9) and pr.string_stable
    with pytest.raises(TypeError):
        cf.linear_stability("newell", 15.0)
    with pytest.raises(ValueError):
        cf.linear_stability("idm", 40.0)


def test_transfer_function_with_delay_matches_simulation():
    v, tr, w, amp = 20.0, 0.6, 0.5, 0.05
    ls = cf.linear_stability("idm", v, reaction_time=tr)
    dt = 0.02
    t = np.arange(0.0, 300.0, dt)
    vl = v + amp * np.sin(w * t)
    xl = np.r_[0.0, np.cumsum(0.5 * (vl[1:] + vl[:-1]) * dt)]
    pl = cf.simulate_platoon("idm", LeaderInput(t, xl, vl), 1, gaps=ls.gap, reaction_time=tr,
                             noise=cf.Noise(0.0))
    tail = t > 200
    gain = (pl.v[tail, 1].max() - pl.v[tail, 1].min()) / (2 * amp)
    g = abs(cf.transfer_function(ls.f_s, ls.f_v, ls.f_l, w, tr))
    assert gain == pytest.approx(float(g), rel=0.01)
    assert g > abs(cf.transfer_function(ls.f_s, ls.f_v, ls.f_l, w, 0.0))


@pytest.mark.parametrize(("tr", "stable"), [(0.6, True), (1.0, False)])
def test_local_stability_with_delay(tr, stable):
    v = 31.0
    ls = cf.linear_stability("ovm", v, reaction_time=tr)
    assert ls.local_stable is stable
    dt = 0.01
    t = np.arange(0.0, 60.0, dt)
    pl = cf.simulate_platoon("ovm", LeaderInput(t, 1000 + v * t, np.full(t.size, v)), 1,
                             gaps=ls.gap + 0.05, reaction_time=tr, noise=cf.Noise(0.0))
    d = np.abs(pl.v[:, 1] - v)
    assert bool(d[t > 50].max() < d[t < 10].max()) is stable


def test_stability_diagram_ranges():
    sd = cf.stability_diagram("idm", n=30)
    ranges = sd.unstable_ranges()
    assert ranges and all(lo <= hi for lo, hi in ranges)
    bad = sd.density[~sd.string_stable]
    assert bad.min() == pytest.approx(min(r[0] for r in ranges))
    assert bad.max() == pytest.approx(max(r[1] for r in ranges))
    assert sd.local_stable.all()
    assert cf.stability_diagram("ovm", speeds=[31.0]).unstable_ranges() == []


# ---------------------------------------------------------------- simulation


def test_engine_equals_model_simulate():
    sc = cf.SCENARIOS["stop_and_go"](dt=0.1)
    a = cf.simulate_platoon("idm", sc.leader, 5, gaps=8.0, speeds=0.0)
    b = cf.simulate_platoon("idm", sc.leader, 5, gaps=8.0, speeds=0.0, noise=cf.Noise(0.0))
    assert a.settings["path"] != b.settings["path"]
    assert np.array_equal(a.x, b.x) and np.allclose(a.gap, b.gap)
    assert a.gap.shape == (sc.leader.t.size, 5) and not a.collided.any()


def test_gipps_engine_reproduces_native_step():
    tau = cf.Gipps.defaults()["tau"]
    t = np.arange(0.0, 60.0, tau)
    v = np.where(t < 30, np.clip(15 - 2 * (t - 5), 0, 15), np.clip(1.5 * (t - 30), 0, 15))
    lead = LeaderInput(t, 30 + np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * tau)], v)
    a = cf.simulate_platoon("gipps", lead, 4, gaps=20.0)
    b = cf.simulate_platoon("gipps", lead, 4, gaps=20.0, noise=cf.Noise(0.0))
    assert np.abs(a.x - b.x).max() < 1e-9


def test_platoon_heterogeneous_params_and_errors():
    lead = _leader_const(20.0, 30.0)
    ps = [{"T": 1.0}, {"T": 1.5}, {"T": 2.0}]
    pl = cf.simulate_platoon("idm", lead, 3, params=ps)
    assert [round(g, 6) for g in pl.gap[0]] == [round(float(cf.equilibrium_gap("idm", 20.0, p)),
                                                      6) for p in ps]  # fmt: skip
    assert np.abs(pl.v[-1, 1:] - 20.0).max() < 1e-6
    with pytest.raises(ValueError):
        cf.simulate_platoon("idm", lead, 2, params=ps)
    with pytest.raises(TypeError):
        cf.simulate_platoon("newell", lead, 2, reaction_time=0.5)
    with pytest.raises(ValueError):
        cf.simulate_platoon("idm", _leader_const(40.0), 2)  # no equilibrium at 40 m/s


def test_vectorised_and_looped_parameters_agree():
    m = cf.IDM()
    plist = [m.check({"T": 1.0 + 0.2 * i, "a": 0.5 + 0.1 * i}) for i in range(5)]
    f = _Acc(m, plist)
    idx = np.arange(5)
    s, v, vl = np.linspace(10, 50, 5), np.linspace(5, 25, 5), np.linspace(20, 10, 5)
    vec = f(idx, s, v, vl)
    f.vector = False
    assert np.allclose(vec, f(idx, s, v, vl), rtol=1e-12)


def test_ring_stable_and_unstable():
    stable = cf.simulate_ring("idm", 40, 2000.0, duration=600.0, perturbation=1.0,
                              record_every=50)
    ve = float(cf.equilibrium_speed("idm", 2000.0 / 40 - 5))
    assert cf.linear_stability("idm", ve).string_stable
    assert stable.v[-1].std() < 1e-3 and abs(stable.v[-1].mean() - ve) < 1e-3
    unstable = cf.simulate_ring("idm", 40, 1000.0, duration=900.0, perturbation=1.0,
                                record_every=50)
    assert unstable.v[-1].std() > 2.0 and not unstable.collided.any()
    w = unstable.wrapped()
    assert (w >= 0).all() and (w < 1000.0).all()
    assert unstable.density == pytest.approx(0.04)
    assert unstable.t[1] == pytest.approx(5.0)
    tr = unstable.to_trajectories()
    assert "s" in tr.columns


def test_ring_noise_reproducible():
    kw = dict(duration=60.0, noise=cf.Noise(0.3, 2.0), reaction_time=0.4, record_every=10)
    a = cf.simulate_ring("idm", 20, 800.0, seed=5, **kw)
    b = cf.simulate_ring("idm", 20, 800.0, seed=5, **kw)
    c = cf.simulate_ring("idm", 20, 800.0, seed=6, **kw)
    assert np.array_equal(a.x, b.x) and not np.array_equal(a.x, c.x)
    assert a.settings["noise"] == {"sigma": 0.3, "tau_c": 2.0}
    with pytest.raises(ValueError):
        cf.Noise(-1.0)
    with pytest.raises(ValueError):
        cf.simulate_ring("idm", 20, 50.0, duration=10.0)


def test_open_road_matches_equilibrium_fd():
    from trajflow.flow.edie import Region, edie

    fd = cf.equilibrium_fd("idm")
    rd = cf.simulate_road("idm", 3000.0, duration=900.0, inflow=0.4)
    reg = Region(np.array([[500, 1500], [900, 1500], [900, 2500], [500, 2500]], float))
    e = edie(rd.to_trajectories(), reg)
    assert e.flow == pytest.approx(0.4, rel=1e-9)
    assert e.speed == pytest.approx(float(fd.speed_at(e.density)), rel=1e-3)
    ent = rd.entry_time[np.isfinite(rd.entry_time)]
    assert np.all(np.diff(ent) > 0) and np.nanmax(rd.entry_delay) < 0.2
    done = np.isfinite(rd.travel_time)
    assert done.any() and (rd.travel_time[done] > 3000.0 / 33.4).all()


def test_open_road_downstream_bottleneck_and_seeds():
    t = np.arange(0.0, 601.0, 1.0)
    slow = LeaderInput(t, 2500.0 + 10.0 * t, np.full(t.size, 10.0))
    rd = cf.simulate_road("idm", 6000.0, duration=600.0, inflow=0.5, downstream=slow)
    assert np.nanmax(rd.entry_delay) > 60.0 and not rd.collided.any()
    assert np.nanmax(rd.v) <= 33.4
    kw = dict(duration=200.0, inflow=0.4, poisson=True, noise=cf.Noise(0.2, 1.0),
              reaction_time=0.5)
    a = cf.simulate_road("idm", 2000.0, seed=3, **kw)
    b = cf.simulate_road("idm", 2000.0, seed=3, **kw)
    c = cf.simulate_road("idm", 2000.0, seed=4, **kw)
    assert np.array_equal(a.x, b.x, equal_nan=True)
    assert not np.array_equal(a.arrival, c.arrival)
    with pytest.raises(ValueError):
        cf.simulate_road("idm", 100.0, duration=10.0)
    with pytest.raises(ValueError):
        cf.simulate_road("idm", 100.0, duration=10.0, inflow=0.1, arrivals=[1.0])


# ---------------------------------------------------------------- scenarios and fact sheet


def test_builtin_scenarios_conform():
    assert set(cf.SCENARIOS) >= {"free_start", "start", "stop", "approach", "cut_in",
                                 "stop_and_go"}
    for name in cf.SCENARIOS:
        rep = check_cf_scenario(cf.SCENARIOS[name])
        assert rep["models_run"] >= 4


def test_register_scenario_and_run():
    def slow_truck(dt=0.1):
        t = dt * np.arange(int(round(30 / dt)) + 1)
        return cf.Scenario("slow_truck", LeaderInput(t, 80 + 15 * t, np.full(t.size, 15.0)), 0.0,
                           30.0, "slow truck ahead", {"dt": dt})

    cf.SCENARIOS.register("slow_truck", slow_truck)
    try:
        check_cf_scenario(slow_truck)
        rows = cf.run_scenarios(["idm", "gipps"], ["slow_truck", "stop"])
        assert len(rows) == 4 and {r["model"] for r in rows} == {"IDM", "Gipps"}
        assert all(not r["collided"] for r in rows)
    finally:
        cf.SCENARIOS.unregister("slow_truck")

    def bad(dt=0.1):
        t = dt * np.arange(10)
        return cf.Scenario("bad", LeaderInput(t, np.zeros(10), np.zeros(10)), 5.0, 0.0, "")

    with pytest.raises(ConformanceError):
        check_cf_scenario(bad)


def test_run_scenarios_params_forms():
    a = cf.run_scenarios(["idm"], ["cut_in"], params={"T": 1.0})
    b = cf.run_scenarios(["idm"], ["cut_in"], params={"IDM": {"T": 1.0}})
    assert [{k: v for k, v in r.items() if k != "t_collision"} for r in a] == \
        [{k: v for k, v in r.items() if k != "t_collision"} for r in b]
    assert a[0]["min_gap"] > 0 and a[0]["max_deceleration"] > 0


def test_fact_sheets():
    fs = cf.fact_sheet("idm")
    p = cf.IDM.defaults()
    assert fs.desired_speed == pytest.approx(p["v0"], rel=1e-6)
    assert fs.jam_gap == pytest.approx(p["s0"], abs=1e-4)
    v = 0.5 * p["v0"]
    s = (p["s0"] + v * p["T"]) / math.sqrt(1 - 0.5 ** p["delta"])
    assert fs.time_gap == pytest.approx((s - p["s0"]) / v, rel=1e-6)
    assert fs.max_acceleration == pytest.approx(p["a"], rel=1e-3)
    assert fs.collision_free and fs.string_stable_speeds
    json.dumps(fs.as_dict())
    nw = cf.fact_sheet("newell")
    assert nw.string_stable_speeds is None and nw.time_gap == pytest.approx(1.0)
    assert not cf.fact_sheet("ovm").collision_free  # OVM collides approaching an obstacle
