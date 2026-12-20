import json
import math

import numpy as np
import pytest

from trajflow import energy as en
from trajflow.energy import (
    ENERGY_MODELS,
    FREY_VSP_EDGES,
    VEHICLES,
    BEVEnergy,
    EngineMap,
    Gearbox,
    MotorMap,
    PhysicsFuel,
    PolynomialFuel,
    VSPModal,
    VTMicroForm,
    co2_from_electricity,
    co2_from_fuel,
    cycle_factors,
    driving_resistance,
    energy_model,
    energy_profile,
    power_demand,
    trajectory_energy,
    vsp,
    vsp_modes,
)
from trajflow.registry import registries
from trajflow.testing import ConformanceError, check_energy_model, synthetic_drive_cycle
from trajflow.trajectories import from_arrays

KWH = 3.6e6


def _regimes(model, t, v, a):
    """Midpoint rule per regime (acceleration, braking, cruising), kWh."""
    dt, vm, am = np.diff(t), 0.5 * (v[1:] + v[:-1]), a[:-1]
    r = model.rate(vm, am) * dt / KWH
    return r[am > 0].sum(), r[am < 0].sum(), r[am == 0].sum()


# ------------------------------------------------------------------ physics and the book
def test_driving_resistance_and_power_modes():
    veh = VEHICLES["car_ice"]
    f = driving_resistance(20.0, 0.5, 0.0, veh)
    assert f == pytest.approx(1650 * 0.5 + 1500 * 9.81 * 0.01 + 0.5 * 0.3 * 1.3 * 2 * 400)
    g = driving_resistance(20.0, 0.0, 0.05, veh)
    phi = math.atan(0.05)
    assert g == pytest.approx(1500 * 9.81 * (0.01 * math.cos(phi) + math.sin(phi)) + 156)
    v, a = 15.0, -3.0  # strong braking: vF < -P0
    vf = v * driving_resistance(v, a, 0, veh)
    assert vf < -2000
    assert power_demand(v, a, vehicle=veh) == 0.0
    assert power_demand(v, a, vehicle=veh, mode="no_cutoff") == pytest.approx(2000)
    assert power_demand(v, a, vehicle=veh, mode="recuperation") == pytest.approx(2000 + vf)
    assert power_demand(0.0, 0.0, vehicle=veh, start_stop=True) == 0.0
    assert power_demand(0.0, 1.0, vehicle=veh, start_stop=True) == pytest.approx(2000)
    with pytest.raises(ValueError):
        power_demand(1, 0, mode="x")
    with pytest.raises(ValueError):
        en.Vehicle(mass=-1)


def test_idle_consumption_constant_efficiency():
    m = PhysicsFuel()
    # 290 ml/kWh at P0 = 2 kW: 0.58 l/h ("about 0.6 l/h", sec. 23.3.4)
    assert float(m.rate(0.0, 0.0)) * 3600 == pytest.approx(0.58)
    assert float(PhysicsFuel(start_stop=True).rate(0.0, 0.0)) == 0.0
    assert float(m.rate(15.0, -3.0)) == 0.0
    assert float(PhysicsFuel(mode="recuperation").rate(15.0, -3.0)) < 0
    # consumption per 100 km at constant speed: C_spec (P0 + v F) 1e5 / v
    v = 25.0
    p = 2000 + v * (1500 * 9.81 * 0.01 + 0.5 * 0.3 * 1.3 * 2 * v**2)
    c100 = 0.29 / KWH * p * 1e5 / v  # about 3.8 l/100 km
    prof = energy_profile(m, np.linspace(0, 40, 401), np.full(401, v))
    assert prof.per_km * 100 == pytest.approx(c100)
    assert prof.total_unit == "l" and prof.infeasible == 0


def test_bev_patterns_match_book():
    m = BEVEnergy()  # Table 23.3, constant motor efficiency 0.9
    t, v, a = synthetic_drive_cycle(30 / 3.6, 2.0, 2.0, 1000.0, 5, dt=0.005)
    wa, wb, wc = _regimes(m, t, v, a)
    # pattern 1 (sec. 23.4.4): Wa 0.154, Wb -0.081, Wc 0.109, Wplug 0.182 kWh
    assert wa == pytest.approx(0.154, abs=0.001)
    assert wb == pytest.approx(-0.081, abs=0.001)
    assert wc == pytest.approx(0.109, abs=0.001)
    p = energy_profile(m, t, v, a)
    assert p.total / KWH == pytest.approx(0.182, abs=0.0015)
    assert p.distance == pytest.approx(1000, rel=1e-3)
    for kmh, kwh_km in ((80, 0.176), (150, 0.381)):  # patterns 3 and 4
        vv = kmh / 3.6
        q = energy_profile(m, np.linspace(0, 100, 11), np.full(11, vv), 0.0)
        assert q.per_km / KWH == pytest.approx(kwh_km, rel=0.003)
    # at the battery: eq. (23.26)
    b = BEVEnergy(at="battery")
    assert float(b.rate(20.0, 0.5)) == pytest.approx(float(m.rate(20.0, 0.5)) * 0.9)
    assert float(b.rate(20.0, -1.0)) == pytest.approx(float(m.rate(20.0, -1.0)) * 0.9)


def test_bev_limits_and_motor_map():
    m = BEVEnergy()
    op = m.operating_point(10.0, -8.0)
    f = 4 * 10 / (2 * math.pi * 0.311)
    pm = 2 * math.pi * f * 600
    assert float(op["power"]) == pytest.approx(-pm)
    assert float(op["friction_braking"]) > 0
    assert float(op["rate"]) == pytest.approx(-pm * 0.9)
    assert math.isnan(float(m.rate(30.0, 5.0)))  # above 180 kW
    assert math.isnan(float(m.rate(70.0, 0.0)))  # motor speed above 140 /s
    noreg = BEVEnergy(regeneration=False)
    assert float(noreg.rate(10.0, -2.0)) == pytest.approx(1000 / (0.9 * 0.81))
    mm = MotorMap()
    eta = float(mm.efficiency(50.0, 200.0))
    expect = 1 / (1 + 0.00563 * 200 / 50) * 200 / (200 + 600 * (0.01 + 2e-6 * 2500))
    assert eta == pytest.approx(expect)
    assert float(mm.efficiency(50.0, -200.0)) == pytest.approx(expect)  # generator: symmetric
    mapped = BEVEnergy(motor_efficiency=mm)
    opm = mapped.operating_point(20.0, 0.5)
    assert float(opm["rate"]) == pytest.approx(float(opm["power"]) / (
        float(opm["motor_efficiency"]) * 0.81))
    assert float(mapped.rate(0.0, 0.0)) == pytest.approx(1000 / (0.9 * 0.81))  # idle constant
    with pytest.raises(ValueError):
        BEVEnergy(battery_efficiency=1.5)


def test_engine_map_and_gears():
    e = EngineMap()
    f, m = 1700 / 60, 330.0
    mi = m + (0.01 + 4e-5 * f**2) * 450
    assert float(e.efficiency(f, m)) == pytest.approx(m / mi * (1 - (1 / (1 + mi / 1.8)) ** 0.1))
    assert 0.3 < float(e.efficiency(f, m)) < 0.4
    for ff, mm in ((f, 500.0), (6000 / 60, 100.0), (4500 / 60, 440.0), (f, 0.0)):
        assert math.isnan(float(e.efficiency(ff, mm)))
    model = PhysicsFuel(fuel="diesel", engine=e)
    gb = model.gearbox
    v, a = 27.0, 0.3
    best = []
    for g in range(1, 6):
        p = power_demand(v, a, vehicle=model.vehicle, dynamic_mass=gb.mass_factors[g - 1] * 1500)
        fg = max(float(gb.engine_speed(v, g)), e.min_speed)
        eta = float(e.efficiency(fg, p / (2 * math.pi * fg)))
        best.append(p / (eta * 38.3e6) if np.isfinite(eta) else np.inf)
    op = model.operating_point(v, a)
    assert float(op["rate"]) == pytest.approx(min(best))
    assert int(op["gear"]) == int(np.argmin(best)) + 1
    assert math.isnan(float(model.rate(40.0, 4.0)))  # beyond 180 kW
    assert int(model.operating_point(40.0, 4.0)["gear"]) == -1
    idle = model.operating_point(0.0, 0.0)
    assert int(idle["gear"]) == 0 and float(idle["engine_speed"]) == pytest.approx(e.min_speed)
    assert float(model.rate(1.0, 1.5)) > 0  # clutch slip below idle speed: still admissible
    with pytest.raises(ValueError):
        Gearbox(ratios=(3.0, 2.0), mass_factors=(1.1,))
    with pytest.raises(ValueError):
        EngineMap(min_speed=100, max_speed=50)


# ------------------------------------------------------------------ statistical models, VSP
def test_vsp_and_modes():
    v, a, r = 60 / 3.6, 0.8, 0.03
    si = float(vsp(v, a, r))
    vk, ak = 60.0, 0.8 * 3.6  # Frey, Zhang and Rouphail (2008), km/h form
    frey = 0.278 * vk * (0.305 * ak + 9.81 * math.sin(math.atan(r)) + 0.132) + 0.0000065 * vk**3
    assert si == pytest.approx(frey, rel=0.01)
    m = vsp_modes([-3, -2, -0.1, 0, 0.5, 1, 38.9, 39, 100, np.nan])
    assert m.tolist() == [1, 2, 2, 3, 3, 4, 13, 14, 14, 0]
    assert len(FREY_VSP_EDGES) + 1 == 14
    with pytest.raises(ValueError):
        vsp_modes(1.0, (1, 0))
    rates = np.arange(1, 15, dtype=float)
    model = VSPModal(rates)
    assert float(model.rate(0.0, 0.0)) == 3.0  # VSP 0 -> mode 3
    with pytest.raises(ValueError):
        VSPModal([1.0, 2.0])


def test_polynomial_and_vt_micro():
    b = (1e-4, 1e-6, 0.0, 1e-8, 5e-5)
    p = PolynomialFuel(b)
    v, a = 20.0, 0.5
    assert float(p.rate(v, a)) == pytest.approx(1e-4 + 2e-5 + 8e-5 + 5e-5 * 10)
    assert float(p.rate(20.0, -50.0)) == 0.0
    scaled = PolynomialFuel(b, speed_scale=3.6).rate(1.0, 0.0)
    assert scaled == pytest.approx(1e-4 + 3.6e-6 + 1e-8 * 3.6**3)
    with pytest.raises(ValueError):
        PolynomialFuel((1, 2))
    lp = np.array([[-9.0, 0.2], [0.02, 0.01]])
    ln = np.array([[-9.0, 0.1], [0.02, 0.0]])
    vt = VTMicroForm(lp, ln)
    assert float(vt.rate(10.0, 1.0)) == pytest.approx(math.exp(-9 + 0.2 + 0.2 + 0.1))
    assert float(vt.rate(10.0, -1.0)) == pytest.approx(math.exp(-9 - 0.1 + 0.2))
    with pytest.raises(ValueError):
        VTMicroForm(np.eye(2), np.eye(3))


# ------------------------------------------------------------------ integration
def test_energy_profile_options():
    m = BEVEnergy()
    t = np.linspace(0, 10, 101)
    v = np.full(101, 30.0)
    a = np.where(t > 5, 5.0, 0.0)  # infeasible half
    p = energy_profile(m, t, v, a)
    assert math.isnan(p.total) and p.infeasible == 50
    q = energy_profile(m, t, v, a, on_infeasible="ignore")
    assert np.isfinite(q.total) and q.infeasible == 50
    with pytest.raises(ValueError):
        energy_profile(m, t, v, a, on_infeasible="raise")
    g = energy_profile(m, t, 10 + t)  # acceleration from the gradient
    assert np.allclose(g.a, 1.0)
    assert g.settings["acceleration"] == "gradient"
    json.dumps(g.describe())
    with pytest.raises(ValueError):
        energy_profile(m, t[::-1], v)


def test_trajectory_energy_matches_profiles():
    t, v, a = synthetic_drive_cycle(10.0, 1.0, 1.0, 600.0, 2, dt=0.1)
    x = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    tt = np.r_[t, t]
    uid = np.r_[np.ones(t.size, int), np.full(t.size, 2)]
    traj = from_arrays(tt, uid, np.r_[x, x], np.zeros(tt.size), vx=np.r_[v, v],
                       vy=np.zeros(tt.size), columns={"ax": np.r_[a, a],
                                                      "grade": np.r_[np.zeros(t.size),
                                                                     np.full(t.size, 0.02)]})
    m = PhysicsFuel()
    out = trajectory_energy(traj, m, acceleration="ax", grade="grade")
    p1 = energy_profile(m, t, v, a)
    p2 = energy_profile(m, t, v, a, 0.02)
    assert out.uid.tolist() == [1, 2]
    assert out.total.tolist() == pytest.approx([p1.total, p2.total])
    assert out.sum() == pytest.approx(p1.total + p2.total)
    assert out.total[1] > out.total[0]
    assert out.rows()[0]["distance"] == pytest.approx(600, rel=1e-3)
    json.dumps(out.describe())
    one = trajectory_energy(traj, m, uids=[2])
    assert one.uid.tolist() == [2] and one.settings["acceleration"] == "gradient"


def test_cycle_factors():
    t, v, a = synthetic_drive_cycle(10.0, 1.0, 1.0, 1000.0, 1, wait=10.0, dt=0.01)
    c = cycle_factors(t, v, np.full(t.size, 0.06))
    assert c["distance"] == pytest.approx(1000, rel=1e-6)
    assert c["pke"] == pytest.approx(100 / 1000, rel=1e-6)
    assert c["rpa"] == pytest.approx(50 / 1000, rel=1e-3)
    assert c["cycles"] == 0  # braking first, then accelerating
    assert c["standing_fraction"] == pytest.approx(10 / c["duration"], rel=0.03)
    assert c["mean_acceleration"] == pytest.approx(1.0)
    assert c["mean_deceleration"] == pytest.approx(-1.0)
    assert sum(c["speed_class_fractions"].values()) == pytest.approx(1.0)
    assert c["steep_uphill_fraction"] == 1.0
    t2 = np.arange(0, 40.0, 0.5)
    c2 = cycle_factors(t2, 10 + 2 * np.sin(2 * np.pi * t2 / 10))
    assert c2["cycles"] == 4
    json.dumps(c2)
    with pytest.raises(ValueError):
        cycle_factors([0, 0], [1, 1])


def test_co2():
    assert co2_from_fuel(10.0) == pytest.approx(23.9)
    assert co2_from_fuel(10.0, "diesel") == pytest.approx(26.9)
    assert co2_from_electricity(KWH * 10, 0.4) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        co2_from_electricity(1.0, -1)
    with pytest.raises(ValueError):
        co2_from_fuel(1.0, "kerosene")


# ------------------------------------------------------------------ registry, conformance
@pytest.mark.parametrize("model", [
    PhysicsFuel(), PhysicsFuel(fuel="diesel", engine=EngineMap()), BEVEnergy(),
    BEVEnergy(motor_efficiency=MotorMap()), PolynomialFuel((1e-4, 1e-6, 0.0, 1e-8, 5e-5)),
    VTMicroForm([[-9.0, 0.2], [0.02, 0.01]], [[-9.0, 0.2], [0.02, 0.01]]),
    VSPModal(np.arange(1, 15, dtype=float)),
])
def test_builtins_conform(model):
    out = check_energy_model(model)
    assert np.isfinite(out["cycle_total"])


def test_registry_and_extension():
    assert {"physics_fuel", "bev", "polynomial", "vt_micro", "vsp_modal"} <= set(ENERGY_MODELS)
    assert ENERGY_MODELS.group == "trajflow.energy_models"
    assert isinstance(energy_model("bev", at="battery"), BEVEnergy)
    assert "energy model" in registries()

    class Linear(en.EnergyModel):
        name, quantity, unit, total_unit = "linear_test", "fuel", "l/s", "l"

        def rate(self, v, a, grade=0.0):
            v, a = np.broadcast_arrays(np.asarray(v, float), np.asarray(a, float))
            return 1e-5 * (1 + v) * np.exp(0.1 * a)

    ENERGY_MODELS.register(Linear)
    try:
        assert check_energy_model(energy_model("linear_test"))["total_unit"] == "l"
    finally:
        ENERGY_MODELS.unregister("linear_test")
    with pytest.raises(TypeError):
        ENERGY_MODELS.register("inst", Linear())
    with pytest.raises(TypeError):
        ENERGY_MODELS.register("bad", type("Bad", (), {"name": "bad"}))

    class Decreasing(Linear):
        name = "decreasing"

        def rate(self, v, a, grade=0.0):
            v, a = np.broadcast_arrays(np.asarray(v, float), np.asarray(a, float))
            return 1e-5 * np.exp(-a) * (1 + v)

    with pytest.raises(ConformanceError):
        check_energy_model(Decreasing())
    with pytest.raises(ValueError):
        synthetic_drive_cycle(length=10.0)
