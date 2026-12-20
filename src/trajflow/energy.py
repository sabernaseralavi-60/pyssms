"""Fuel consumption, energy demand and emissions from speed profiles and trajectories.

Microscopic (modal) models after Treiber and Kesting (2025, ch. 23):

* :class:`Vehicle` and :func:`driving_resistance` ``F = m_dyn a + m g (mu cos phi + sin phi)
  + cd rho A v^2 / 2`` (eq. 23.5, with ``phi = arctan(grade)``), :func:`power_demand`
  ``P0 + v F`` with overrun fuel cut-off, no cut-off, ideal recuperation and start-stop
  (eqs. 23.7-23.9);
* energy models in the registry :data:`ENERGY_MODELS` (entry points ``trajflow.energy_models``),
  each with ``rate(v, a, grade)`` per second:

  - ``physics_fuel`` (:class:`PhysicsFuel`): constant specific consumption (eq. 23.15) or the
    analytical engine map (:class:`EngineMap`, eq. 23.18) with a :class:`Gearbox` and the most
    efficient admissible gear; litres per second;
  - ``bev`` (:class:`BEVEnergy`): battery-electric energy at the plug or the battery
    (eqs. 23.26-23.29) with recuperation limited by the motor, constant motor efficiency or the
    motor map (:class:`MotorMap`, eqs. 23.23-23.25); watts;
  - ``polynomial`` (eq. 23.2), ``vt_micro`` (form of eq. 23.3) and ``vsp_modal`` (rates per
    vehicle-specific-power mode): statistical models with **user-supplied** coefficients
    (trajflow ships no unverified emission tables);

* :func:`energy_profile` (one speed profile) and :func:`trajectory_energy` (per road user) integrate
  a rate into totals, per-kilometre values and infeasible samples (power above the engine's or
  motor's limits);
* :func:`cycle_factors`: speed-profile factors of Table 23.1 plus relative positive acceleration
  and positive kinetic energy; :func:`vsp` and :func:`vsp_modes` (Frey, Zhang and Rouphail 2008);
  :func:`co2_from_fuel` (2.39 / 2.69 kg per litre, sec. 23.1.3), :func:`co2_from_electricity`.

Accelerations must be consistent with the speeds (smooth first, see :mod:`trajflow.preprocessing`
and :func:`trajflow.quality.consistency`): power is linear in the acceleration, so noise does not
average out where the power is clipped (cut-off, limits). Units are SI throughout; grades are
rise over run (0.05 = 5 %). Theory and defaults: ``docs/energy.md``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.registry import Registry

__all__ = [
    "ENERGY_MODELS",
    "FREY_VSP_EDGES",
    "FUELS",
    "VEHICLES",
    "BEVEnergy",
    "EnergyModel",
    "EnergyProfile",
    "EngineMap",
    "Gearbox",
    "MotorMap",
    "PhysicsFuel",
    "PolynomialFuel",
    "TrajectoryEnergy",
    "VSPModal",
    "VTMicroForm",
    "Vehicle",
    "co2_from_electricity",
    "co2_from_fuel",
    "cycle_factors",
    "driving_resistance",
    "energy_model",
    "energy_profile",
    "power_demand",
    "trajectory_energy",
    "vsp",
    "vsp_modes",
]

FloatArray = NDArray[np.float64]
G = 9.81
KWH = 3.6e6
TWO_PI = 2.0 * math.pi

#: Fuel properties (Treiber and Kesting 2025, Table 23.2 and sec. 23.1.3): volumetric energy
#: density (J/l), CO2 per litre burnt (kg/l) and mass density (kg/l).
FUELS: dict[str, dict[str, float]] = {
    "gasoline": {"energy_density": 33.6e6, "co2": 2.39, "density": 0.76},
    "diesel": {"energy_density": 38.3e6, "co2": 2.69, "density": 0.83},
}


def _f(a: ArrayLike) -> FloatArray:
    return np.asarray(a, dtype=float)


# --------------------------------------------------------------------------- vehicle
@dataclass(frozen=True)
class Vehicle:
    """Vehicle attributes of the driving resistance (SI units).

    Attributes:
        mass: Total mass ``m`` (kg).
        dynamic_mass: ``m_dyn`` including rotating parts (kg, eq. 23.6); ``None``: ``mass``.
        rolling: Rolling-resistance coefficient ``mu`` (-).
        drag: Air-drag coefficient ``c_d`` (-).
        area: Frontal area ``A`` (m^2).
        auxiliary_power: ``P0`` (W): appliances and, for engines, idling losses.
        air_density: ``rho`` (kg/m^3).
        name: Label.
    """

    mass: float = 1500.0
    dynamic_mass: float | None = None
    rolling: float = 0.01
    drag: float = 0.3
    area: float = 2.0
    auxiliary_power: float = 2000.0
    air_density: float = 1.3
    name: str = ""

    def __post_init__(self) -> None:
        """Check values."""
        if self.mass <= 0 or (self.dynamic_mass is not None and self.dynamic_mass <= 0):
            raise ValueError("masses must be positive")
        if min(self.rolling, self.drag, self.area, self.auxiliary_power, self.air_density) < 0:
            raise ValueError("rolling, drag, area, auxiliary_power and air_density must be >= 0")

    @property
    def m_dyn(self) -> float:
        """Dynamic mass (kg)."""
        return float(self.mass if self.dynamic_mass is None else self.dynamic_mass)

    def describe(self) -> dict[str, Any]:
        """Attributes."""
        return asdict(self)


#: Typical cars of Treiber and Kesting (2025): Table 23.2 (combustion engine) and Table 23.3
#: (battery-electric).
VEHICLES: dict[str, Vehicle] = {
    "car_ice": Vehicle(1500.0, 1650.0, 0.01, 0.3, 2.0, 2000.0, 1.3, "car_ice"),
    "car_bev": Vehicle(2000.0, 2100.0, 0.01, 0.3, 2.3, 1000.0, 1.3, "car_bev"),
}


def driving_resistance(v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0,
                       vehicle: Vehicle | None = None, *,
                       dynamic_mass: ArrayLike | None = None) -> FloatArray:  # fmt: skip
    """Driving resistance ``F`` (N), eq. (23.5) with ``phi = arctan(grade)``:
    ``m_dyn a + m g (mu cos phi + sin phi) + cd rho A v^2 / 2``.
    """  # noqa: D205
    veh = vehicle or VEHICLES["car_ice"]
    vv, aa, phi = _f(v), _f(a), np.arctan(_f(grade))
    md = veh.m_dyn if dynamic_mass is None else _f(dynamic_mass)
    out: FloatArray = (md * aa + veh.mass * G * (veh.rolling * np.cos(phi) + np.sin(phi))
                       + 0.5 * veh.drag * veh.air_density * veh.area * vv**2)  # fmt: skip
    return out


_MODES = ("cutoff", "no_cutoff", "recuperation")


def power_demand(v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0,
                 vehicle: Vehicle | None = None, *, mode: str = "cutoff",
                 start_stop: bool = False, stop_speed: float = 0.1,
                 dynamic_mass: ArrayLike | None = None) -> FloatArray:  # fmt: skip
    """Overall power demand (W) from ``P0 + v F``.

    ``mode``: ``"cutoff"`` ``max(P0 + vF, 0)`` (overrun fuel cut-off, eq. 23.7),
    ``"no_cutoff"`` ``P0 + max(vF, 0)`` (eq. 23.8) or ``"recuperation"`` ``P0 + vF`` (ideal,
    eq. 23.9). ``start_stop``: zero while standing (``v < stop_speed`` and ``a <= 0``).
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")
    veh = vehicle or VEHICLES["car_ice"]
    vv, aa = np.broadcast_arrays(_f(v), _f(a))
    vf = vv * driving_resistance(vv, aa, grade, veh, dynamic_mass=dynamic_mass)
    p0 = veh.auxiliary_power
    p: FloatArray = {"cutoff": lambda: np.maximum(p0 + vf, 0.0),
                     "no_cutoff": lambda: p0 + np.maximum(vf, 0.0),
                     "recuperation": lambda: p0 + vf}[mode]()  # fmt: skip
    if start_stop:
        p = np.where((vv < stop_speed) & (aa <= 0), 0.0, p)
    return np.asarray(p, float)


# --------------------------------------------------------------------------- engine, gears
@dataclass(frozen=True)
class EngineMap:
    """Analytical efficiency map of a combustion engine, eq. (23.18):
    ``eta = M / M_i [1 - (1 / (1 + M_i / M_bar))^delta]`` with the internal torque
    ``M_i = M + (mu0 + mu1 f + mu2 f^2) M_max``.

    Defaults: the 180 kW Diesel engine of Treiber and Kesting (2025), Fig. 23.4 (``M_max`` 450 Nm,
    ``f_max`` 4800 /min). The exponential efficiency decrease near the limits mentioned in the
    text is not modelled; operating points outside the limits (torque, power, engine speed) are
    not admissible (NaN). ``min_speed`` (rev/s) is the idling speed.
    """  # noqa: D205

    max_torque: float = 450.0
    max_power: float = 180e3
    min_speed: float = 1000.0 / 60.0
    max_speed: float = 4800.0 / 60.0
    mu0: float = 0.01
    mu1: float = 0.0
    mu2: float = 4e-5
    m_bar: float = 1.8
    delta: float = 0.1

    def __post_init__(self) -> None:
        """Check values."""
        positive = min(self.max_torque, self.max_power, self.m_bar, self.delta) > 0
        if not (0 < self.min_speed < self.max_speed) or not positive:
            raise ValueError("need 0 < min_speed < max_speed and positive torque, power, m_bar, "
                             "delta")  # fmt: skip

    def efficiency(self, f: ArrayLike, torque: ArrayLike) -> FloatArray:
        """Efficiency at engine speed ``f`` (rev/s) and torque (Nm); NaN where not admissible
        (torque <= 0 or above ``max_torque``, power above ``max_power``, ``f`` outside the range).
        """  # noqa: D205
        ff, m = np.broadcast_arrays(_f(f), _f(torque))
        mi = m + (self.mu0 + self.mu1 * ff + self.mu2 * ff**2) * self.max_torque
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = m / mi * (1.0 - (1.0 / (1.0 + mi / self.m_bar)) ** self.delta)
        tol = 1 + 1e-9
        ok = ((m > 0) & (m <= self.max_torque * tol) & (TWO_PI * ff * m <= self.max_power * tol)
              & (ff * tol >= self.min_speed) & (ff <= self.max_speed * tol))  # fmt: skip
        return np.where(ok, eta, np.nan)

    def describe(self) -> dict[str, Any]:
        """Parameters."""
        return {"kind": "analytical engine map (eq. 23.18)", **asdict(self)}


@dataclass(frozen=True)
class Gearbox:
    """Total transmission ratios per gear, dynamic tyre radius (m) and optional effective-mass
    ratios ``m_dyn / m`` per gear; defaults from Treiber and Kesting (2025), Table 23.2.
    """  # noqa: D205

    ratios: tuple[float, ...] = (13.90, 7.80, 5.26, 3.79, 3.09)
    tire_radius: float = 0.286
    mass_factors: tuple[float, ...] | None = (1.45, 1.18, 1.090, 1.060, 1.045)

    def __post_init__(self) -> None:
        """Check values."""
        if not self.ratios or min(self.ratios) <= 0 or self.tire_radius <= 0:
            raise ValueError("ratios and tire_radius must be positive")
        if self.mass_factors is not None and len(self.mass_factors) != len(self.ratios):
            raise ValueError("one mass factor per gear")

    def engine_speed(self, v: ArrayLike, gear: int) -> FloatArray:
        """Engine speed (rev/s) in ``gear`` (1-based), eq. (23.16)."""
        out: FloatArray = self.ratios[gear - 1] * _f(v) / (TWO_PI * self.tire_radius)
        return out

    def describe(self) -> dict[str, Any]:
        """Parameters."""
        return asdict(self)


@dataclass(frozen=True)
class MotorMap:
    """Efficiency map of an electric motor and generator, eqs. (23.23)-(23.25):
    ``eta = 1 / (1 + c_M |M| / f) * |M| / (|M| + M_max (mu0 + mu1 f + mu2 f^2))``, symmetric in
    the motor and generator regimes; defaults from Treiber and Kesting (2025), Fig. 23.8.
    """  # noqa: D205

    c_m: float = 0.00563
    mu0: float = 0.01
    mu1: float = 0.0
    mu2: float = 2e-6
    max_torque: float = 600.0

    def efficiency(self, f: ArrayLike, torque: ArrayLike) -> FloatArray:
        """Efficiency at motor speed ``f`` (rev/s, > 0) and torque (Nm); NaN at ``f <= 0`` or
        ``M = 0``.
        """  # noqa: D205
        ff, m = np.broadcast_arrays(_f(f), np.abs(_f(torque)))
        with np.errstate(divide="ignore", invalid="ignore"):
            el = 1.0 / (1.0 + self.c_m * m / ff)
            mech = m / (m + self.max_torque * (self.mu0 + self.mu1 * ff + self.mu2 * ff**2))
        return np.where((ff > 0) & (m > 0), el * mech, np.nan)

    def describe(self) -> dict[str, Any]:
        """Parameters."""
        return {"kind": "electric motor map (eqs. 23.23-23.25)", **asdict(self)}


# --------------------------------------------------------------------------- models
class EnergyModel:
    """Base of the energy models: ``rate(v, a, grade)`` per second in :attr:`unit`.

    Subclasses set ``name``, ``quantity`` (``"fuel"``, ``"electricity"``, ``"emission"``, ...),
    ``unit`` (of the rate, e.g. ``"l/s"``, ``"W"``, ``"g/s"``), ``total_unit`` (of the integral)
    and ``reference``, and implement :meth:`rate` (broadcasting; NaN where the operating point is
    not admissible) and :meth:`describe`.
    """

    name = ""
    quantity = ""
    unit = ""
    total_unit = ""
    reference = ""

    def rate(self, v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0) -> FloatArray:
        """Instantaneous rate."""
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """Name, quantity, units, reference and settings."""
        return {"name": self.name, "quantity": self.quantity, "unit": self.unit,
                "total_unit": self.total_unit, "reference": self.reference}  # fmt: skip


class PhysicsFuel(EnergyModel):
    """Physics-based modal fuel consumption (Treiber and Kesting 2025, sec. 23.3.4), l/s.

    Without ``engine``: ``C = C_spec P`` with constant ``specific_consumption`` (ml/kWh,
    default 290), eq. (23.15). With an :class:`EngineMap`: in each gear of ``gearbox`` the engine
    speed (eq. 23.16; at least the idling speed, i.e. a slipping clutch below it), torque
    ``P / (2 pi f)`` and efficiency are evaluated and the admissible gear with the lowest
    consumption is used (eq. 23.14); NaN where no gear can deliver the power. Below
    ``stop_speed`` the engine idles at its minimum speed.

    Args:
        vehicle: Default ``VEHICLES["car_ice"]``.
        fuel: ``"gasoline"`` or ``"diesel"`` (:data:`FUELS`; energy density for the map).
        mode, start_stop, stop_speed: As in :func:`power_demand`.
        specific_consumption: ml/kWh (constant-efficiency variant).
        engine, gearbox: Map variant; ``gearbox`` defaults to :class:`Gearbox` (its mass factors
            set the dynamic mass per gear when given).
    """

    name = "physics_fuel"
    quantity = "fuel"
    unit = "l/s"
    total_unit = "l"
    reference = "Treiber and Kesting (2025), sec. 23.3.4, eqs. (23.5)-(23.18)"

    def __init__(self, vehicle: Vehicle | None = None, *, fuel: str = "gasoline",
                 mode: str = "cutoff", start_stop: bool = False, stop_speed: float = 0.1,
                 specific_consumption: float = 290.0, engine: EngineMap | None = None,
                 gearbox: Gearbox | None = None) -> None:  # fmt: skip
        """Create the model."""
        if fuel not in FUELS:
            raise ValueError(f"fuel must be one of {sorted(FUELS)}")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}")
        if specific_consumption <= 0:
            raise ValueError("specific_consumption must be positive")
        self.vehicle = vehicle or VEHICLES["car_ice"]
        self.fuel, self.mode, self.start_stop, self.stop_speed = fuel, mode, start_stop, stop_speed
        self.specific_consumption = float(specific_consumption)
        self.engine = engine
        self.gearbox = gearbox or (Gearbox() if engine is not None else None)

    def _power(self, v: FloatArray, a: FloatArray, grade: ArrayLike,
               md: ArrayLike | None) -> FloatArray:  # fmt: skip
        return power_demand(v, a, grade, self.vehicle, mode=self.mode, start_stop=self.start_stop,
                            stop_speed=self.stop_speed, dynamic_mass=md)  # fmt: skip

    def operating_point(self, v: ArrayLike, a: ArrayLike,
                        grade: ArrayLike = 0.0) -> dict[str, FloatArray]:  # fmt: skip
        """``rate`` (l/s), ``power`` (W), ``gear`` (0 standing or constant efficiency, -1 not
        admissible), ``engine_speed`` (rev/s), ``torque`` (Nm), ``efficiency``.
        """  # noqa: D205
        vv, aa = (np.array(x, float) for x in np.broadcast_arrays(_f(v), _f(a)))
        gr = np.broadcast_to(_f(grade), vv.shape)
        if self.engine is None:
            p = self._power(vv, aa, gr, None)
            rate = self.specific_consumption * 1e-3 / KWH * p
            nan = np.full(vv.shape, np.nan)
            return {"rate": rate, "power": p, "gear": np.zeros(vv.shape), "engine_speed": nan,
                    "torque": nan, "efficiency": np.full(vv.shape, 1.0 / (
                        self.specific_consumption * 1e-3 / KWH * FUELS[self.fuel]["energy_density"]
                    ))}  # fmt: skip
        eng, gb, w = self.engine, self.gearbox, FUELS[self.fuel]["energy_density"]
        assert gb is not None
        best = np.full(vv.shape, np.inf)
        out = {k: np.full(vv.shape, np.nan) for k in ("power", "engine_speed", "torque",
                                                      "efficiency")}  # fmt: skip
        gear = np.full(vv.shape, -1.0)
        standing = vv < self.stop_speed
        for g in range(1, len(gb.ratios) + 1):
            md = None if gb.mass_factors is None else gb.mass_factors[g - 1] * self.vehicle.mass
            p = self._power(vv, aa, gr, md)
            f = np.maximum(gb.engine_speed(vv, g), eng.min_speed)
            f = np.where(standing, eng.min_speed, f)
            m = p / (TWO_PI * f)
            eta = eng.efficiency(f, m)
            r = np.where(p <= 0, 0.0, p / (eta * w))
            r = np.where(np.isfinite(r), r, np.inf)
            better = r < best
            best = np.where(better, r, best)
            gear = np.where(better, float(g), gear)
            for k, x in (("power", p), ("engine_speed", f), ("torque", m), ("efficiency", eta)):
                out[k] = np.where(better, x, out[k])
        gear = np.where(standing & (gear > 0), 0.0, gear)
        return {"rate": np.where(np.isfinite(best), best, np.nan), "gear": gear, **out}

    def rate(self, v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0) -> FloatArray:
        """Fuel consumption rate (l/s); NaN where not admissible."""
        return self.operating_point(v, a, grade)["rate"]

    def describe(self) -> dict[str, Any]:
        """Settings."""
        return {**super().describe(), "vehicle": self.vehicle.describe(), "fuel": self.fuel,
                "mode": self.mode, "start_stop": self.start_stop, "stop_speed": self.stop_speed,
                "specific_consumption_ml_per_kwh": (None if self.engine else
                                                    self.specific_consumption),
                "engine": None if self.engine is None else self.engine.describe(),
                "gearbox": None if self.gearbox is None else self.gearbox.describe()}  # fmt: skip


class BEVEnergy(EnergyModel):
    """Battery-electric energy demand (Treiber and Kesting 2025, sec. 23.4), W.

    With ``P = P0 + vF`` (no cut-off), ``at="plug"`` gives eq. (23.29):
    ``P / (eta_mot eta_batt^2)`` when ``P >= 0`` and ``P eta_mot`` otherwise; ``at="battery"``
    gives eq. (23.26): ``P / (eta_batt eta_mot)`` and ``P eta_batt eta_mot``. The motor
    (single gear ``transmission``, ``tire_radius``) delivers at most
    ``P_m = min(max_power, 2 pi f max_torque)``: a higher demand is not admissible (NaN), a
    stronger braking demand is recuperated only up to ``-P_m`` (friction brakes take the rest).
    Above ``max_motor_speed`` (rev/s) NaN. ``regeneration=False``: no recuperation (the battery
    still supplies ``P0``). ``motor_efficiency``: a constant or a :class:`MotorMap` (evaluated at
    the motor torque; below ``stop_speed`` the constant ``idle_efficiency`` is used).
    """

    name = "bev"
    quantity = "electricity"
    unit = "W"
    total_unit = "J"
    reference = "Treiber and Kesting (2025), sec. 23.4, eqs. (23.23)-(23.29)"

    def __init__(self, vehicle: Vehicle | None = None, *, at: str = "plug",
                 battery_efficiency: float = 0.9, motor_efficiency: float | MotorMap = 0.9,
                 transmission: float = 4.0, tire_radius: float = 0.311,
                 max_torque: float = 600.0, max_power: float = 180e3,
                 max_motor_speed: float = 140.0, regeneration: bool = True,
                 stop_speed: float = 0.1, idle_efficiency: float = 0.9) -> None:  # fmt: skip
        """Create the model."""
        if at not in ("plug", "battery"):
            raise ValueError("at must be 'plug' or 'battery'")
        effs = [battery_efficiency, idle_efficiency]
        if not isinstance(motor_efficiency, MotorMap):
            effs.append(float(motor_efficiency))
        if any(not 0 < e <= 1 for e in effs):
            raise ValueError("efficiencies must be in (0, 1]")
        if min(transmission, tire_radius, max_torque, max_power, max_motor_speed) <= 0:
            raise ValueError("drive-train values must be positive")
        self.vehicle = vehicle or VEHICLES["car_bev"]
        self.at, self.battery_efficiency = at, float(battery_efficiency)
        self.motor_efficiency = motor_efficiency
        self.transmission, self.tire_radius = float(transmission), float(tire_radius)
        self.max_torque, self.max_power = float(max_torque), float(max_power)
        self.max_motor_speed, self.regeneration = float(max_motor_speed), regeneration
        self.stop_speed, self.idle_efficiency = stop_speed, float(idle_efficiency)

    def motor_speed(self, v: ArrayLike) -> FloatArray:
        """Motor speed (rev/s), eq. (23.27)."""
        out: FloatArray = self.transmission * _f(v) / (TWO_PI * self.tire_radius)
        return out

    def operating_point(self, v: ArrayLike, a: ArrayLike,
                        grade: ArrayLike = 0.0) -> dict[str, FloatArray]:  # fmt: skip
        """``rate`` (W), ``power`` (``P0 + vF`` after limits, W), ``friction_braking`` (W, >= 0),
        ``motor_speed`` (rev/s), ``torque`` (Nm), ``motor_efficiency``.
        """  # noqa: D205
        vv, aa = (np.array(x, float) for x in np.broadcast_arrays(_f(v), _f(a)))
        veh = self.vehicle
        vf = vv * driving_resistance(vv, aa, grade, veh)
        p = veh.auxiliary_power + vf
        f = self.motor_speed(vv)
        pm = np.minimum(self.max_power, TWO_PI * f * self.max_torque)
        bad = (vf > pm * (1 + 1e-9)) | (f > self.max_motor_speed * (1 + 1e-9))
        if self.regeneration:
            limited = np.maximum(p, -pm)
        else:
            limited = veh.auxiliary_power + np.maximum(vf, 0.0)
        friction = np.maximum(limited - p, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            torque = np.where(f > 0, limited / (TWO_PI * f), 0.0)
        if isinstance(self.motor_efficiency, MotorMap):
            eta = self.motor_efficiency.efficiency(f, torque)
            eta = np.where((vv < self.stop_speed) | ~np.isfinite(eta), self.idle_efficiency, eta)
        else:
            eta = np.full(vv.shape, float(self.motor_efficiency))
        eb = self.battery_efficiency
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.at == "plug":
                rate = np.where(limited >= 0, limited / (eta * eb**2), limited * eta)
            else:
                rate = np.where(limited >= 0, limited / (eta * eb), limited * eta * eb)
        rate = np.where(bad, np.nan, rate)
        return {"rate": rate, "power": limited, "friction_braking": friction, "motor_speed": f,
                "torque": torque, "motor_efficiency": eta}  # fmt: skip

    def rate(self, v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0) -> FloatArray:
        """Electric power drawn (W, negative when recuperating); NaN where not admissible."""
        return self.operating_point(v, a, grade)["rate"]

    def describe(self) -> dict[str, Any]:
        """Settings."""
        me = self.motor_efficiency
        return {**super().describe(), "vehicle": self.vehicle.describe(), "at": self.at,
                "battery_efficiency": self.battery_efficiency,
                "motor_efficiency": me.describe() if isinstance(me, MotorMap) else float(me),
                "transmission": self.transmission, "tire_radius": self.tire_radius,
                "max_torque": self.max_torque, "max_power": self.max_power,
                "max_motor_speed": self.max_motor_speed, "regeneration": self.regeneration,
                "stop_speed": self.stop_speed, "idle_efficiency": self.idle_efficiency}  # fmt: skip


class PolynomialFuel(EnergyModel):
    """Statistical modal model, eq. (23.2): ``max(0, b0 + b1 v + b2 v^2 + b3 v^3 + b4 v a)``
    with user-supplied ``coefficients`` (in ``unit`` per s for ``v`` in m/s and ``a`` in
    m/s^2 after multiplying by ``speed_scale`` and ``acceleration_scale``). Grade is ignored.
    """  # noqa: D205

    name = "polynomial"
    reference = "Treiber and Kesting (2025), eq. (23.2)"

    def __init__(self, coefficients: Sequence[float], *, quantity: str = "fuel",
                 unit: str = "l/s", total_unit: str = "l", speed_scale: float = 1.0,
                 acceleration_scale: float = 1.0) -> None:  # fmt: skip
        """Create the model."""
        c = tuple(float(x) for x in coefficients)
        if len(c) != 5 or not all(math.isfinite(x) for x in c):
            raise ValueError("need five finite coefficients b0..b4")
        self.coefficients, self.quantity, self.unit, self.total_unit = c, quantity, unit, total_unit
        self.speed_scale, self.acceleration_scale = float(speed_scale), float(acceleration_scale)

    def rate(self, v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0) -> FloatArray:
        """Rate."""
        b = self.coefficients
        vv, aa = _f(v) * self.speed_scale, _f(a) * self.acceleration_scale
        out: FloatArray = np.maximum(0.0, b[0] + b[1] * vv + b[2] * vv**2 + b[3] * vv**3
                                     + b[4] * vv * aa)  # fmt: skip
        return np.asarray(np.broadcast_to(out, np.broadcast_shapes(vv.shape, aa.shape)), float)

    def describe(self) -> dict[str, Any]:
        """Settings."""
        return {**super().describe(), "coefficients": list(self.coefficients),
                "speed_scale": self.speed_scale,
                "acceleration_scale": self.acceleration_scale}  # fmt: skip


class VTMicroForm(EnergyModel):
    """Form of VT-micro, eq. (23.3): ``exp(sum_ij L_ij v^i a^j)`` for ``a >= 0`` and with
    ``M_ij`` for ``a < 0``; ``L`` and ``M`` are user-supplied square matrices (row ``i``: power
    of speed), applied to ``v * speed_scale`` and ``a * acceleration_scale`` (published
    coefficient tables use km/h and km/h/s: scales 3.6 and 3.6).
    """  # noqa: D205

    name = "vt_micro"
    reference = "Treiber and Kesting (2025), eq. (23.3)"

    def __init__(self, positive: ArrayLike, negative: ArrayLike, *, quantity: str = "fuel",
                 unit: str = "l/s", total_unit: str = "l", speed_scale: float = 1.0,
                 acceleration_scale: float = 1.0) -> None:  # fmt: skip
        """Create the model."""
        lp, ln = np.array(positive, float), np.array(negative, float)
        if lp.ndim != 2 or lp.shape[0] != lp.shape[1] or ln.shape != lp.shape:
            raise ValueError("positive and negative must be square matrices of one shape")
        if not (np.all(np.isfinite(lp)) and np.all(np.isfinite(ln))):
            raise ValueError("coefficients must be finite")
        self.positive, self.negative = lp, ln
        self.quantity, self.unit, self.total_unit = quantity, unit, total_unit
        self.speed_scale, self.acceleration_scale = float(speed_scale), float(acceleration_scale)

    def rate(self, v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0) -> FloatArray:
        """Rate."""
        vv, aa = np.broadcast_arrays(_f(v) * self.speed_scale, _f(a) * self.acceleration_scale)
        n = self.positive.shape[0]
        vp = np.stack([vv**i for i in range(n)], -1)
        ap = np.stack([aa**j for j in range(n)], -1)
        sp = np.einsum("...i,ij,...j->...", vp, self.positive, ap)
        sn = np.einsum("...i,ij,...j->...", vp, self.negative, ap)
        return np.asarray(np.exp(np.where(aa >= 0, sp, sn)), float)

    def describe(self) -> dict[str, Any]:
        """Settings."""
        return {**super().describe(), "positive": self.positive.tolist(),
                "negative": self.negative.tolist(), "speed_scale": self.speed_scale,
                "acceleration_scale": self.acceleration_scale}  # fmt: skip


#: Upper edges (kW/t) of the 14 vehicle-specific-power modes of Frey, Zhang and Rouphail (2008):
#: mode 1 ``VSP < -2``, mode 2 ``-2 <= VSP < 0``, ..., mode 14 ``VSP >= 39``.
FREY_VSP_EDGES: tuple[float, ...] = (-2.0, 0.0, 1.0, 4.0, 7.0, 10.0, 13.0, 16.0, 19.0, 23.0,
                                     28.0, 33.0, 39.0)  # fmt: skip


def vsp(v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0, *, rotating: float = 1.1,
        rolling: float = 0.132, drag: float = 0.000302) -> FloatArray:  # fmt: skip
    """Vehicle specific power (kW/t) of a light-duty vehicle:
    ``v (rotating a + g sin(arctan grade) + rolling) + drag v^3`` (SI form of the coefficients
    used by Frey, Zhang and Rouphail 2008; concept: Jimenez et al. 1999).
    """  # noqa: D205
    vv = _f(v)
    out: FloatArray = vv * (rotating * _f(a) + G * np.sin(np.arctan(_f(grade))) + rolling) \
        + drag * vv**3
    return out


def vsp_modes(values: ArrayLike, edges: Sequence[float] = FREY_VSP_EDGES) -> NDArray[np.int64]:
    """Mode numbers ``1 .. len(edges) + 1`` (lower edges inclusive); 0 for NaN."""
    e = np.asarray(edges, float)
    if e.ndim != 1 or e.size == 0 or np.any(np.diff(e) <= 0):
        raise ValueError("edges must be increasing")
    x = _f(values)
    m = np.searchsorted(e, x, side="right") + 1
    return np.where(np.isfinite(x), m, 0).astype(np.int64)


class VSPModal(EnergyModel):
    """Modal model by vehicle-specific-power modes: ``rates[mode - 1]`` with user-supplied rates
    (one per mode of ``edges``, in ``unit``), VSP from :func:`vsp` with ``vsp_options``.
    """  # noqa: D205

    name = "vsp_modal"
    reference = "Frey, Zhang and Rouphail (2008); VSP: Jimenez et al. (1999)"

    def __init__(self, rates: Sequence[float], *, edges: Sequence[float] = FREY_VSP_EDGES,
                 quantity: str = "fuel", unit: str = "g/s", total_unit: str = "g",
                 vsp_options: Mapping[str, float] | None = None) -> None:  # fmt: skip
        """Create the model."""
        r = np.array(rates, float)
        if r.shape != (len(edges) + 1,) or not np.all(np.isfinite(r)):
            raise ValueError(f"need {len(edges) + 1} finite rates, one per mode")
        vsp_modes(0.0, edges)
        self.rates, self.edges = r, tuple(float(x) for x in edges)
        self.quantity, self.unit, self.total_unit = quantity, unit, total_unit
        self.vsp_options = dict(vsp_options or {})

    def rate(self, v: ArrayLike, a: ArrayLike, grade: ArrayLike = 0.0) -> FloatArray:
        """Rate."""
        m = vsp_modes(vsp(v, a, grade, **self.vsp_options), self.edges)
        return np.where(m > 0, self.rates[np.maximum(m, 1) - 1], np.nan)

    def describe(self) -> dict[str, Any]:
        """Settings."""
        return {**super().describe(), "rates": self.rates.tolist(), "edges": list(self.edges),
                "vsp_options": self.vsp_options}  # fmt: skip


def _validate_model(obj: Any) -> None:
    if not isinstance(obj, type):
        raise TypeError("register an energy-model class (instances are made by energy_model)")
    for attr in ("name", "quantity", "unit", "total_unit"):
        if not isinstance(getattr(obj, attr, None), str):
            raise TypeError(f"an energy model needs a string attribute {attr!r}")
    if not callable(getattr(obj, "rate", None)) or not callable(getattr(obj, "describe", None)):
        raise TypeError("an energy model needs rate(v, a, grade) and describe()")


#: Energy and emission models: classes with ``rate(v, a, grade)`` (see :class:`EnergyModel`);
#: extend with ``ENERGY_MODELS.register`` or the entry-point group ``trajflow.energy_models``.
ENERGY_MODELS: Registry[type[EnergyModel]] = Registry(
    "energy model", "trajflow.energy_models", _validate_model)
for _cls in (PhysicsFuel, BEVEnergy, PolynomialFuel, VTMicroForm, VSPModal):
    ENERGY_MODELS._builtin(_cls.name, _cls)


def energy_model(name: str, **options: Any) -> EnergyModel:
    """An instance of the registered model ``name``."""
    return ENERGY_MODELS[name](**options)


# --------------------------------------------------------------------------- integration
@dataclass(frozen=True, eq=False)
class EnergyProfile:
    """A rate integrated over one speed profile.

    Attributes:
        t, v, a: Times (s), speeds (m/s), accelerations (m/s^2).
        rate: Rate per sample (model unit; NaN not admissible).
        cumulative: Running integral (trapezoid; ``total_unit``).
        total: Integral over the profile (NaN if any sample is not admissible and
            ``on_infeasible="nan"``).
        distance: Distance (m); duration (s); infeasible: Number of samples not admissible.
        quantity, unit, total_unit: From the model.
        settings: How it was computed (model description included).
    """

    t: FloatArray
    v: FloatArray
    a: FloatArray
    rate: FloatArray
    cumulative: FloatArray
    total: float
    distance: float
    duration: float
    infeasible: int
    quantity: str
    unit: str
    total_unit: str
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def per_km(self) -> float:
        """Total per kilometre (NaN without distance)."""
        return self.total / (self.distance / 1000.0) if self.distance > 0 else math.nan

    def describe(self) -> dict[str, Any]:
        """Totals and settings."""
        return {"total": self.total, "total_unit": self.total_unit, "per_km": self.per_km,
                "distance": self.distance, "duration": self.duration,
                "infeasible": self.infeasible, "samples": int(self.t.size),
                "quantity": self.quantity, **self.settings}  # fmt: skip


def _acceleration(t: FloatArray, v: FloatArray) -> FloatArray:
    if t.size < 2:
        return np.zeros(t.size)
    out: FloatArray = np.gradient(v, t)
    return out


def energy_profile(model: EnergyModel, t: ArrayLike, v: ArrayLike, a: ArrayLike | None = None,
                   grade: ArrayLike = 0.0, *,
                   on_infeasible: str = "nan") -> EnergyProfile:  # fmt: skip
    """Integrate ``model.rate`` over a speed profile (trapezoid rule).

    ``a``: accelerations; ``None``: ``np.gradient(v, t)`` (smooth ``v`` first).
    ``on_infeasible``: ``"nan"`` (total NaN when any sample is not admissible), ``"ignore"``
    (those samples count as zero; biased low, the count is reported) or ``"raise"``.
    """
    if on_infeasible not in ("nan", "ignore", "raise"):
        raise ValueError("on_infeasible must be 'nan', 'ignore' or 'raise'")
    tt, vv = _f(t).ravel(), _f(v).ravel()
    if tt.size != vv.size or tt.size == 0:
        raise ValueError("t and v must have the same non-zero length")
    if np.any(np.diff(tt) <= 0) or not (np.all(np.isfinite(tt)) and np.all(np.isfinite(vv))):
        raise ValueError("t must be increasing and t, v finite")
    aa = _acceleration(tt, vv) if a is None else np.broadcast_to(_f(a), tt.shape).astype(float)
    rate = np.asarray(model.rate(vv, aa, np.broadcast_to(_f(grade), tt.shape)), float)
    bad = ~np.isfinite(rate)
    n_bad = int(bad.sum())
    if n_bad and on_infeasible == "raise":
        raise ValueError(f"{n_bad} samples are not admissible for {model.name!r}")
    r = np.where(bad, 0.0, rate) if on_infeasible == "ignore" else rate
    dt = np.diff(tt)
    cum = np.r_[0.0, np.cumsum(0.5 * (r[1:] + r[:-1]) * dt)]
    dist = float(np.sum(0.5 * (vv[1:] + vv[:-1]) * dt))
    return EnergyProfile(tt, vv, aa, rate, cum, float(cum[-1]), dist, float(tt[-1] - tt[0]),
                         n_bad, model.quantity, model.unit, model.total_unit,
                         {"model": model.describe(), "on_infeasible": on_infeasible,
                          "acceleration": "given" if a is not None else "gradient",
                          "rule": "trapezoid"})  # fmt: skip


@dataclass(frozen=True, eq=False)
class TrajectoryEnergy:
    """Per road user totals of :func:`trajectory_energy` (arrays aligned with ``uid``)."""

    uid: NDArray[np.int64]
    duration: FloatArray
    distance: FloatArray
    total: FloatArray
    infeasible: NDArray[np.int64]
    quantity: str
    total_unit: str
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def per_km(self) -> FloatArray:
        """Totals per kilometre."""
        with np.errstate(divide="ignore", invalid="ignore"):
            out: FloatArray = np.where(self.distance > 0, self.total / (self.distance / 1000.0),
                                       np.nan)  # fmt: skip
        return out

    def sum(self) -> float:
        """Total over all road users (NaN if any is NaN)."""
        return float(np.sum(self.total))

    def rows(self) -> list[dict[str, Any]]:
        """One dict per road user."""
        pk = self.per_km
        return [{"uid": int(u), "duration": float(d), "distance": float(x), "total": float(c),
                 "per_km": float(p), "infeasible": int(n)}
                for u, d, x, c, p, n in zip(self.uid, self.duration, self.distance, self.total,
                                            pk, self.infeasible, strict=True)]  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Totals and settings."""
        return {"road_users": int(self.uid.size), "total": self.sum(),
                "total_unit": self.total_unit, "distance": float(self.distance.sum()),
                "infeasible": int(self.infeasible.sum()), "quantity": self.quantity,
                **self.settings}  # fmt: skip


def trajectory_energy(traj: Any, model: EnergyModel, *, grade: float | str = 0.0,
                      acceleration: str | None = None, uids: ArrayLike | None = None,
                      kinds: Sequence[str] | None = None, on_infeasible: str = "nan",
                      min_samples: int = 2) -> TrajectoryEnergy:  # fmt: skip
    """:func:`energy_profile` of each road user of :class:`~trajflow.trajectories.Trajectories`.

    Speed is ``|v| = hypot(vx, vy)``; ``acceleration``: name of an extra column, else the
    gradient of the speed; ``grade``: a constant or the name of an extra column. Road users with
    fewer than ``min_samples`` samples are skipped (counted in the settings).
    """
    from trajflow.flow.edie import _keep

    keep = _keep(traj, uids, kinds)
    t, uid = np.asarray(traj.t, float), np.asarray(traj.uid)
    speed = np.hypot(np.asarray(traj.vx, float), np.asarray(traj.vy, float))
    acc = None if acceleration is None else np.asarray(traj.column(acceleration), float)
    gr = (np.asarray(traj.column(grade), float) if isinstance(grade, str)
          else np.full(t.size, float(grade)))  # fmt: skip
    out: dict[str, list[Any]] = {k: [] for k in ("uid", "duration", "distance", "total", "bad")}
    skipped = 0
    for u in np.unique(uid[keep]):
        idx = np.flatnonzero(keep & (uid == u))
        idx = idx[np.argsort(t[idx], kind="stable")]
        if idx.size < max(min_samples, 2):
            skipped += 1
            continue
        p = energy_profile(model, t[idx], speed[idx], None if acc is None else acc[idx],
                           gr[idx], on_infeasible=on_infeasible)  # fmt: skip
        for k, x in (("uid", u), ("duration", p.duration), ("distance", p.distance),
                     ("total", p.total), ("bad", p.infeasible)):  # fmt: skip
            out[k].append(x)
    return TrajectoryEnergy(np.asarray(out["uid"], np.int64), np.asarray(out["duration"], float),
                            np.asarray(out["distance"], float), np.asarray(out["total"], float),
                            np.asarray(out["bad"], np.int64), model.quantity, model.total_unit,
                            {"model": model.describe(), "on_infeasible": on_infeasible,
                             "acceleration": acceleration or "gradient",
                             "grade": grade, "skipped": skipped, "speed": "|v|"})  # fmt: skip


# --------------------------------------------------------------------------- cycle factors
def cycle_factors(t: ArrayLike, v: ArrayLike, grade: ArrayLike | None = None, *,
                  speed_classes: Sequence[float] = (0.0, 25.0, 50.0, 75.0, 100.0, 125.0),
                  stop_speed: float = 0.1, acceleration_threshold: float = 0.1,
                  grade_threshold: float = 0.05) -> dict[str, Any]:  # fmt: skip
    """Speed-profile factors of a driving cycle (Treiber and Kesting 2025, Table 23.1).

    Computed on the intervals between samples (speed at the interval midpoint, acceleration
    ``dv/dt`` of the interval, weight = interval duration), so piecewise-linear profiles are
    exact. Returns duration (s), distance (m), mean and standard deviation of speed (m/s),
    fractions of time in the ``speed_classes`` (lower edges in km/h, last class open), standing
    fraction (``v < stop_speed``), time fraction, mean and standard deviation of accelerations
    (``a > acceleration_threshold``) and decelerations (``a < -threshold``), the number of
    acceleration-deceleration cycles (an acceleration phase followed by a deceleration phase,
    cruising in between ignored) and per km, the relative positive acceleration
    ``RPA = sum v_mid max(dv, 0) / x`` and the positive kinetic energy
    ``PKE = sum max(d(v^2), 0) / x`` (m/s^2), and with ``grade`` the time fraction above
    ``grade_threshold``.
    """
    tt, vv = _f(t).ravel(), _f(v).ravel()
    if tt.size < 2 or tt.size != vv.size or np.any(np.diff(tt) <= 0):
        raise ValueError("need at least two samples with increasing t")
    edges = np.asarray(speed_classes, float)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("speed_classes must be increasing")
    dt, dv = np.diff(tt), np.diff(vv)
    vm, am = 0.5 * (vv[1:] + vv[:-1]), dv / np.diff(tt)
    dur, dist = float(dt.sum()), float(np.sum(vm * dt))
    mean_v = dist / dur
    sd_v = float(np.sqrt(np.sum(dt * (vm - mean_v) ** 2) / dur))
    cls = np.searchsorted(edges, vm * 3.6, side="right") - 1
    labels = [f"{edges[i]:g}-{edges[i + 1]:g}" if i + 1 < edges.size else f">{edges[i]:g}"
              for i in range(edges.size)]  # fmt: skip
    frac = {lab: float(dt[cls == i].sum() / dur) for i, lab in enumerate(labels)}

    def _ms(sel: NDArray[np.bool_]) -> tuple[float, float, float]:
        w = dt[sel]
        if w.sum() == 0:
            return 0.0, math.nan, math.nan
        m = float(np.sum(w * am[sel]) / w.sum())
        return float(w.sum() / dur), m, float(np.sqrt(np.sum(w * (am[sel] - m) ** 2) / w.sum()))

    acc, dec = am > acceleration_threshold, am < -acceleration_threshold
    phase = np.where(acc, 1, np.where(dec, -1, 0))
    ph = phase[phase != 0]
    cycles = int(np.sum((ph[:-1] == 1) & (ph[1:] == -1))) if ph.size > 1 else 0
    fa, ma, sa = _ms(acc)
    fd, md, sd = _ms(dec)
    out: dict[str, Any] = {
        "duration": dur, "distance": dist, "mean_speed": mean_v, "std_speed": sd_v,
        "speed_class_fractions": frac,
        "standing_fraction": float(dt[vm < stop_speed].sum() / dur),
        "acceleration_fraction": fa, "mean_acceleration": ma, "std_acceleration": sa,
        "deceleration_fraction": fd, "mean_deceleration": md, "std_deceleration": sd,
        "cycles": cycles, "cycles_per_km": cycles / (dist / 1000) if dist > 0 else math.nan,
        "rpa": float(np.sum(vm * np.maximum(dv, 0))) / dist if dist > 0 else math.nan,
        "pke": float(np.sum(np.maximum(np.diff(vv**2), 0))) / dist if dist > 0 else math.nan,
        "settings": {"speed_classes_kmh": edges.tolist(), "stop_speed": stop_speed,
                     "acceleration_threshold": acceleration_threshold},
    }  # fmt: skip
    if grade is not None:
        g = np.broadcast_to(_f(grade), tt.shape)
        gm = 0.5 * (g[1:] + g[:-1])
        out["steep_uphill_fraction"] = float(dt[gm > grade_threshold].sum() / dur)
        out["settings"]["grade_threshold"] = grade_threshold
    return out


# --------------------------------------------------------------------------- CO2
def co2_from_fuel(litres: ArrayLike, fuel: str = "gasoline") -> FloatArray:
    """CO2 (kg) from fuel burnt (l): 2.39 kg/l gasoline, 2.69 kg/l Diesel (sec. 23.1.3)."""
    if fuel not in FUELS:
        raise ValueError(f"fuel must be one of {sorted(FUELS)}")
    out: FloatArray = _f(litres) * FUELS[fuel]["co2"]
    return out


def co2_from_electricity(joules: ArrayLike, intensity: float) -> FloatArray:
    """CO2 (kg) from electric energy drawn (J) and a carbon ``intensity`` (kg/kWh) that the user
    states for the grid and year in question (no default).
    """  # noqa: D205
    if not (math.isfinite(intensity) and intensity >= 0):
        raise ValueError("intensity must be a finite non-negative kg/kWh")
    out: FloatArray = _f(joules) / KWH * intensity
    return out
