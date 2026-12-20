r"""Benchmark scenarios for car-following models, with a registry and common metrics.

A scenario is a synthetic leader and an initial follower state (:class:`Scenario`); a factory
``(dt=0.1) -> Scenario`` is registered in :data:`SCENARIOS` (entry-point group
``trajflow.cf_scenarios``; conformance: :func:`trajflow.testing.check_cf_scenario`). The same
scenarios run for every model (:func:`run_scenarios`), so models are compared on identical
situations. Built-in scenarios (illustrative values, SI units):

============  ===================================================================  ========
name          leader                                                               follower
============  ===================================================================  ========
free_start    far ahead (10 km) at 60 m/s: a free road                             at rest
start         at rest 4 m ahead, accelerates at 1.5 m/s^2 from t = 2 s to 15 m/s   at rest
stop          at 20 m/s, 40 m ahead, brakes at 4 m/s^2 from t = 5 s to a stop      20 m/s
approach      a standing obstacle 250 m ahead                                      25 m/s
cut_in        at 20 m/s appears 10 m ahead                                         25 m/s
stop_and_go   speed ``7.5 (1 - cos(2 pi t / 40))`` (0 to 15 m/s), 5 m ahead        at rest
============  ===================================================================  ========

Metrics (:func:`scenario_metrics`): collision and its time, smallest gap, smallest time to
collision ``gap / (v - v_l)`` over closing samples, largest acceleration and braking, largest
absolute jerk (finite differences of the applied accelerations), final gap and speed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import LeaderInput, Simulation
from trajflow.registry import Registry
from trajflow.summary import Describable

__all__ = ["SCENARIOS", "Scenario", "run_scenarios", "scenario_metrics"]


@dataclass(frozen=True)
class Scenario(Describable):
    """Leader and initial follower state.

    Attributes:
        name: Scenario name.
        leader: Leader rear and speed on the scenario's grid.
        x0: Initial follower front position (m).
        v0: Initial follower speed (m/s).
        description: One line.
        settings: Values that define the scenario.
    """

    name: str
    leader: LeaderInput
    x0: float
    v0: float
    description: str
    settings: dict[str, Any] = field(default_factory=dict)


def _leader(t: Any, v: Any, x_start: float) -> LeaderInput:
    vv = np.asarray(v, float)
    x = x_start + np.r_[0.0, np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(t))]
    return LeaderInput(t, x, vv)


def _grid(duration: float, dt: float) -> Any:
    if not dt > 0:
        raise ValueError("dt must be > 0")
    return dt * np.arange(int(round(duration / dt)) + 1)


def free_start(dt: float = 0.1) -> Scenario:
    """Start from rest on a free road (60 s)."""
    t = _grid(60.0, dt)
    return Scenario("free_start", _leader(t, np.full(t.size, 60.0), 10_000.0), 0.0, 0.0,
                    "start from rest on a free road", {"duration": 60.0, "dt": dt})


def start(dt: float = 0.1) -> Scenario:
    """Queue discharge: the leader pulls away from 4 m ahead (40 s)."""
    t = _grid(40.0, dt)
    v = np.clip(1.5 * (t - 2.0), 0.0, 15.0)
    return Scenario("start", _leader(t, v, 4.0), 0.0, 0.0, "leader starts from rest",
                    {"gap": 4.0, "a_lead": 1.5, "v_final": 15.0, "duration": 40.0, "dt": dt})


def stop(dt: float = 0.1) -> Scenario:
    """The leader brakes to a stop (40 s)."""
    t = _grid(40.0, dt)
    v = np.clip(20.0 - 4.0 * (t - 5.0), 0.0, 20.0)
    return Scenario("stop", _leader(t, v, 40.0), 0.0, 20.0, "leader brakes to a stop",
                    {"gap": 40.0, "b_lead": 4.0, "v": 20.0, "duration": 40.0, "dt": dt})


def approach(dt: float = 0.1) -> Scenario:
    """Approach to a standing obstacle 250 m ahead at 25 m/s (60 s)."""
    t = _grid(60.0, dt)
    return Scenario("approach", _leader(t, np.zeros(t.size), 250.0), 0.0, 25.0,
                    "approach to a standing obstacle",
                    {"gap": 250.0, "v": 25.0, "duration": 60.0, "dt": dt})


def cut_in(dt: float = 0.1) -> Scenario:
    """A slower leader cuts in 10 m ahead (40 s)."""
    t = _grid(40.0, dt)
    return Scenario("cut_in", _leader(t, np.full(t.size, 20.0), 10.0), 0.0, 25.0,
                    "slower leader cuts in at a short gap",
                    {"gap": 10.0, "v_lead": 20.0, "v": 25.0, "duration": 40.0, "dt": dt})


def stop_and_go(dt: float = 0.1) -> Scenario:
    """Leader oscillating between standstill and 15 m/s with a 40 s period (160 s)."""
    t = _grid(160.0, dt)
    v = 7.5 * (1.0 - np.cos(2.0 * np.pi * t / 40.0))
    return Scenario("stop_and_go", _leader(t, v, 5.0), 0.0, 0.0, "stop-and-go leader",
                    {"gap": 5.0, "v_max": 15.0, "period": 40.0, "duration": 160.0, "dt": dt})


def _validate(obj: Any) -> None:
    if not callable(obj):
        raise TypeError(f"{obj!r} is not a scenario factory (a callable (dt=...) -> Scenario)")


#: Scenario factories by name; extend with ``SCENARIOS.register`` or the entry-point group
#: ``trajflow.cf_scenarios``.
SCENARIOS: Registry[Callable[..., Scenario]] = Registry(
    "car-following scenario", "trajflow.cf_scenarios", _validate
)
for _fn in (free_start, start, stop, approach, cut_in, stop_and_go):
    SCENARIOS._builtin(_fn.__name__, _fn)


def scenario_metrics(sim: Simulation, leader: LeaderInput) -> dict[str, Any]:
    """Metrics of a simulation in a scenario (see the module docstring)."""
    closing = sim.v - leader.v
    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where((closing > 0) & (sim.gap > 0), sim.gap / closing, np.inf)
    a = np.asarray(sim.a, float)
    dt = leader.dt
    jerk = np.abs(np.diff(a[:-1])) / dt if a.size > 2 else np.zeros(1)
    return {"collided": bool(sim.collided), "t_collision": float(sim.t_collision),
            "min_gap": float(np.min(sim.gap)), "min_ttc": float(np.min(ttc)),
            "max_acceleration": float(np.max(a)), "max_deceleration": float(-np.min(a)),
            "max_abs_jerk": float(np.max(jerk)) if jerk.size else 0.0,
            "final_gap": float(sim.gap[-1]), "final_speed": float(sim.v[-1])}  # fmt: skip


def run_scenarios(models: Sequence[Any], scenarios: Sequence[str] | None = None, *,
                  params: Any = None, dt: float = 0.1) -> list[dict[str, Any]]:  # fmt: skip
    """Run every model in every scenario; one row of metrics per (model, scenario).

    Args:
        models: Model names, classes or instances.
        scenarios: Scenario names (default all registered).
        params: ``None`` (defaults), one mapping for a single model, or
            ``{model name: mapping}``.
        dt: Grid step of the scenarios (s).
    """
    from trajflow.behavior.car_following.analysis import _inst

    names = list(SCENARIOS) if scenarios is None else list(scenarios)
    insts = [_inst(m) for m in models]
    rows: list[dict[str, Any]] = []
    for m in insts:
        if params is None:
            p = None
        elif isinstance(params, Mapping) and set(params) <= set(m.param_names()):
            p = params
        elif isinstance(params, Mapping):
            p = params.get(m.name)
        else:
            raise TypeError("params must be None or a mapping")
        for sname in names:
            sc = SCENARIOS[sname](dt=dt)
            sim = m.simulate(sc.leader, sc.x0, sc.v0, p)
            rows.append({"model": m.name, "scenario": sc.name, **scenario_metrics(sim, sc.leader)})
    return rows
