r"""Four car-following models: IDM, Gipps, Newell, OVM.

Conventions (gap, speeds, signs, update schemes) are those of :mod:`.base`. The defaults are the
illustrative values of each model's reference, not calibrated values; the bounds are wide search
ranges for calibration, not claims about real drivers.

* :class:`IDM` (Treiber, Hennecke and Helbing, 2000): acceleration model.
* :class:`OVM` (Bando et al., 1995), with an optimal-velocity function normalised so that
  ``V(0) = 0`` and ``V(inf) = v0``: acceleration model.
* :class:`Gipps` (Gipps, 1981): native speed map with step ``tau``.
* :class:`Newell` (Newell, 2002): native position map (shift of the leader's trajectory) with a
  free-flow branch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import (
    CarFollowingModel,
    LeaderInput,
    Param,
    Simulation,
    _finish,
    validate_model_class,
)
from trajflow.geometry import FloatArray
from trajflow.registry import Registry

__all__ = ["IDM", "MODELS", "OVM", "Gipps", "Newell", "get_model"]


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


class IDM(CarFollowingModel):
    r"""Intelligent Driver Model.

    .. math::
        a = a_{max}\left[1 - (v/v_0)^\delta - (s^*/s)^2\right],\quad
        s^* = s_0 + \max\left(0,\; vT + \frac{v\,(v - v_l)}{2\sqrt{a_{max} b}}\right)

    with ``s`` the clear gap. Defaults: Treiber, Hennecke and Helbing (2000), Table 1. The
    ``max(0, .)`` follows Treiber and Kesting (2013, Sect. 11.3).
    """

    name = "IDM"
    reference = (
        "Treiber, M., Hennecke, A., Helbing, D. (2000). Congested traffic states in empirical "
        "observations and microscopic simulations. Physical Review E 62(2), 1805-1824."
    )
    params: ClassVar[tuple[Param, ...]] = (
        Param("v0", "m/s", 120 / 3.6, 1.0, 70.0, "desired speed"),
        Param("T", "s", 1.6, 0.1, 5.0, "safe time headway"),
        Param("s0", "m", 2.0, 0.0, 10.0, "minimum (jam) gap"),
        Param("a", "m/s^2", 0.73, 0.1, 6.0, "maximum acceleration"),
        Param("b", "m/s^2", 1.67, 0.1, 10.0, "comfortable deceleration"),
        Param("delta", "-", 4.0, 1.0, 10.0, "acceleration exponent"),
    )

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        s, vv, vl = gap, v, v_lead
        s_star = p["s0"] + np.maximum(
            0.0, vv * p["T"] + vv * (vv - vl) / (2.0 * np.sqrt(p["a"] * p["b"]))
        )
        out: FloatArray = p["a"] * (1.0 - (vv / p["v0"]) ** p["delta"] - (s_star / s) ** 2)
        return out

    def equilibrium_gap(
        self, v: ArrayLike, params: Mapping[str, float] | None = None
    ) -> FloatArray:
        """Gap (m) at which a follower at speed ``v`` behind a leader at ``v`` has a = 0.

        ``inf`` for ``v >= v0`` (no equilibrium behind a leader at or above the desired speed).
        """
        p = self.check(params)
        vv = _f(v)
        r = 1.0 - (vv / p["v0"]) ** p["delta"]
        with np.errstate(divide="ignore", invalid="ignore"):
            out: FloatArray = np.where(r > 0, (p["s0"] + vv * p["T"]) / np.sqrt(np.abs(r)),
                                       np.inf)
        return out


class OVM(CarFollowingModel):
    r"""Optimal Velocity Model.

    .. math::
        a = \frac{V(s) - v}{\tau},\quad
        V(s) = v_0\,\frac{\tanh(s/\Delta s - \beta) + \tanh\beta}{1 + \tanh\beta}

    ``s`` is the clear gap (Bando et al. used the headway between positions). The
    normalisation by ``1 + tanh(beta)`` makes ``v0`` the speed on a free road; it is the form of
    Treiber and Kesting (2013, Sect. 10.7) with their ``v0`` replaced by
    ``2 v0 / (1 + tanh beta)``. Defaults are illustrative (``tau = 1/a`` with Bando's
    sensitivity ``a = 2 /s``; ``Delta s = 8 m``, ``beta = 1.5`` as in Treiber and Kesting).
    The model can produce collisions for slow relaxation (large ``tau``).
    """

    name = "OVM"
    reference = (
        "Bando, M., Hasebe, K., Nakayama, A., Shibata, A., Sugiyama, Y. (1995). Dynamical model "
        "of traffic congestion and numerical simulation. Physical Review E 51(2), 1035-1042."
    )
    params = (
        Param("v0", "m/s", 120 / 3.6, 1.0, 70.0, "free-road (desired) speed"),
        Param("tau", "s", 0.5, 0.05, 10.0, "speed adaptation time (1 / sensitivity)"),
        Param("delta_s", "m", 8.0, 0.5, 50.0, "transition width of V(s)"),
        Param("beta", "-", 1.5, 0.0, 5.0, "form factor of V(s)"),
    )

    def optimal_velocity(
        self, gap: ArrayLike, params: Mapping[str, float] | None = None
    ) -> FloatArray:
        """V(s) (m/s)."""
        return self._v_opt(_f(gap), self.check(params))

    @staticmethod
    def _v_opt(gap: FloatArray, p: Mapping[str, float]) -> FloatArray:
        tb = np.tanh(p["beta"])
        out: FloatArray = p["v0"] * (np.tanh(gap / p["delta_s"] - p["beta"]) + tb) / (1 + tb)
        return out

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        out: FloatArray = (self._v_opt(gap, p) - v) / p["tau"]  # v_lead is not used
        return out


class Gipps(CarFollowingModel):
    r"""Gipps (1981) model: speed after one reaction time ``tau``.

    .. math::
        v(t+\tau) = \max\Big(0, \min\big(
            v + 2.5\,a\,\tau\,(1 - v/V)\sqrt{0.025 + v/V},\;
            -b\tau + \sqrt{b^2\tau^2 + b\,[2(s - s_0) - v\tau + v_l^2/\hat b]}\big)\Big)

    with decelerations ``b`` and ``b_hat`` taken as positive numbers (Gipps writes them
    negative), ``s`` the clear gap and ``s0`` the margin of the effective leader size
    (``s_{n-1}`` minus the leader's length). A negative radicand gives a safe speed of 0.
    Defaults: Gipps' simulation values (a = 1.7, V = 20 m/s, tau = 2/3 s, b = 2a,
    b_hat = max(3, (b + 3) / 2)).

    **Update** (``update = "map"``): the model's own step ``tau``. :meth:`simulate` advances on
    the grid ``t0 + k tau`` with the leader interpolated linearly (:meth:`LeaderInput.at`), the
    position by ``(v + v') tau / 2`` (constant acceleration over the step), and interpolates
    position and speed linearly back onto the leader's grid. :meth:`acceleration` returns
    ``(v(t+tau) - v) / tau``, the constant acceleration of that step.
    """

    name = "Gipps"
    reference = (
        "Gipps, P.G. (1981). A behavioural car-following model for computer simulation. "
        "Transportation Research Part B 15(2), 105-111."
    )
    params = (
        Param("a", "m/s^2", 1.7, 0.1, 6.0, "maximum acceleration"),
        Param("b", "m/s^2", 3.4, 0.5, 10.0, "most severe braking the follower undertakes"),
        Param("V", "m/s", 20.0, 1.0, 70.0, "desired speed"),
        Param("tau", "s", 2.0 / 3.0, 0.1, 3.0, "reaction time (and update step)"),
        Param("s0", "m", 2.0, 0.0, 10.0, "safety margin of the effective leader size"),
        Param("b_hat", "m/s^2", 3.2, 0.5, 10.0, "follower's estimate of the leader's braking"),
    )
    update = "map"

    def next_speed(
        self, gap: ArrayLike, v: ArrayLike, v_lead: ArrayLike,
        params: Mapping[str, float] | None = None,
    ) -> FloatArray:  # fmt: skip
        """Speed after one step ``tau`` (m/s)."""
        return self._next(_f(gap), _f(v), _f(v_lead), self.check(params))

    @staticmethod
    def _next(s: FloatArray, vv: FloatArray, vl: FloatArray, p: Mapping[str, float]) -> FloatArray:
        a, b, big_v, tau = p["a"], p["b"], p["V"], p["tau"]
        r = vv / big_v
        v_free = vv + 2.5 * a * tau * (1.0 - r) * np.sqrt(np.maximum(0.025 + r, 0.0))
        rad = b * b * tau * tau + b * (2.0 * (s - p["s0"]) - vv * tau + vl * vl / p["b_hat"])
        v_safe = np.where(rad > 0, -b * tau + np.sqrt(np.maximum(rad, 0.0)), 0.0)
        out: FloatArray = np.maximum(0.0, np.minimum(v_free, v_safe))
        return out

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        out: FloatArray = (self._next(gap, v, v_lead, p) - v) / p["tau"]
        return out

    def simulate(
        self, leader: LeaderInput, x0: float, v0: float,
        params: Mapping[str, float] | None = None, scheme: str = "native",
    ) -> Simulation:  # fmt: skip
        """Run on the model's own step and interpolate onto the leader's grid (see the class)."""
        p = self.check(params)
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        tau, t0, t1 = p["tau"], leader.t[0], leader.t[-1]
        m = int(np.ceil((t1 - t0) / tau)) + 1
        tg = t0 + tau * np.arange(m)
        xl, vl = leader.at(tg)
        xs, vs = np.empty(m), np.empty(m)
        xs[0], vs[0] = float(x0), float(v0)
        for k in range(m - 1):
            vn = float(self._next(np.array(xl[k] - xs[k]), np.array(vs[k]), np.array(vl[k]), p))
            xs[k + 1] = xs[k] + 0.5 * (vs[k] + vn) * tau
            vs[k + 1] = vn
        x = np.interp(leader.t, tg, xs)
        v = np.interp(leader.t, tg, vs)
        a_step = np.r_[np.diff(vs) / tau, 0.0]
        idx = np.minimum(((leader.t - t0) / tau + 1e-9).astype(int), m - 1)
        a = a_step[idx]
        return _finish(self.name, p, "native", leader, x, v, a)


class Newell(CarFollowingModel):
    r"""Newell (2002) simplified car-following model with a free-flow branch.

    .. math::
        x(t + dt) = \min\big(x(t) + v_{free}\,dt,\; x_{rear,l}(t + dt - \tau) - \delta\big)

    The follower's trajectory is the leader's rear trajectory shifted by ``tau`` in time and
    ``delta`` in space (``delta`` here is the clear jam gap, Newell's ``d`` minus the leader's
    length), unless driving at ``v_free`` keeps it further back. Leader positions before the
    first sample are extrapolated at the first speed (:meth:`LeaderInput.at`).

    **Update** (``update = "map"``): positions on the leader's grid; ``v`` and ``a`` are finite
    differences of the simulated positions (``v[0] = v0``). There is no acceleration form.
    """

    name = "Newell"
    reference = (
        "Newell, G.F. (2002). A simplified car-following theory: a lower order model. "
        "Transportation Research Part B 36(3), 195-205."
    )
    params = (
        Param("v_free", "m/s", 120 / 3.6, 1.0, 70.0, "free-flow speed"),
        Param("tau", "s", 1.0, 0.0, 5.0, "time shift (wave travel time per vehicle)"),
        Param("delta", "m", 2.0, 0.0, 20.0, "space shift (clear jam gap)"),
    )
    update = "map"

    def equilibrium_gap(
        self, v: ArrayLike, params: Mapping[str, float] | None = None
    ) -> FloatArray:
        """``delta + v tau`` (m) for ``v < v_free``; ``inf`` at and above ``v_free``."""
        p = self.check(params)
        vv = _f(v)
        out: FloatArray = np.where(vv < p["v_free"], p["delta"] + vv * p["tau"], np.inf)
        return out

    def equilibrium_speed(
        self, gap: ArrayLike, params: Mapping[str, float] | None = None
    ) -> FloatArray:
        """``min(v_free, max(0, (s - delta) / tau))`` (m/s); a step at ``delta`` if ``tau = 0``."""
        p = self.check(params)
        s = _f(gap)
        if p["tau"] == 0:
            out: FloatArray = np.where(s >= p["delta"], p["v_free"], 0.0)
            return out
        out = np.clip((s - p["delta"]) / p["tau"], 0.0, p["v_free"])
        return out

    def simulate(
        self, leader: LeaderInput, x0: float, v0: float,
        params: Mapping[str, float] | None = None, scheme: str = "native",
    ) -> Simulation:  # fmt: skip
        """Run the position map on the leader's grid (see the class)."""
        p = self.check(params)
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        n, dt = leader.t.size, leader.dt
        bound, _ = leader.at(leader.t - p["tau"])
        bound = bound - p["delta"]
        x = np.empty(n)
        x[0] = float(x0)
        for k in range(n - 1):
            x[k + 1] = max(min(x[k] + p["v_free"] * dt, bound[k + 1]), x[k])  # no reversing
        v = np.r_[float(v0), np.diff(x) / dt]
        a = np.r_[np.diff(v) / dt, 0.0]
        a[-1] = a[-2] if n > 2 else 0.0
        return _finish(self.name, p, "native", leader, x, v, a)


#: Car-following models by name (case-insensitive); extend with ``MODELS.register`` or the
#: entry-point group ``trajflow.car_following`` (see :mod:`trajflow.registry`).
MODELS: Registry[type[CarFollowingModel]] = Registry(
    "car-following model", "trajflow.car_following", validate_model_class
)
for _cls in (IDM, Gipps, Newell, OVM):
    MODELS._builtin(_cls.name.lower(), _cls)


def get_model(name: str) -> CarFollowingModel:
    """A model instance by name (case-insensitive), built-in or registered."""
    return MODELS[name]()
