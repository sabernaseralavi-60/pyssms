r"""More car-following models: FVDM, GHR, IIDM, ACC, Krauss, Van Aerde, nonlinear Newell.

Conventions (gap, speeds, signs, update schemes) are those of :mod:`.base`; every model is
registered in :data:`~.models.MODELS` and works with :mod:`.analysis`, :mod:`.simulation`,
:mod:`.scenarios` and :mod:`trajflow.fitting` like the models of :mod:`.models`. Defaults are
illustrative values, not calibrated ones; bounds are wide search ranges.

* :class:`FVDM` (Jiang, Wu and Zhu, 2001): OVM plus a linear reaction to the speed difference.
* :class:`GHR` (Gazis, Herman and Rothery, 1961): the stimulus-response family
  ``a = c v^m (v_l - v) / s^l``; ``m = l = 0`` is the linear model of Chandler, Herman and
  Montroll (1958). It has no unique equilibrium (every gap is an equilibrium at equal speeds),
  so :func:`.analysis.equilibrium_gap` and :func:`.analysis.fact_sheet` refuse it.
* :class:`IIDM` (Treiber and Kesting, 2013): improved IDM with equilibrium gap ``s0 + vT`` and
  no deceleration below ``v0`` on a free road.
* :class:`ACC` (Kesting, Treiber and Helbing, 2010): IDM blended with the constant-acceleration
  heuristic (CAH), with coolness ``c``.
* :class:`Krauss` (Krauss, 1998): safe-speed map with random dawdling; stochastic, seeded.
* :class:`VanAerde` (Van Aerde, 1995; Rakha and Crowther, 2002): speed map on Van Aerde's
  single-regime steady-state relation with an acceleration limit.
* :class:`NewellNonlinear` (Newell, 1961): delayed exponential optimal-velocity map.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import (
    CarFollowingModel,
    LeaderInput,
    Param,
    Simulation,
    _finish,
)
from trajflow.behavior.car_following.models import IDM, MODELS, OVM
from trajflow.geometry import FloatArray

__all__ = ["ACC", "FVDM", "GHR", "IIDM", "Krauss", "NewellNonlinear", "VanAerde"]


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


class FVDM(CarFollowingModel):
    r"""Full Velocity Difference Model.

    .. math::
        a = \frac{V(s) - v}{\tau} + \lambda\,(v_l - v)

    with the optimal-velocity function ``V`` of :class:`~.models.OVM` (``V(0) = 0``,
    ``V(inf) = v0``). ``lambda = 0`` gives the OVM. Jiang et al. used ``1/tau = 0.41 /s`` and
    ``lambda = 0.5 /s`` (the defaults) with a different ``V``. The linear string-stability
    condition is ``V'(s) <= 1/(2 tau) + lambda`` (checked in the tests against
    :func:`.analysis.linear_stability`).
    """

    name = "FVDM"
    reference = (
        "Jiang, R., Wu, Q., Zhu, Z. (2001). Full velocity difference model for a car-following "
        "theory. Physical Review E 64(1), 017101."
    )
    params = (
        Param("v0", "m/s", 120 / 3.6, 1.0, 70.0, "free-road (desired) speed"),
        Param("tau", "s", 1 / 0.41, 0.05, 10.0, "speed adaptation time (1 / sensitivity)"),
        Param("delta_s", "m", 8.0, 0.5, 50.0, "transition width of V(s)"),
        Param("beta", "-", 1.5, 0.0, 5.0, "form factor of V(s)"),
        Param("lam", "1/s", 0.5, 0.0, 3.0, "sensitivity to the speed difference"),
    )

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        out: FloatArray = (OVM._v_opt(gap, p) - v) / p["tau"] + p["lam"] * (v_lead - v)
        return out


class GHR(CarFollowingModel):
    r"""Gazis-Herman-Rothery (GM) stimulus-response family.

    .. math::
        a = \mathrm{clip}\Big(c\,\frac{v^m\,(v_l - v)}{s^l},\; -b_{max},\; a_{max}\Big)

    The unit of ``c`` is ``m^(l-m) s^(m-1)``. Special cases: ``m = l = 0`` (Chandler, Herman and
    Montroll, 1958, sensitivity ``c`` in 1/s; default ``c = 0.37 /s`` is of the order they
    report), ``m = 0, l = 1`` (Gazis, Herman and Potts, 1959; Greenberg's equilibrium). The
    original reacts after a delay: use the reaction time of :mod:`.simulation`. The clipping to
    ``[-b_max, a_max]`` is not part of the original model; it keeps simulations bounded at small
    gaps (set the bounds large to switch it off in effect).

    The model has **no unique equilibrium** (``a(s, v, v) = 0`` for every gap) and no desired
    speed (a free road gives ``a = 0``): the equilibrium methods raise :class:`ValueError`.
    """

    name = "GHR"
    reference = (
        "Gazis, D.C., Herman, R., Rothery, R.W. (1961). Nonlinear follow-the-leader models of "
        "traffic flow. Operations Research 9(4), 545-567."
    )
    params = (
        Param("c", "m^(l-m) s^(m-1)", 0.37, 0.01, 100.0, "sensitivity"),
        Param("m", "-", 0.0, 0.0, 2.0, "speed exponent"),
        Param("l", "-", 0.0, 0.0, 3.0, "gap exponent"),
        Param("a_max", "m/s^2", 3.0, 0.1, 10.0, "upper clip of the acceleration"),
        Param("b_max", "m/s^2", 9.0, 0.1, 15.0, "lower clip (braking, positive)"),
    )

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            raw = p["c"] * np.power(v, p["m"]) * (v_lead - v) / np.power(gap, p["l"])
        raw = np.where(np.isnan(raw), 0.0, raw)
        out: FloatArray = np.clip(raw, -p["b_max"], p["a_max"])
        return out

    def equilibrium_gap(self, v: ArrayLike, params: Mapping[str, float] | None = None
                        ) -> FloatArray:  # fmt: skip
        """Refused: every gap is an equilibrium."""
        raise ValueError("GHR has no unique equilibrium gap (a(s, v, v) = 0 for every s)")

    def equilibrium_speed(self, gap: ArrayLike, params: Mapping[str, float] | None = None
                          ) -> FloatArray:  # fmt: skip
        """Refused: every speed is an equilibrium."""
        raise ValueError("GHR has no unique equilibrium speed (a(s, v, v) = 0 for every v)")


class IIDM(IDM):
    r"""Improved Intelligent Driver Model (IDM parameters and defaults).

    With ``z = s^*(v, v - v_l) / s`` (``s^*`` of :class:`~.models.IDM`) and the free-road
    acceleration ``a_f = a [1 - (v/v_0)^\delta]`` for ``v <= v0``,
    ``a_f = -b [1 - (v_0/v)^{a\delta/b}]`` above:

    * ``v <= v0``: ``a (1 - z^2)`` if ``z >= 1``, else ``a_f (1 - z^{2a/a_f})``;
    * ``v > v0``: ``a_f + a (1 - z^2)`` if ``z >= 1``, else ``a_f``.

    The equilibrium gap is ``s0 + vT`` below ``v0`` (closed forms below), and a vehicle below
    ``v0`` with ``z < 1`` never decelerates.
    """

    name = "IIDM"
    reference = (
        "Treiber, M., Kesting, A. (2013). Traffic Flow Dynamics: Data, Models and Simulation. "
        "Springer, Berlin (improved IDM)."
    )

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        a, b, v0, d = p["a"], p["b"], p["v0"], p["delta"]
        s_star = p["s0"] + np.maximum(0.0, v * p["T"] + v * (v - v_lead) / (2 * np.sqrt(a * b)))
        z = s_star / gap
        below = v <= v0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            af = np.where(below, a * (1 - (v / v0) ** d),
                          -b * (1 - (v0 / np.maximum(v, 1e-12)) ** (a * d / b)))  # fmt: skip
            expo = 2 * a / np.maximum(af, 1e-300)
            zpow = np.where(z < 1, np.power(np.minimum(z, 1.0), expo), 1.0)
            low = np.where(z >= 1, a * (1 - z * z), af * (1 - zpow))
            high = np.where(z >= 1, af + a * (1 - z * z), af)
        out: FloatArray = np.where(below, low, high)
        return out

    def equilibrium_gap(self, v: ArrayLike, params: Mapping[str, float] | None = None
                        ) -> FloatArray:  # fmt: skip
        """``s0 + v T`` (m) for ``v < v0``; ``inf`` at and above ``v0``."""
        p = self.check(params)
        vv = _f(v)
        out: FloatArray = np.where(vv < p["v0"], p["s0"] + vv * p["T"], np.inf)
        return out

    def equilibrium_speed(self, gap: ArrayLike, params: Mapping[str, float] | None = None
                          ) -> FloatArray:  # fmt: skip
        """``min(v0, max(0, (s - s0) / T))`` (m/s)."""
        p = self.check(params)
        out: FloatArray = np.clip((_f(gap) - p["s0"]) / p["T"], 0.0, p["v0"])
        return out


class ACC(IDM):
    r"""ACC model: IDM blended with the constant-acceleration heuristic (CAH).

    .. math::
        a = \begin{cases} a_{IDM} & a_{IDM} \ge a_{CAH} \\
            (1-c)\,a_{IDM} + c\,[a_{CAH} + b \tanh((a_{IDM} - a_{CAH}) / b)] & \text{else}
            \end{cases}

    The model interface has no leader acceleration, so the CAH is used with a leader that does
    not accelerate (``a_l = 0``, hence ``min(a_l, a) = 0``); it then reduces to
    ``a_CAH = -max(v - v_l, 0)^2 / (2 s)``. ``c = 0`` is the IDM. The equilibrium is the IDM's
    (``a_CAH = 0 = a_IDM`` there).
    """

    name = "ACC"
    reference = (
        "Kesting, A., Treiber, M., Helbing, D. (2010). Enhanced intelligent driver model to "
        "access the impact of driving strategies on traffic capacity. Philosophical "
        "Transactions of the Royal Society A 368, 4585-4605."
    )
    params = (*IDM.params, Param("c", "-", 0.99, 0.0, 1.0, "coolness factor"))

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        a_idm = IDM._acceleration(self, gap, v, v_lead, p)
        a_cah = -(np.maximum(v - v_lead, 0.0) ** 2) / (2 * gap)
        c, b = p["c"], p["b"]
        blend = (1 - c) * a_idm + c * (a_cah + b * np.tanh((a_idm - a_cah) / b))
        out: FloatArray = np.where(a_idm >= a_cah, a_idm, blend)
        return out


class Krauss(CarFollowingModel):
    r"""Krauss (1998) stochastic safe-speed model (``update = "map"``, the leader's step ``dt``).

    .. math::
        v_{safe} = v_l + \frac{g - v_l \tau}{(v + v_l)/(2b) + \tau},\quad
        v_{des} = \min(v_{max},\; v + a\,dt,\; v_{safe}),\quad
        v' = \max(0,\; v_{des} - \varepsilon\,a\,dt\,\eta)

    with ``g = s - s0`` (clear gap minus the minimum gap), ``eta`` uniform on ``[0, 1)``
    (dawdling) and the position update ``x' = x + v' dt`` (Krauss' update, as in SUMO's
    default). ``eps = 0`` is deterministic. The random numbers come from
    ``numpy.random.default_rng(seed)`` with the instance's ``seed``, so every call with the same
    seed gives the same run; ``seed=None`` draws fresh numbers. The equilibrium methods describe
    the deterministic part: ``s_e(v) = s0 + v tau`` below ``v_max``. ``a`` is the finite
    difference of the speeds.
    """

    name = "Krauss"
    reference = (
        "Krauss, S. (1998). Microscopic Modeling of Traffic Flow: Investigation of Collision "
        "Free Vehicle Dynamics. PhD thesis, University of Cologne; DLR report 98-08."
    )
    params = (
        Param("v_max", "m/s", 120 / 3.6, 1.0, 70.0, "maximum (desired) speed"),
        Param("a", "m/s^2", 2.6, 0.1, 6.0, "acceleration"),
        Param("b", "m/s^2", 4.5, 0.5, 10.0, "deceleration"),
        Param("tau", "s", 1.0, 0.1, 3.0, "reaction (safety) time"),
        Param("s0", "m", 2.5, 0.0, 10.0, "minimum gap"),
        Param("eps", "-", 0.5, 0.0, 1.0, "dawdling (driver imperfection)"),
    )
    update = "map"

    def __init__(self, seed: int | None = 0) -> None:
        """Seed of the dawdling (``None``: not reproducible)."""
        self.seed = seed

    def __repr__(self) -> str:
        """Model name and seed."""
        return f"Krauss(seed={self.seed!r})"

    def equilibrium_gap(self, v: ArrayLike, params: Mapping[str, float] | None = None
                        ) -> FloatArray:  # fmt: skip
        """``s0 + v tau`` (m) for ``v < v_max``; ``inf`` at and above (deterministic part)."""
        p = self.check(params)
        vv = _f(v)
        out: FloatArray = np.where(vv < p["v_max"], p["s0"] + vv * p["tau"], np.inf)
        return out

    def equilibrium_speed(self, gap: ArrayLike, params: Mapping[str, float] | None = None
                          ) -> FloatArray:  # fmt: skip
        """``min(v_max, max(0, (s - s0) / tau))`` (m/s)."""
        p = self.check(params)
        out: FloatArray = np.clip((_f(gap) - p["s0"]) / p["tau"], 0.0, p["v_max"])
        return out

    def simulate(
        self, leader: LeaderInput, x0: float, v0: float,
        params: Mapping[str, float] | None = None, scheme: str = "native",
    ) -> Simulation:  # fmt: skip
        """Run the map on the leader's grid (see the class)."""
        p = self.check(params)
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        rng = np.random.default_rng(self.seed)
        n, dt = leader.t.size, leader.dt
        eta = rng.random(n - 1)
        x, v = np.empty(n), np.empty(n)
        x[0], v[0] = float(x0), float(v0)
        for k in range(n - 1):
            vl, g = leader.v[k], leader.x_rear[k] - x[k] - p["s0"]
            v_safe = vl + (g - vl * p["tau"]) / ((v[k] + vl) / (2 * p["b"]) + p["tau"])
            v_des = min(p["v_max"], v[k] + p["a"] * dt, v_safe)
            v[k + 1] = max(0.0, v_des - p["eps"] * p["a"] * dt * eta[k])
            x[k + 1] = x[k] + v[k + 1] * dt
        a = np.r_[np.diff(v) / dt, 0.0]
        a[-1] = a[-2]
        return _finish(self.name, p, "native", leader, x, v, a)

    def _v_des(self, gap: FloatArray, v: FloatArray, vl: FloatArray, dt: float,
               p: Mapping[str, float]) -> FloatArray:  # fmt: skip
        g = gap - p["s0"]
        v_safe = vl + (g - vl * p["tau"]) / ((v + vl) / (2 * p["b"]) + p["tau"])
        out: FloatArray = np.minimum(np.minimum(p["v_max"], v + p["a"] * dt), v_safe)
        return out

    def next_speed(self, gap: ArrayLike, v: ArrayLike, v_lead: ArrayLike, dt: float,
                   params: Mapping[str, float] | None = None) -> FloatArray:  # fmt: skip
        r"""Expected next speed over the dawdling, from the state at one step (vectorised).

        With ``u = v_des`` and ``w = eps a dt``: ``u - w/2`` if ``u >= w``; ``u^2 / (2w)`` if
        ``0 < u < w`` (the clip at 0); ``0`` if ``u <= 0``; ``max(0, u)`` if ``w = 0``.
        """
        p = self.check(params)
        u = self._v_des(_f(gap), _f(v), _f(v_lead), float(dt), p)
        w = p["eps"] * p["a"] * float(dt)
        if w <= 0:
            return np.maximum(u, 0.0)
        out: FloatArray = np.where(u >= w, u - w / 2, np.where(u > 0, u * u / (2 * w), 0.0))
        return out

    def transition_logpdf(self, v_next: ArrayLike, gap: ArrayLike, v: ArrayLike,
                          v_lead: ArrayLike, dt: float, sigma: float,
                          params: Mapping[str, float] | None = None) -> FloatArray:  # fmt: skip
        r"""Log density of an observed next speed ``y = v' + e``, ``e ~ N(0, sigma^2)``.

        ``v' = max(0, u - w eta)`` with ``u = v_des``, ``w = eps a dt`` and ``eta`` uniform: a
        uniform part on ``[max(0, u - w), max(0, u)]`` of density ``1/w`` and a point mass
        ``P0 = min(1, max(0, 1 - u/w))`` at 0, each convolved with the normal error:
        ``p(y) = P0 phi_s(y) + [Phi((y - lo)/s) - Phi((y - hi)/s)] / w``. ``w = 0`` gives the
        normal density around ``max(0, u)``. ``sigma`` (m/s) must be ``> 0``.
        """
        from scipy.special import log_ndtr, ndtr

        if not sigma > 0:
            raise ValueError("sigma must be > 0")
        p = self.check(params)
        y = _f(v_next)
        u = self._v_des(_f(gap), _f(v), _f(v_lead), float(dt), p)
        w = p["eps"] * p["a"] * float(dt)
        s = float(sigma)
        if w <= 1e-12:
            z = (y - np.maximum(u, 0.0)) / s
            out0: FloatArray = -0.5 * z * z - np.log(s * np.sqrt(2 * np.pi))
            return out0
        hi = np.maximum(u, 0.0)
        lo = np.maximum(u - w, 0.0)
        p0 = np.clip(1.0 - u / w, 0.0, 1.0)
        za, zb = (y - lo) / s, (y - hi) / s
        # Phi(za) - Phi(zb) = exp(log Phi(za)) * (1 - exp(log Phi(zb) - log Phi(za))), stable
        la, lb = log_ndtr(za), log_ndtr(zb)
        diff = np.where(za > 0, ndtr(-zb) - ndtr(-za), np.exp(la) * -np.expm1(lb - la))
        dens = p0 * np.exp(-0.5 * (y / s) ** 2) / (s * np.sqrt(2 * np.pi)) + diff / w
        with np.errstate(divide="ignore"):
            out: FloatArray = np.log(np.maximum(dens, 1e-300))
        return out


def _speed_map_finish(model: CarFollowingModel, p: Mapping[str, float], leader: LeaderInput,
                      x: FloatArray, v: FloatArray) -> Simulation:  # fmt: skip
    a = np.r_[np.diff(v) / leader.dt, 0.0]
    a[-1] = a[-2]
    return _finish(model.name, p, "native", leader, x, v, a)


class VanAerde(CarFollowingModel):
    r"""Van Aerde steady-state car-following as a speed map (``update = "map"``).

    Steady state (spacing ``h = s + L``, front to front):

    .. math::
        h = c_1 + \frac{c_2}{v_f - v} + c_3 v

    with ``v_c = rc v_f``, ``kj = 1 / (s_jam + L)``, ``m = (2 v_c - v_f) / (v_f - v_c)^2``,
    ``c2 = 1 / (kj (m + 1/v_f))`` and ``c1 = m c2`` (Van Aerde's conditions ``V(kj) = 0`` and
    maximal flow at ``v_c``), and ``c3 >= 0`` as a parameter; the capacity follows as
    ``qc = v_c / h(v_c)`` (:meth:`capacity`). Parameterising by ``rc`` in ``[0.5, 0.95]`` and
    ``c3 >= 0`` instead of ``(vc, qc)`` makes every point of the search box a valid, monotone
    relation; with ``(vf, vc, qc, kj)`` from :meth:`fd_params` the equilibrium fundamental diagram
    of this model with vehicle length ``L`` is :class:`trajflow.flow.fd.VanAerde`. The map on the
    leader's grid is ``v' = max(0, min(V_e(s), v + a_max dt))`` and ``x' = x + (v + v') dt / 2``:
    the driver adopts the steady-state speed of the current gap, limited only by the acceleration
    ``a_max`` (braking is not limited, as in the steady-state car-following of the INTEGRATION
    model). ``a`` is the finite difference of the speeds.
    """

    name = "VanAerde"
    reference = (
        "Van Aerde, M. (1995). Single regime speed-flow-density relationship for congested and "
        "uncongested highways. 74th TRB Annual Meeting; Rakha, H., Crowther, B. (2002). "
        "Comparison of Greenshields, Pipes, and Van Aerde car-following and traffic stream "
        "models. Transportation Research Record 1802, 248-262."
    )
    params = (
        Param("vf", "m/s", 30.0, 5.0, 60.0, "free-flow speed"),
        Param("rc", "-", 0.8, 0.5, 0.95, "speed at capacity / free-flow speed"),
        Param("c3", "s", 1.2, 0.0, 3.0, "Van Aerde's c3 (time per unit speed)"),
        Param("s_jam", "m", 2.0, 0.5, 10.0, "clear gap at jam density"),
        Param("length", "m", 5.0, 2.0, 20.0, "leader length (spacing = gap + length)"),
        Param("a_max", "m/s^2", 2.0, 0.1, 6.0, "acceleration limit"),
    )
    update = "map"

    @classmethod
    def constants(cls, params: Mapping[str, float] | None = None) -> tuple[float, float, float]:
        """``(c1, c2, c3)`` in spacing terms (m, m^2/s, s)."""
        p = cls.check(params)
        vf, vc = p["vf"], p["rc"] * p["vf"]
        kj = 1 / (p["s_jam"] + p["length"])
        m = (2 * vc - vf) / (vf - vc) ** 2
        c2 = 1 / (kj * (m + 1 / vf))
        return m * c2, c2, p["c3"]

    @classmethod
    def capacity(cls, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(kc, qc)``: density (veh/m) and flow (veh/s) at capacity."""
        p = cls.check(params)
        c1, c2, c3 = cls.constants(p)
        vc = p["rc"] * p["vf"]
        h = c1 + c2 / (p["vf"] - vc) + c3 * vc
        return 1 / h, vc / h

    @classmethod
    def fd_params(cls, params: Mapping[str, float] | None = None) -> dict[str, float]:
        """``vf, vc, qc, kj`` of :class:`trajflow.flow.fd.VanAerde` for the same relation."""
        p = cls.check(params)
        return {"vf": p["vf"], "vc": p["rc"] * p["vf"], "qc": cls.capacity(p)[1],
                "kj": 1 / (p["s_jam"] + p["length"])}  # fmt: skip

    def equilibrium_gap(self, v: ArrayLike, params: Mapping[str, float] | None = None
                        ) -> FloatArray:  # fmt: skip
        """``c1 + c2/(vf - v) + c3 v - L`` (m) for ``0 <= v < vf``; ``inf`` at and above."""
        p = self.check(params)
        c1, c2, c3 = self.constants(p)
        vv = _f(v)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = c1 + c2 / (p["vf"] - vv) + c3 * vv - p["length"]
        out: FloatArray = np.where(vv < p["vf"], g, np.inf)
        return out

    def equilibrium_speed(self, gap: ArrayLike, params: Mapping[str, float] | None = None
                          ) -> FloatArray:  # fmt: skip
        """Root in ``[0, vf)`` of the steady-state relation (closed form; 0 below ``s_jam``)."""
        p = self.check(params)
        return self._ve(_f(gap), p)

    def _ve(self, gap: FloatArray, p: Mapping[str, float]) -> FloatArray:
        c1, c2, c3 = self.constants(p)
        vf = p["vf"]
        u = np.minimum(gap, 1e9) + p["length"] - c1
        bb = u + c3 * vf
        cc = u * vf - c2
        with np.errstate(invalid="ignore", divide="ignore"):
            v = 2 * cc / (bb + np.sqrt(np.maximum(bb * bb - 4 * c3 * cc, 0.0)))
        out: FloatArray = np.clip(np.where(gap <= p["s_jam"], 0.0, v), 0.0, vf)
        return out

    def simulate(
        self, leader: LeaderInput, x0: float, v0: float,
        params: Mapping[str, float] | None = None, scheme: str = "native",
    ) -> Simulation:  # fmt: skip
        """Run the speed map on the leader's grid (see the class)."""
        p = self.check(params)
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        n, dt = leader.t.size, leader.dt
        x, v = np.empty(n), np.empty(n)
        x[0], v[0] = float(x0), float(v0)
        for k in range(n - 1):
            ve = float(self._ve(np.array(leader.x_rear[k] - x[k]), p))
            v[k + 1] = max(0.0, min(ve, v[k] + p["a_max"] * dt))
            x[k + 1] = x[k] + 0.5 * (v[k] + v[k + 1]) * dt
        return _speed_map_finish(self, p, leader, x, v)

    def next_speed(self, gap: ArrayLike, v: ArrayLike, v_lead: ArrayLike, dt: float,
                   params: Mapping[str, float] | None = None) -> FloatArray:  # fmt: skip
        """Next speed of the map from the state at one step (vectorised; ``v_lead`` unused)."""
        p = self.check(params)
        out: FloatArray = np.maximum(0.0, np.minimum(self._ve(_f(gap), p),
                                                     _f(v) + p["a_max"] * float(dt)))
        return out


class NewellNonlinear(CarFollowingModel):
    r"""Newell's (1961) nonlinear car-following model as a delay map (``update = "map"``).

    .. math::
        v(t + T) = V(s(t)),\qquad V(s) = v_0\,\big[1 - e^{-\lambda (s - d)/v_0}\big]
        \ (s > d),\quad V(s) = 0\ (s \le d)

    with the clear gap ``s``, jam gap ``d`` and ``lambda = V'(d)`` (1/s). On the leader's grid,
    ``v_{k+1} = V(s(t_{k+1} - T))`` with ``s`` linearly interpolated between past samples (before
    the start, the initial gap; a delay shorter than the step uses the current gap, so the
    effective delay is at least ``dt``) and ``x' = x + (v + v') dt / 2``. Not to be confused with
    :class:`~.models.Newell` (Newell's 2002 simplified, piecewise-linear model).
    """

    name = "NewellNonlinear"
    reference = (
        "Newell, G.F. (1961). Nonlinear effects in the dynamics of car following. Operations "
        "Research 9(2), 209-229."
    )
    params = (
        Param("v0", "m/s", 30.0, 1.0, 70.0, "maximum (desired) speed"),
        Param("lam", "1/s", 0.8, 0.05, 5.0, "slope of V(s) at the jam gap"),
        Param("d", "m", 2.0, 0.0, 10.0, "jam gap"),
        Param("T", "s", 1.0, 0.0, 3.0, "delay"),
    )
    update = "map"

    @staticmethod
    def _v(gap: FloatArray, p: Mapping[str, float]) -> FloatArray:
        out: FloatArray = np.where(
            gap > p["d"], p["v0"] * (1 - np.exp(-p["lam"] * (gap - p["d"]) / p["v0"])), 0.0
        )
        return out

    def equilibrium_gap(self, v: ArrayLike, params: Mapping[str, float] | None = None
                        ) -> FloatArray:  # fmt: skip
        """``d - (v0/lam) ln(1 - v/v0)`` (m) below ``v0``; ``inf`` at and above."""
        p = self.check(params)
        vv = _f(v)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = p["d"] - p["v0"] / p["lam"] * np.log1p(-vv / p["v0"])
        out: FloatArray = np.where(vv < p["v0"], g, np.inf)
        return out

    def equilibrium_speed(self, gap: ArrayLike, params: Mapping[str, float] | None = None
                          ) -> FloatArray:  # fmt: skip
        """``V(s)`` (m/s)."""
        return self._v(_f(gap), self.check(params))

    def simulate(
        self, leader: LeaderInput, x0: float, v0: float,
        params: Mapping[str, float] | None = None, scheme: str = "native",
    ) -> Simulation:  # fmt: skip
        """Run the delay map on the leader's grid (see the class)."""
        p = self.check(params)
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        n, dt = leader.t.size, leader.dt
        lag = p["T"] / dt
        x, v, s = np.empty(n), np.empty(n), np.empty(n)
        x[0], v[0] = float(x0), float(v0)
        s[0] = leader.x_rear[0] - x[0]
        for k in range(n - 1):
            q = k + 1 - lag  # fractional index of t_{k+1} - T
            if q >= k:
                sq = s[k]
            elif q <= 0:
                sq = s[0]
            else:
                i = int(np.floor(q))
                f = q - i
                sq = (1 - f) * s[i] + f * s[i + 1]
            v[k + 1] = float(self._v(np.array(sq), p))
            x[k + 1] = x[k] + 0.5 * (v[k] + v[k + 1]) * dt
            s[k + 1] = leader.x_rear[k + 1] - x[k + 1]
        return _speed_map_finish(self, p, leader, x, v)


for _cls in (FVDM, GHR, IIDM, ACC, Krauss, VanAerde, NewellNonlinear):
    MODELS._builtin(_cls.name.lower(), _cls)
