r"""Analysis of car-following models: equilibrium, fundamental diagram, stability, fact sheet.

Everything here works for **any** model of :data:`~.models.MODELS` through the model interface
of :mod:`.base`; nothing is specific to a built-in model.

**Equilibrium.** In a homogeneous stationary state every vehicle drives at speed ``v`` behind a
leader at ``v`` with the gap ``s_e(v)``, where the acceleration vanishes:
``a(s_e(v), v, v) = 0``. :func:`equilibrium_gap` and its inverse :func:`equilibrium_speed`
``V_e(s)`` use the model's own closed forms when it defines methods ``equilibrium_gap(v,
params)`` / ``equilibrium_speed(gap, params)`` (IDM, Newell) and otherwise solve the equation by
bisection on the acceleration form (``_acceleration``). The bisection assumes, as for every
built-in model, that the equilibrium acceleration increases with the gap and decreases with the
speed; a model for which this fails must provide the closed forms. ``s_e(v) = inf`` for speeds
the model never keeps behind a leader (at or above its desired speed).

**Fundamental diagram** (micro-macro coupling; Treiber and Kesting 2025, ch. 11; Ni 2026,
chs. 13-16). With vehicles of length ``L``, density ``k = 1 / (s + L)``, speed ``V_e(s)`` and
flow ``q = k V_e(s)`` (:func:`equilibrium_fd`). :meth:`EquilibriumFD.points` turns it into
:class:`~trajflow.flow.fd.FDPoints`, so that any FD model of :data:`~trajflow.flow.fd.FD_MODELS`
can be fitted to the FD of a car-following model.

**Linear stability** (:func:`linear_stability`; Treiber and Kesting 2025, ch. 16). With the
partial derivatives of ``a(s, v, v_l)`` at the equilibrium, ``f_s``, ``f_v``, ``f_l``
(central differences), a small speed perturbation of the leader ``v_l = v + e^{\lambda t}``
passes to the follower with the transfer function

.. math::
    G(\lambda) = \frac{E\,(f_s + \lambda f_l)}{\lambda^2 - E\,\lambda f_v + E f_s},
    \qquad E = e^{-\lambda T_r},

where ``T_r`` is a reaction time (all inputs delayed, as in :mod:`.simulation`). *Local*
stability (a single follower behind a leader at constant speed returns to equilibrium) means no
root of ``\lambda^2 e^{\lambda T_r} - f_v \lambda + f_s`` in the closed right half-plane; for
``T_r = 0`` that is ``f_s > 0`` and ``f_v < 0``; for ``T_r > 0`` the roots are counted with the
argument principle along the imaginary axis. *String* stability means ``|G(i\omega)| \le 1`` for
all frequencies: for ``T_r = 0`` exactly ``f_v^2 - f_l^2 - 2 f_s \ge 0`` (derived from
``|f_s + i\omega f_l|^2 \le |f_s - \omega^2 - i\omega f_v|^2``); this long-wave coefficient is
the same with a reaction time, which then acts at higher frequencies, so the gain is also
scanned on a frequency grid (``max_gain``). The analysis is in continuous time: the update
scheme and step of a simulation are not part of it, and for models with a native discrete
update (Gipps) it concerns the continuous approximation of their acceleration form. Models
without an acceleration form (Newell) are analysed by simulation
(:func:`platoon_response`).

**Stability diagram** (:func:`stability_diagram`): the analysis along the equilibrium curve, with
the density ranges where the flow is string-unstable.

**Fact sheet** (:func:`fact_sheet`; after the model fact sheets of Treiber and Kesting 2025,
sect. 11.6): desired speed, jam gap and density, time gap, capacity and critical density from the
equilibrium; maximum acceleration, braking and stopping gap from the benchmark scenarios
(:mod:`.scenarios`); string-stable speeds where an acceleration form exists. Every quantity is
measured on the model by a stated rule, so the sheet of a user's model is comparable with the
built-in ones.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import CarFollowingModel
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = [
    "FREE_GAP",
    "EquilibriumFD",
    "FactSheet",
    "LinearStability",
    "PlatoonResponse",
    "StabilityDiagram",
    "desired_speed",
    "equilibrium_fd",
    "equilibrium_gap",
    "equilibrium_speed",
    "fact_sheet",
    "has_acceleration",
    "linear_stability",
    "platoon_response",
    "stability_diagram",
    "transfer_function",
]

#: Gap (m) standing for a free road (no leader in sight).
FREE_GAP = 1e5
_V_MAX = 200.0  # upper bracket of speeds (m/s)
_ITER = 200


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


def _inst(model: Any) -> CarFollowingModel:
    from trajflow.behavior.car_following.models import MODELS

    if isinstance(model, str):
        return MODELS[model]()
    if isinstance(model, type):
        if not issubclass(model, CarFollowingModel):
            raise TypeError(f"{model!r} is not a car-following model class")
        return model()
    if not isinstance(model, CarFollowingModel):
        raise TypeError(f"{model!r} is not a car-following model")
    return model


def has_acceleration(model: Any) -> bool:
    """Whether the model has an acceleration form ``a(s, v, v_l)`` (``_acceleration``)."""
    m = _inst(model)
    return type(m)._acceleration is not CarFollowingModel._acceleration


def _acc(m: CarFollowingModel, s: FloatArray, v: FloatArray, vl: FloatArray,
         p: Mapping[str, float]) -> FloatArray:  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out: FloatArray = np.asarray(m._acceleration(s, v, vl, p), dtype=float)
    return out


def equilibrium_gap(model: Any, v: ArrayLike, params: Mapping[str, float] | None = None
                    ) -> FloatArray:  # fmt: skip
    """Equilibrium gap ``s_e(v)`` (m) at speeds ``v`` (m/s; ``inf`` where none exists).

    Uses the model's ``equilibrium_gap`` method if it has one, else bisection of
    ``a(s, v, v) = 0`` over ``0 <= s <= FREE_GAP`` (see the module docstring).
    """
    m = _inst(model)
    p = m.check(params)
    vv = _f(v)
    if np.any(vv < 0) or not np.isfinite(vv).all():
        raise ValueError("speeds must be finite and >= 0")
    own = getattr(m, "equilibrium_gap", None)
    if callable(own):
        out = _f(own(vv, p))
        return np.where(np.isfinite(out), out, np.inf)
    if not has_acceleration(m):
        raise TypeError(f"{m.name}: no acceleration form and no equilibrium_gap method")
    flat: FloatArray = vv.ravel()
    lo: FloatArray = np.zeros(flat.size)
    hi: FloatArray = np.full(flat.size, FREE_GAP)
    r_lo = _acc(m, lo, flat, flat, p)
    r_hi = _acc(m, hi, flat, flat, p)
    for _ in range(_ITER):
        mid = 0.5 * (lo + hi)
        pos = _acc(m, mid, flat, flat, p) >= 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    res = 0.5 * (lo + hi)
    res = np.where(r_lo >= 0, 0.0, res)
    res = np.where(r_hi < 0, np.inf, res)
    return res.reshape(vv.shape)


def equilibrium_speed(model: Any, gap: ArrayLike, params: Mapping[str, float] | None = None
                      ) -> FloatArray:  # fmt: skip
    """Equilibrium speed ``V_e(s)`` (m/s) at gaps ``s`` (m; ``s <= 0`` gives 0).

    Uses the model's ``equilibrium_speed`` method if it has one, else bisection of
    ``a(s, v, v) = 0`` over ``0 <= v <= 200`` m/s.
    """
    m = _inst(model)
    p = m.check(params)
    ss = _f(gap)
    if np.isnan(ss).any():
        raise ValueError("gaps must not be NaN")
    own = getattr(m, "equilibrium_speed", None)
    if callable(own):
        return _f(own(ss, p))
    if not has_acceleration(m):
        raise TypeError(f"{m.name}: no acceleration form and no equilibrium_speed method")
    flat: FloatArray = np.minimum(ss.ravel(), FREE_GAP)
    lo: FloatArray = np.zeros(flat.size)
    hi: FloatArray = np.full(flat.size, _V_MAX)
    r0 = _acc(m, flat, lo, lo, p)
    for _ in range(_ITER):
        mid = 0.5 * (lo + hi)
        pos = _acc(m, flat, mid, mid, p) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    res = np.where((r0 <= 0) | (flat <= 0), 0.0, 0.5 * (lo + hi))
    return res.reshape(ss.shape)


def desired_speed(model: Any, params: Mapping[str, float] | None = None) -> float:
    """Speed (m/s) kept on a free road: ``V_e(FREE_GAP)``."""
    return float(equilibrium_speed(model, FREE_GAP, params))


# ---------------------------------------------------------------- fundamental diagram


@dataclass(frozen=True)
class EquilibriumFD(Describable):
    """Fundamental diagram of a car-following model (equilibrium states, by density).

    Attributes:
        gap: Equilibrium gap ``s`` (m), decreasing.
        density: ``1 / (s + length)`` (veh/m), increasing (the first point is ``k = 0``).
        speed: ``V_e(s)`` (m/s).
        flow: ``k V_e`` (veh/s).
        length: Vehicle length (m).
        model: Model name.
        params: Parameters used.
        source: The model instance (used by :attr:`capacity`).
    """

    gap: FloatArray
    density: FloatArray
    speed: FloatArray
    flow: FloatArray
    length: float
    model: str
    params: Mapping[str, float]
    source: Any = field(default=None, repr=False, compare=False)

    @property
    def free_speed(self) -> float:
        """Speed at ``k -> 0`` (m/s)."""
        return float(self.speed[0])

    @property
    def jam_density(self) -> float:
        """Density at standstill ``1 / (s_e(0) + L)`` (veh/m)."""
        return float(self.density[-1])

    @property
    def capacity(self) -> tuple[float, float]:
        """``(k_c, q_c)``: critical density (veh/m) and capacity (veh/s).

        Refined by golden section on the gap around the largest tabulated flow.
        """
        i = int(np.argmax(self.flow))
        lo = float(self.gap[min(i + 1, self.gap.size - 1)])
        hi = float(self.gap[max(i - 1, 1)]) if i > 0 else float(self.gap[1])
        lo, hi = min(lo, hi), max(lo, hi)

        def q(s: float) -> float:
            m = self.source if self.source is not None else self.model
            return float(equilibrium_speed(m, s, self.params)) / (s + self.length)

        g = (math.sqrt(5) - 1) / 2
        for _ in range(80):
            c, d = hi - g * (hi - lo), lo + g * (hi - lo)
            if q(c) >= q(d):
                hi = d
            else:
                lo = c
        s = 0.5 * (lo + hi)
        best = (1.0 / (s + self.length), q(s))
        tab = (float(self.density[i]), float(self.flow[i]))
        return best if best[1] >= tab[1] else tab

    def speed_at(self, density: ArrayLike) -> FloatArray:
        """``V(k)`` (m/s) by linear interpolation of the table (NaN beyond jam density)."""
        k = _f(density)
        out = np.interp(k, self.density, self.speed)
        out = np.where((k < 0) | (k > self.density[-1] * (1 + 1e-12)), np.nan, out)
        return out

    def points(self, k_max: float | None = None) -> Any:
        """The table as :class:`~trajflow.flow.fd.FDPoints` (``k > 0`` up to ``k_max``)."""
        from trajflow.flow.fd import FDPoints

        keep = self.density > 0
        if k_max is not None:
            keep &= self.density <= k_max
        return FDPoints.from_arrays(self.density[keep], speed=self.speed[keep],
                                    settings={"source": "car-following equilibrium",
                                              "model": self.model, "params": dict(self.params),
                                              "length": self.length})  # fmt: skip


def equilibrium_fd(model: Any, params: Mapping[str, float] | None = None, *,
                   length: float = 5.0, n: int = 400, gap_max: float = 2000.0
                   ) -> EquilibriumFD:  # fmt: skip
    """Equilibrium FD of a car-following model (see the module docstring).

    Args:
        model: Model name, class or instance.
        params: Model parameters (defaults filled in).
        length: Vehicle length ``L`` (m).
        n: Number of gaps, spaced geometrically above the jam gap up to ``gap_max``.
        gap_max: Largest finite gap (m); the point ``k = 0`` (free road) is added.
    """
    m = _inst(model)
    p = m.check(params)
    if not (length >= 0 and n >= 10 and gap_max > 0):
        raise ValueError("need length >= 0, n >= 10 and gap_max > 0")
    s_jam = float(equilibrium_gap(m, 0.0, p))
    if not math.isfinite(s_jam):
        raise ValueError(f"{m.name}: no equilibrium at standstill")
    if length + s_jam <= 0:
        raise ValueError("length + jam gap must be > 0")
    s = s_jam + np.r_[np.geomspace(gap_max, 1e-4, n - 1), 0.0]
    v = equilibrium_speed(m, s, p)
    v[-1] = 0.0
    k = 1.0 / (s + length)
    v_free = desired_speed(m, p)
    s = np.r_[np.inf, s]
    k = np.r_[0.0, k]
    v = np.r_[v_free, v]
    return EquilibriumFD(s, k, v, k * v, float(length), m.name, p, m)


# ---------------------------------------------------------------- linear stability


@dataclass(frozen=True)
class LinearStability(Describable):
    """Linear stability of the equilibrium at one speed (see the module docstring).

    Attributes:
        speed: Equilibrium speed (m/s).
        gap: Equilibrium gap (m).
        f_s: ``da/ds`` (1/s^2).
        f_v: ``da/dv`` (1/s).
        f_l: ``da/dv_l`` (1/s).
        reaction_time: ``T_r`` (s).
        local_stable: No characteristic root with ``Re >= 0``.
        long_wave: ``f_v^2 - f_l^2 - 2 f_s`` (1/s^2; ``>= 0`` for long-wave string stability).
        max_gain: Largest ``|G(i omega)|`` on the frequency grid.
        omega_max: Frequency of ``max_gain`` (rad/s).
        string_stable: Locally stable, ``long_wave >= 0`` and ``max_gain <= 1 + 1e-6``.
        model: Model name.
        params: Parameters used.
    """

    speed: float
    gap: float
    f_s: float
    f_v: float
    f_l: float
    reaction_time: float
    local_stable: bool
    long_wave: float
    max_gain: float
    omega_max: float
    string_stable: bool
    model: str
    params: Mapping[str, float]


def _partials(m: CarFollowingModel, s: float, v: float, p: Mapping[str, float],
              rel: float) -> tuple[float, float, float]:  # fmt: skip
    def a(si: float, vi: float, vli: float) -> float:
        return float(_acc(m, np.array(si), np.array(vi), np.array(vli), p))

    hs, hv = rel * max(s, 1.0), rel * max(v, 1.0)
    f_s = (a(s + hs, v, v) - a(s - hs, v, v)) / (2 * hs)
    if v - hv >= 0:
        f_v = (a(s, v + hv, v) - a(s, v - hv, v)) / (2 * hv)
        f_l = (a(s, v, v + hv) - a(s, v, v - hv)) / (2 * hv)
    else:
        f_v = (a(s, v + hv, v) - a(s, v, v)) / hv
        f_l = (a(s, v, v + hv) - a(s, v, v)) / hv
    return f_s, f_v, f_l


def transfer_function(f_s: float, f_v: float, f_l: float, omega: ArrayLike,
                      reaction_time: float = 0.0) -> Any:  # fmt: skip
    """``G(i omega)`` (complex array) for the partial derivatives (see the module docstring)."""
    w = _f(omega)
    lam = 1j * w
    e = np.exp(-lam * reaction_time)
    return e * (f_s + lam * f_l) / (lam * lam - e * lam * f_v + e * f_s)


def _rhp_roots(f_s: float, f_v: float, tr: float) -> int:
    """Number of roots of ``lam^2 - (f_v lam - f_s) e^{-lam tr}`` with ``Re >= 0``."""
    if tr == 0:
        disc = np.roots([1.0, -f_v, f_s])
        return int(np.sum(disc.real >= -1e-12))
    if f_s <= 0:
        return 1  # p(0) = f_s <= 0 and p -> +inf on the positive real axis
    big = 50.0 * (1.0 + abs(f_v) + math.sqrt(abs(f_s)))
    n = int(min(2_000_000, max(20_000, 400 * big * tr)))
    w = np.linspace(big, -big, n)
    lam = 1j * w
    pv = lam * lam - (f_v * lam - f_s) * np.exp(-lam * tr)
    d_axis = float(np.sum(np.diff(np.unwrap(np.angle(pv)))))
    return int(round((d_axis + 2 * math.pi) / (2 * math.pi)))


def linear_stability(model: Any, v: float, params: Mapping[str, float] | None = None, *,
                     reaction_time: float = 0.0, rel_step: float = 1e-5,
                     omega: ArrayLike | None = None) -> LinearStability:  # fmt: skip
    """Local and string stability of the equilibrium at speed ``v`` (m/s).

    Args:
        model: A model with an acceleration form (:func:`has_acceleration`).
        v: Equilibrium speed, ``0 < v`` below the desired speed.
        params: Model parameters.
        reaction_time: ``T_r`` (s) applied to all inputs.
        rel_step: Relative step of the central differences.
        omega: Frequency grid (rad/s); default 2000 points from 1e-3 to 30, log-spaced.
    """
    m = _inst(model)
    p = m.check(params)
    if not has_acceleration(m):
        raise TypeError(f"{m.name} has no acceleration form; use platoon_response()")
    if reaction_time < 0:
        raise ValueError("reaction_time must be >= 0")
    s = float(equilibrium_gap(m, v, p))
    if not (v > 0 and math.isfinite(s)):
        raise ValueError(f"no equilibrium at v = {v} (it must lie in (0, desired speed))")
    f_s, f_v, f_l = _partials(m, s, float(v), p, rel_step)
    w = np.geomspace(1e-3, 30.0, 2000) if omega is None else _f(omega)
    gain = np.abs(transfer_function(f_s, f_v, f_l, w, reaction_time))
    j = int(np.argmax(gain))
    local = _rhp_roots(f_s, f_v, float(reaction_time)) == 0
    lw = f_v * f_v - f_l * f_l - 2 * f_s
    string = bool(local and lw >= 0 and gain[j] <= 1 + 1e-6)
    return LinearStability(float(v), s, f_s, f_v, f_l, float(reaction_time), bool(local), lw,
                           float(gain[j]), float(w[j]), string, m.name, p)  # fmt: skip


@dataclass(frozen=True)
class StabilityDiagram(Describable):
    """Linear stability along the equilibrium curve.

    Attributes:
        speed: Equilibrium speeds (m/s).
        gap: Equilibrium gaps (m).
        density: ``1 / (gap + length)`` (veh/m).
        flow: ``density * speed`` (veh/s).
        local_stable: Per speed.
        string_stable: Per speed.
        long_wave: ``f_v^2 - f_l^2 - 2 f_s`` per speed.
        max_gain: Per speed.
        length: Vehicle length (m).
        reaction_time: ``T_r`` (s).
        model: Model name.
        params: Parameters used.
    """

    speed: FloatArray
    gap: FloatArray
    density: FloatArray
    flow: FloatArray
    local_stable: Any
    string_stable: Any
    long_wave: FloatArray
    max_gain: FloatArray
    length: float
    reaction_time: float
    model: str
    params: Mapping[str, float]

    def unstable_ranges(self, by: str = "density") -> list[tuple[float, float]]:
        """``[(lo, hi), ...]`` of ``by`` over runs of string-unstable grid points.

        ``by`` is ``"density"``, ``"speed"`` or ``"flow"``; the ends are grid points, not refined.
        """
        vals = _f(getattr(self, by))
        bad = ~np.asarray(self.string_stable, bool)
        out: list[tuple[float, float]] = []
        i = 0
        while i < bad.size:
            if bad[i]:
                j = i
                while j + 1 < bad.size and bad[j + 1]:
                    j += 1
                a, b = float(vals[i]), float(vals[j])
                out.append((min(a, b), max(a, b)))
                i = j + 1
            else:
                i += 1
        return out


def stability_diagram(model: Any, params: Mapping[str, float] | None = None, *,
                      speeds: ArrayLike | None = None, length: float = 5.0,
                      reaction_time: float = 0.0, n: int = 60) -> StabilityDiagram:  # fmt: skip
    """:func:`linear_stability` at ``speeds``.

    Default: ``n`` speeds between 1 % and 98 % of the desired speed.
    """
    m = _inst(model)
    p = m.check(params)
    vd = desired_speed(m, p)
    vs = _f(np.linspace(0.01 * vd, 0.98 * vd, n) if speeds is None else speeds).ravel()
    rows = [linear_stability(m, float(v), p, reaction_time=reaction_time) for v in vs]
    gap = np.array([r.gap for r in rows])
    k = 1.0 / (gap + length)
    return StabilityDiagram(vs, gap, k, k * vs, np.array([r.local_stable for r in rows]),
                            np.array([r.string_stable for r in rows]),
                            np.array([r.long_wave for r in rows]),
                            np.array([r.max_gain for r in rows]), float(length),
                            float(reaction_time), m.name, p)  # fmt: skip


# ---------------------------------------------------------------- simulated string stability


@dataclass(frozen=True)
class PlatoonResponse(Describable):
    """Response of a platoon in equilibrium to a speed dip of its leader.

    Attributes:
        speed: Equilibrium speed (m/s).
        gap: Initial (equilibrium) gap (m).
        peaks: ``max_t |v_i(t) - speed|`` per vehicle, the leader first (m/s).
        growth: Mean amplification per vehicle over the second half of the platoon,
            ``(peaks[n] / peaks[h]) ** (1 / (n - h))`` with ``h = n // 2``: the first followers
            filter out the frequencies that decay, so the tail shows the asymptotic growth.
        string_stable: ``growth <= 1 + tol``.
        collided: Whether any follower collided.
        tol: Tolerance of the rule (per vehicle).
        settings: Amplitude, dip duration, step, horizon, options.
        model: Model name.
    """

    speed: float
    gap: float
    peaks: FloatArray
    growth: float
    string_stable: bool
    collided: bool
    tol: float
    settings: dict[str, Any] = field(default_factory=dict)
    model: str = ""


def platoon_response(model: Any, v: float, params: Mapping[str, float] | None = None, *,
                     n: int = 30, amplitude: float = 0.5, dip: float = 10.0, dt: float = 0.1,
                     horizon: float | None = None, length: float = 5.0, tol: float = 1e-4,
                     scheme: str = "ballistic", reaction_time: float = 0.0
                     ) -> PlatoonResponse:  # fmt: skip
    """String stability by simulation: any model, including those without an acceleration form.

    The leader drives at ``v`` and, from ``t = 5 s``, lowers its speed smoothly by
    ``amplitude * sin^2(pi (t - 5) / dip)`` over ``dip`` seconds. ``n`` identical followers start
    in equilibrium at ``s_e(v)`` (:func:`.simulation.simulate_platoon`; the model's own update,
    or the delayed engine when ``reaction_time > 0``). The horizon (default ``60 + 8 n`` s) must
    let the disturbance pass the platoon. The verdict is that of the simulated platoon and its
    disturbance: it can differ from :func:`linear_stability` for weak instabilities whose
    growth needs more vehicles to show.
    """
    from trajflow.behavior.car_following.base import LeaderInput
    from trajflow.behavior.car_following.simulation import simulate_platoon

    m = _inst(model)
    p = m.check(params)
    if n < 4:
        raise ValueError("n must be >= 4")
    if not (0 < amplitude < v):
        raise ValueError("need 0 < amplitude < v")
    s = float(equilibrium_gap(m, v, p))
    if not math.isfinite(s):
        raise ValueError(f"no equilibrium at v = {v}")
    h = 60.0 + 8.0 * n if horizon is None else float(horizon)
    t = _f(np.arange(0.0, h + dt / 2, dt))
    u = np.clip((t - 5.0) / dip, 0.0, 1.0)
    vl = v - amplitude * np.sin(np.pi * u) ** 2
    xl = np.r_[0.0, np.cumsum(0.5 * (vl[1:] + vl[:-1]) * dt)]
    leader = LeaderInput(t, xl, vl)
    pl = simulate_platoon(m, leader, n, params=p, gaps=s, length=length, scheme=scheme,
                          reaction_time=reaction_time)  # fmt: skip
    peaks = np.max(np.abs(pl.v - v), axis=0)
    half = n // 2
    growth = float((peaks[-1] / peaks[half]) ** (1.0 / (n - half)))
    return PlatoonResponse(float(v), s, peaks, growth, bool(growth <= 1 + tol),
                           bool(np.any(pl.collided)), tol,
                           {"amplitude": amplitude, "dip": dip, "dt": dt, "horizon": h, "n": n,
                            "length": length, "scheme": scheme,
                            "reaction_time": reaction_time}, m.name)  # fmt: skip


# ---------------------------------------------------------------- fact sheet


@dataclass(frozen=True)
class FactSheet(Describable):
    """Measured properties of a car-following model (see :func:`fact_sheet`).

    Attributes:
        model: Model name.
        params: Parameters used.
        update: ``"acceleration"`` or ``"map"``.
        length: Vehicle length (m) used for densities.
        desired_speed: Free-road speed (m/s).
        jam_gap: ``s_e(0)`` (m).
        jam_density: ``1 / (jam_gap + length)`` (veh/m).
        time_gap: ``(s_e(v_ref) - s_e(0)) / v_ref`` (s).
        v_ref: Reference speed of ``time_gap`` (m/s).
        critical_density: ``k_c`` (veh/m).
        capacity: ``q_c`` (veh/s).
        max_acceleration: Largest acceleration in ``free_start`` (m/s^2).
        time_to_90: Time to reach 90 % of the desired speed in ``free_start`` (s; NaN if never).
        max_deceleration: Largest braking in ``approach`` (m/s^2, positive).
        stop_gap: Final gap behind the standing obstacle in ``approach`` (m).
        collision_free: No collision in any built-in benchmark scenario.
        string_stable_speeds: ``[(lo, hi), ...]`` string-stable speed ranges (m/s), ``None``
            without an acceleration form.
        scenarios: Metrics per scenario (:func:`.scenarios.run_scenarios`).
    """

    model: str
    params: Mapping[str, float]
    update: str
    length: float
    desired_speed: float
    jam_gap: float
    jam_density: float
    time_gap: float
    v_ref: float
    critical_density: float
    capacity: float
    max_acceleration: float
    time_to_90: float
    max_deceleration: float
    stop_gap: float
    collision_free: bool
    string_stable_speeds: list[tuple[float, float]] | None
    scenarios: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (JSON-serialisable)."""
        from dataclasses import asdict

        d = asdict(self)
        d["params"] = dict(self.params)
        return d


def _ranges(v: FloatArray, ok: Sequence[bool]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = 0
    okk = list(ok)
    while i < len(okk):
        if okk[i]:
            j = i
            while j + 1 < len(okk) and okk[j + 1]:
                j += 1
            out.append((float(v[i]), float(v[j])))
            i = j + 1
        else:
            i += 1
    return out


def fact_sheet(model: Any, params: Mapping[str, float] | None = None, *, length: float = 5.0,
               v_ref_fraction: float = 0.5, dt: float = 0.1) -> FactSheet:  # fmt: skip
    """Fact sheet of a model (see the module docstring and :class:`FactSheet`).

    ``v_ref = v_ref_fraction * desired_speed``; scenarios run on a ``dt`` grid.
    """
    from trajflow.behavior.car_following.scenarios import SCENARIOS, run_scenarios

    m = _inst(model)
    p = m.check(params)
    vd = desired_speed(m, p)
    fd = equilibrium_fd(m, p, length=length)
    s0 = float(fd.gap[-1])
    v_ref = v_ref_fraction * vd
    tg = (float(equilibrium_gap(m, v_ref, p)) - s0) / v_ref
    kc, qc = fd.capacity
    rows = run_scenarios([m], list(SCENARIOS), params=p, dt=dt)
    by = {r["scenario"]: r for r in rows}
    fs = SCENARIOS["free_start"](dt=dt)
    sim = m.simulate(fs.leader, fs.x0, fs.v0, p)
    hit = np.flatnonzero(sim.v >= 0.9 * vd)
    t90 = float(sim.t[hit[0]] - sim.t[0]) if hit.size else float("nan")
    stable: list[tuple[float, float]] | None = None
    if has_acceleration(m):
        sd = stability_diagram(m, p, length=length, n=40)
        stable = _ranges(sd.speed, list(sd.string_stable))
    return FactSheet(m.name, p, m.update, float(length), vd, s0, fd.jam_density, tg, v_ref, kc,
                     qc, float(by["free_start"]["max_acceleration"]), t90,
                     float(by["approach"]["max_deceleration"]), float(by["approach"]["final_gap"]),
                     not any(r["collided"] for r in rows), stable, rows)  # fmt: skip
