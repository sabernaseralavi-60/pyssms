r"""Traffic waves: speed fields, wave speeds, oscillations, breakdowns, capacity and hysteresis.

**Speed field.** :func:`adaptive_smoothing` is the adaptive smoothing method (ASM; Treiber
and Helbing 2002; Treiber and Kesting 2025, sec. 6.2). From point observations
``(t_i, s_i, v_i)`` (detector aggregates, Edie cells or trajectory samples:
:class:`SpeedObservations`) two smoothed fields are formed with the exponential kernel
``phi(x, t) = exp(-|x|/sigma - |t|/tau)`` sheared along the free-flow and the congested
characteristic velocities::

    V_c(x, t) = sum_i w_i phi(x - x_i, t - t_i - (x - x_i)/c) v_i / sum_i w_i phi(...),

``c = c_free`` (free) and ``c = c_cong`` (congested, negative), and combined as
``V = w V_cong + (1 - w) V_free`` with ``w = (1 + tanh((V_thr - min(V_free, V_cong)) / dV)) / 2``.
Defaults are the highway values of Treiber and Kesting (2025, Table 6.1): ``c_free = 60
km/h``, ``c_cong = -16 km/h``, ``V_thr = 50 km/h``, ``dV = 10 km/h``; the smoothing widths
``sigma`` (about half the detector spacing) and ``tau`` (about half the aggregation interval)
depend on the data and must be given. Terms with ``|x| > cutoff sigma`` or sheared
``|t| > cutoff tau`` are dropped (``exp(-cutoff)`` relative weight; recorded). With trajectory
input no space-mean correction is needed; with detector input use harmonic-mean speeds.

**Wave speed** (:func:`wave_speed`, registry :data:`WAVE_SPEED_ESTIMATORS`):

* ``"cross_correlation"``: for every pair of sections ``s_a < s_b`` the lag ``L`` maximising the
  Pearson correlation of ``V(t, s_a)`` and ``V(t + L, s_b)`` (parabolic refinement); the pooled
  slowness is the correlation-weighted least-squares slope of the lags on the distances through
  the origin, the wave speed its inverse. Upstream-moving (congested) waves give negative speeds.
  Lags are ambiguous for periodic waves when ``|s_b - s_a| / |c|`` exceeds half a period:
  restrict ``max_distance``;
* ``"shear"``: the slowness ``p`` maximising the mean correlation of ``V(t, s_a)`` and
  ``V(t + p (s_b - s_a), s_b)`` over all pairs (coarse grid, then a fine grid around the best).

From trajectories, :func:`newell_shift` and :func:`newell_shifts` estimate per follower the
time shift ``tau`` and space shift ``delta`` of Newell's (2002) simplified car-following model,
``x_f(t) = x_l(t - tau) - delta`` (least squares over a grid of ``tau``; the wave speed is
``-delta / tau``). Following Chiabaut, Leclercq and Buisson (2010), the summary gives the
arithmetic mean of ``delta`` and the harmonic mean of the wave speeds. Newell's model holds in
congestion only: select congested episodes (``max_speed``).

**Oscillations** (:func:`oscillations`): dominant period from the Hann-windowed periodogram of
the detrended series, and cycles from a hysteresis threshold: a trough is the minimum between
falling below ``-band`` and next rising above ``+band`` (``band`` default half the standard
deviation of the detrended series); periods are the differences of trough times, amplitudes half
the rise from each trough to the next peak.

**Breakdowns and capacity drop** (:func:`breakdowns`): on a series of consecutive intervals,
a breakdown is an interval whose speed falls below ``v_threshold`` (default 70 km/h, the usual
German criterion; Brilon, Geistefeldt and Regler 2005) after a free interval and stays below
for at least ``min_intervals``; the congestion ends when the speed is at or above
``recovery_threshold`` for ``min_recovery`` intervals. Per event: the flow before (mean over
``pre_window`` free intervals) and its maximum (pre-queue maximum flow), the queue discharge
flow (mean over the congested intervals after skipping ``skip``) and the capacity drop
``1 - q_discharge / q_before`` (Hoogendoorn, sec. 6.8). Speeds should come from just upstream
of the bottleneck, flows from the bottleneck or downstream of it.

**Stochastic capacity** (:func:`stochastic_capacity`): Brilon et al. (2005) classify intervals
(:meth:`Breakdowns.classification`): ``B``, a free interval followed by a breakdown (its flow is
a capacity observation); ``F``, a free interval not followed by one (right-censored: capacity
is at least its flow); ``C``, congested or short dips (excluded). The product-limit
(Kaplan-Meier) estimate ``F_c(q) = 1 - prod_{c_j <= q} (m_j - d_j) / m_j`` uses the risk set
``m_j`` of all observations with flow at least ``c_j`` (Hoogendoorn, sec. 6.9.1); a Weibull
(Brilon et al. 2005) or normal (Hoogendoorn) distribution is fitted by censored maximum
likelihood. Mikolasek (2020, arXiv:2003.05355) argues that the product-limit analogy with
lifetimes is flawed; the estimate is reported as a convention, not a validated capacity law.

**Hysteresis** (:func:`hysteresis_loop`, :func:`hysteresis_loops`; Hoogendoorn, sec. 5.2): a
deceleration-acceleration cycle of one follower in the (speed, spacing) plane is split at the
speed minimum; the signed loop area (positive counter-clockwise, speed on the abscissa) and the
mean spacing difference between the acceleration and the deceleration branch at equal speeds
(binned) are reported. A larger spacing when accelerating gives a clockwise loop (negative area).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.registry import Registry
from trajflow.summary import Describable

__all__ = [
    "ASM_DEFAULTS",
    "WAVE_SPEED_ESTIMATORS",
    "Breakdowns",
    "HysteresisLoop",
    "HysteresisLoops",
    "NewellShift",
    "NewellShifts",
    "Oscillations",
    "SpeedField",
    "SpeedObservations",
    "StochasticCapacity",
    "WaveSpeed",
    "adaptive_smoothing",
    "breakdowns",
    "hysteresis_loop",
    "hysteresis_loops",
    "newell_shift",
    "newell_shifts",
    "oscillations",
    "stochastic_capacity",
    "wave_speed",
]

FloatArray = NDArray[np.float64]
KMH = 1.0 / 3.6

#: Highway defaults of the ASM (Treiber and Kesting 2025, Table 6.1), in m/s.
ASM_DEFAULTS: dict[str, float] = {"c_free": 60 * KMH, "c_cong": -16 * KMH, "v_thr": 50 * KMH,
                                  "dv": 10 * KMH}  # fmt: skip


def _f(a: ArrayLike) -> FloatArray:
    return np.asarray(a, dtype=float).ravel()


def _uniform_step(t: FloatArray, what: str = "t") -> float:
    if t.size < 3:
        raise ValueError(f"{what} needs at least three values")
    d = np.diff(t)
    if np.any(d <= 0) or np.ptp(d) > 1e-6 * max(abs(float(d.mean())), 1e-12):
        raise ValueError(f"{what} must be increasing and uniformly spaced")
    return float(d.mean())


# --------------------------------------------------------------------------- observations
@dataclass(frozen=True, eq=False)
class SpeedObservations(Describable):
    """Point speed observations ``(t, s, v)`` with weights, the input of the ASM.

    Attributes:
        t: Times (s).
        s: Road coordinates (m).
        v: Speeds (m/s).
        weight: Non-negative weights (data fusion; default 1).
        settings: Where they come from.
    """

    t: FloatArray
    s: FloatArray
    v: FloatArray
    weight: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check shapes and values."""
        n = self.t.size
        if not (self.s.size == n and self.v.size == n and self.weight.size == n):
            raise ValueError("t, s, v and weight must have the same length")
        if np.any(self.weight < 0):
            raise ValueError("weights must be non-negative")

    def __len__(self) -> int:
        """Number of observations."""
        return int(self.t.size)

    @classmethod
    def from_arrays(cls, t: ArrayLike, s: ArrayLike, v: ArrayLike,
                    weight: ArrayLike | None = None) -> SpeedObservations:  # fmt: skip
        """From arrays; non-finite rows are dropped."""
        tt, ss, vv = _f(t), _f(s), _f(v)
        w = np.ones(tt.size) if weight is None else np.broadcast_to(_f(weight), tt.shape)
        ok = np.isfinite(tt) & np.isfinite(ss) & np.isfinite(vv) & np.isfinite(w)
        return cls(tt[ok], ss[ok], vv[ok], np.array(w[ok], float),
                   {"source": "arrays", "dropped": int((~ok).sum())})  # fmt: skip

    @classmethod
    def from_trajectories(cls, traj: Any, *, road: Any = None, s_column: str = "s",
                          every: int = 1, uids: ArrayLike | None = None,
                          kinds: Sequence[str] | None = None) -> SpeedObservations:  # fmt: skip
        """Every ``every``-th sample of each road user: ``t``, ``s`` (road coordinate from
        ``road`` or the ``s_column``) and ``|v|``.
        """  # noqa: D205
        from trajflow.flow.edie import _keep, _road_s

        if every < 1:
            raise ValueError("every must be >= 1")
        s = _road_s(traj, road, s_column)
        keep = _keep(traj, uids, kinds) & np.isfinite(s)
        idx = np.flatnonzero(keep)
        uid = np.asarray(traj.uid)[idx]
        o = np.lexsort((np.asarray(traj.t, float)[idx], uid))
        idx, uid = idx[o], uid[o]
        first = np.r_[True, uid[1:] != uid[:-1]]
        rank = np.arange(idx.size) - np.maximum.accumulate(np.where(first, np.arange(idx.size), 0))
        idx = idx[rank % every == 0]
        v = np.hypot(np.asarray(traj.vx, float)[idx], np.asarray(traj.vy, float)[idx])
        return cls(np.asarray(traj.t, float)[idx], s[idx], v, np.ones(idx.size),
                   {"source": "trajectories", "every": every, "s_column": s_column,
                    "road": road is not None, "speed": "|v|"})  # fmt: skip

    @classmethod
    def from_grid(cls, grid: Any, *, weight: str = "none") -> SpeedObservations:
        """Cell centres of an :class:`.EdieGrid` with their Edie speeds.

        ``weight``: ``"none"`` (1 per cell) or ``"time"`` (total time spent in the cell).
        """
        if weight not in ("none", "time"):
            raise ValueError("weight must be 'none' or 'time'")
        tc = 0.5 * (grid.t_edges[1:] + grid.t_edges[:-1])
        sc = 0.5 * (grid.s_edges[1:] + grid.s_edges[:-1])
        tt, ss = np.meshgrid(tc, sc, indexing="ij")
        w = grid.total_time if weight == "time" else np.ones(grid.speed.shape)
        obs = cls.from_arrays(tt, ss, grid.speed, w)
        return cls(obs.t, obs.s, obs.v, obs.weight, {"source": "edie grid", "weight": weight})

    @classmethod
    def from_detectors(cls, sections: Sequence[tuple[float, Any]], *, speed: str = "harmonic",
                       weight: str = "none") -> SpeedObservations:  # fmt: skip
        """From ``(s, DetectorAggregates)`` pairs: one observation per row at the interval
        centre; ``speed`` ``"harmonic"`` (recommended) or ``"time_mean"``; ``weight``
        ``"none"`` or ``"count"``.
        """  # noqa: D205
        col = {"harmonic": "harmonic_mean_speed", "time_mean": "time_mean_speed"}.get(speed)
        if col is None or weight not in ("none", "count"):
            raise ValueError("speed must be 'harmonic' or 'time_mean'; weight 'none' or 'count'")
        parts: list[tuple[FloatArray, ...]] = []
        for s, agg in sections:
            half = 0.5 * float(agg.settings["interval"])
            v = np.asarray(getattr(agg, col), float)
            w = np.asarray(agg.count, float) if weight == "count" else np.ones(v.size)
            parts.append((np.asarray(agg.start, float) + half, np.full(v.size, float(s)), v, w))
        if not parts:
            raise ValueError("no sections")
        t, s_, v_, w_ = (np.concatenate([p[k] for p in parts]) for k in range(4))
        obs = cls.from_arrays(t, s_, v_, w_)
        return cls(obs.t, obs.s, obs.v, obs.weight,
                   {"source": "detectors", "speed": speed, "weight": weight,
                    "sections": [float(s) for s, _ in sections]})  # fmt: skip


# --------------------------------------------------------------------------- speed field
@dataclass(frozen=True, eq=False)
class SpeedField:
    """Speeds on a time-space grid.

    Attributes:
        t: Times (s), increasing.
        s: Road coordinates (m), increasing.
        speed: ``(n_t, n_s)`` (m/s; NaN where undefined).
        congestion: ASM congestion weight ``w`` in ``[0, 1]`` (``None`` otherwise).
        settings: Method and parameters.
    """

    t: FloatArray
    s: FloatArray
    speed: FloatArray
    congestion: FloatArray | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check shapes."""
        if self.speed.shape != (self.t.size, self.s.size):
            raise ValueError("speed must have shape (len(t), len(s))")

    @classmethod
    def from_grid(cls, grid: Any) -> SpeedField:
        """Edie speeds of an :class:`.EdieGrid` at the cell centres."""
        return cls(0.5 * (grid.t_edges[1:] + grid.t_edges[:-1]),
                   0.5 * (grid.s_edges[1:] + grid.s_edges[:-1]), np.asarray(grid.speed, float),
                   None, {"method": "edie grid", **grid.settings})  # fmt: skip

    def series(self, s: float) -> FloatArray:
        """Speed time series at ``s``, linear in ``s`` between columns."""
        if not self.s[0] <= s <= self.s[-1]:
            raise ValueError("s outside the field")
        j = int(np.clip(np.searchsorted(self.s, s) - 1, 0, max(self.s.size - 2, 0)))
        if self.s.size == 1:
            return np.array(self.speed[:, 0], float)
        lam = (s - self.s[j]) / (self.s[j + 1] - self.s[j])
        out: FloatArray = (1 - lam) * self.speed[:, j] + lam * self.speed[:, j + 1]
        return out

    def describe(self) -> dict[str, Any]:
        """Shape, ranges, share of undefined cells and the settings."""
        return {"shape": list(self.speed.shape), "t_range": [float(self.t[0]), float(self.t[-1])],
                "s_range": [float(self.s[0]), float(self.s[-1])],
                "nan_share": float(np.isnan(self.speed).mean()), "settings": self.settings}


def adaptive_smoothing(obs: SpeedObservations, t: ArrayLike, s: ArrayLike, *, sigma: float,
                       tau: float, c_free: float = ASM_DEFAULTS["c_free"],
                       c_cong: float = ASM_DEFAULTS["c_cong"],
                       v_thr: float = ASM_DEFAULTS["v_thr"], dv: float = ASM_DEFAULTS["dv"],
                       cutoff: float = 6.0, block: int = 4_000_000) -> SpeedField:  # fmt: skip
    """Speed field on the grid ``t x s`` by the adaptive smoothing method (module docstring).

    Args:
        obs: Observations.
        t: Output times (s), increasing.
        s: Output road coordinates (m), increasing.
        sigma: Spatial smoothing width (m).
        tau: Temporal smoothing width (s).
        c_free: Propagation velocity in free traffic (m/s, > 0).
        c_cong: Wave velocity in congested traffic (m/s, < 0).
        v_thr: Threshold speed between free and congested traffic (m/s).
        dv: Width of the transition (m/s).
        cutoff: Terms beyond ``cutoff`` widths are dropped.
        block: Largest number of kernel terms evaluated at once (memory).

    Returns:
        A :class:`SpeedField` with the congestion weight; NaN where no observation is within the
        cutoff of a filter.
    """
    tg, sg = _f(t), _f(s)
    if not (sigma > 0 and tau > 0 and c_free > 0 and c_cong < 0 and dv > 0 and cutoff > 0):
        raise ValueError("need sigma, tau, c_free, dv, cutoff > 0 and c_cong < 0")
    if tg.size < 1 or sg.size < 1 or np.any(np.diff(tg) <= 0) or np.any(np.diff(sg) <= 0):
        raise ValueError("t and s must be increasing")
    if len(obs) == 0:
        raise ValueError("no observations")
    o = np.argsort(obs.s, kind="stable")
    os_, ot, ov, ow = obs.s[o], obs.t[o], obs.v[o], obs.weight[o]
    out = {c: np.full((tg.size, sg.size), np.nan) for c in ("free", "cong")}
    for j, x in enumerate(sg):
        lo = np.searchsorted(os_, x - cutoff * sigma, side="left")
        hi = np.searchsorted(os_, x + cutoff * sigma, side="right")
        if hi <= lo:
            continue
        dx = x - os_[lo:hi]
        wx = ow[lo:hi] * np.exp(-np.abs(dx) / sigma)
        ti, vi = ot[lo:hi], ov[lo:hi]
        step = max(1, block // max(hi - lo, 1))
        for name, c in (("free", c_free), ("cong", c_cong)):
            shift = ti + dx / c
            for a in range(0, tg.size, step):
                tt = tg[a:a + step, None] - shift[None, :]
                phi = np.where(np.abs(tt) <= cutoff * tau, np.exp(-np.abs(tt) / tau), 0.0) * wx
                num, den = phi @ vi, phi.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[name][a:a + step, j] = np.where(den > 0, num / den, np.nan)
    vf, vc = out["free"], out["cong"]
    w = 0.5 * (1.0 + np.tanh((v_thr - np.minimum(vf, vc)) / dv))
    v = w * vc + (1.0 - w) * vf
    return SpeedField(tg, sg, v, w, {"method": "adaptive smoothing", "sigma": sigma, "tau": tau,
                                    "c_free": c_free, "c_cong": c_cong, "v_thr": v_thr, "dv": dv,
                                    "kernel": "exponential", "cutoff": cutoff,
                                    "n_obs": len(obs), "observations": obs.settings})  # fmt: skip


# --------------------------------------------------------------------------- wave speed
@dataclass(frozen=True, eq=False)
class WaveSpeed:
    """A wave-speed estimate.

    Attributes:
        speed: Wave speed (m/s; negative upstream; ``inf`` for zero slowness).
        slowness: ``1 / speed`` (s/m).
        correlation: Mean correlation at the estimate.
        n_pairs: Section pairs used.
        pairs: Per pair ``s_a``, ``s_b``, ``lag`` (s), ``correlation``.
        method: Estimator name.
        settings: Options.
    """

    speed: float
    slowness: float
    correlation: float
    n_pairs: int
    pairs: dict[str, FloatArray]
    method: str
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Estimate in m/s and km/h, and the settings."""
        return {"speed": self.speed, "speed_kmh": self.speed * 3.6, "slowness": self.slowness,
                "correlation": self.correlation, "n_pairs": self.n_pairs, "method": self.method,
                "settings": self.settings}  # fmt: skip


def _corr(a: FloatArray, b: FloatArray, min_points: int) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_points:
        return math.nan
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    d = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / d if d > 0 else math.nan


def _pairs(sx: FloatArray, min_distance: float, max_distance: float) -> list[tuple[int, int]]:
    out = [(i, j) for i in range(sx.size) for j in range(i + 1, sx.size)
           if min_distance <= sx[j] - sx[i] <= max_distance]  # fmt: skip
    if not out:
        raise ValueError("no section pair within [min_distance, max_distance]")
    return out


def _detrend(v: FloatArray) -> FloatArray:
    out: FloatArray = v - np.nanmean(v, axis=0, keepdims=True)
    return out


def _xcorr(a: FloatArray, b: FloatArray, m: int, min_points: int) -> tuple[float, float]:
    n = a.size
    lags = np.arange(-m, m + 1)
    r = np.full(lags.size, np.nan)
    for k, lag in enumerate(lags):
        if lag >= 0:
            r[k] = _corr(a[:n - lag], b[lag:], min_points)
        else:
            r[k] = _corr(a[-lag:], b[:n + lag], min_points)
    if not np.isfinite(r).any():
        return math.nan, math.nan
    k = int(np.nanargmax(r))
    best, off = float(r[k]), 0.0
    if 0 < k < r.size - 1 and np.isfinite(r[k - 1]) and np.isfinite(r[k + 1]):
        den = r[k - 1] - 2 * r[k] + r[k + 1]
        if den < 0:
            off = float(0.5 * (r[k - 1] - r[k + 1]) / den)
    return float(lags[k]) + off, best


def _speed(p: float) -> float:
    return 1.0 / p if p != 0 else math.inf


def cross_correlation_estimator(field: SpeedField, *, max_lag: float | None = None,
                                min_distance: float = 0.0, max_distance: float = math.inf,
                                min_correlation: float = 0.0,
                                min_points: int = 10) -> WaveSpeed:  # fmt: skip
    """Pairwise cross-correlation lags pooled by weighted least squares (module docstring).

    ``max_lag`` (s) defaults to a third of the duration; pairs with a correlation below
    ``min_correlation`` are not pooled.
    """
    dt = _uniform_step(field.t)
    v = _detrend(field.speed)
    m = int(field.t.size // 3) if max_lag is None else int(round(max_lag / dt))
    if m < 1:
        raise ValueError("max_lag shorter than the time step")
    prs = _pairs(field.s, min_distance, max_distance)
    sa, sb, lag, rr = (np.empty(len(prs)) for _ in range(4))
    for k, (i, j) in enumerate(prs):
        lk, r = _xcorr(v[:, i], v[:, j], m, min_points)
        sa[k], sb[k], lag[k], rr[k] = field.s[i], field.s[j], lk * dt, r
    use = np.isfinite(rr) & (rr >= min_correlation)
    if not use.any():
        raise ValueError("no pair reaches min_correlation")
    ds = sb - sa
    p = float(np.sum(rr[use] * ds[use] * lag[use]) / np.sum(rr[use] * ds[use] ** 2))
    return WaveSpeed(_speed(p), p, float(rr[use].mean()), int(use.sum()),
                     {"s_a": sa, "s_b": sb, "lag": lag, "correlation": rr}, "cross_correlation",
                     {"max_lag": m * dt, "min_distance": min_distance,
                      "max_distance": max_distance, "min_correlation": min_correlation,
                      "pooling": "correlation-weighted least squares through the origin"})


def _shift_corr(v: FloatArray, t: FloatArray, prs: list[tuple[int, int]], ds: FloatArray,
                p: float, min_points: int) -> tuple[float, FloatArray]:  # fmt: skip
    rs = np.empty(len(prs))
    for k, (i, j) in enumerate(prs):
        b = np.interp(t + p * ds[k], t, v[:, j], left=np.nan, right=np.nan)
        rs[k] = _corr(v[:, i], b, min_points)
    return (float(np.nanmean(rs)) if np.isfinite(rs).any() else -math.inf), rs


def shear_estimator(field: SpeedField, *, min_speed: float = 1.0, n_grid: int = 201,
                    min_distance: float = 0.0, max_distance: float = math.inf,
                    min_points: int = 10) -> WaveSpeed:  # fmt: skip
    """Slowness maximising the mean pairwise correlation of the sheared field.

    The slowness grid spans ``[-1/min_speed, 1/min_speed]`` (``n_grid`` points), then a fine
    grid of ``n_grid`` points within one coarse step around the best.
    """
    _uniform_step(field.t)
    if not min_speed > 0 or n_grid < 5:
        raise ValueError("need min_speed > 0 and n_grid >= 5")
    v = _detrend(field.speed)
    prs = _pairs(field.s, min_distance, max_distance)
    ds = np.array([field.s[j] - field.s[i] for i, j in prs])
    pmax = 1.0 / min_speed
    grid = np.linspace(-pmax, pmax, n_grid)
    vals = np.array([_shift_corr(v, field.t, prs, ds, p, min_points)[0] for p in grid])
    k = int(np.argmax(vals))
    h = grid[1] - grid[0]
    fine = np.linspace(grid[k] - h, grid[k] + h, n_grid)
    fv = np.array([_shift_corr(v, field.t, prs, ds, p, min_points)[0] for p in fine])
    p = float(fine[int(np.argmax(fv))])
    best, rs = _shift_corr(v, field.t, prs, ds, p, min_points)
    return WaveSpeed(_speed(p), p, best, len(prs),
                     {"s_a": np.array([field.s[i] for i, _ in prs]),
                      "s_b": np.array([field.s[j] for _, j in prs]), "lag": p * ds,
                      "correlation": rs}, "shear",
                     {"min_speed": min_speed, "n_grid": n_grid, "min_distance": min_distance,
                      "max_distance": max_distance})  # fmt: skip


def _validate_estimator(obj: Any) -> None:
    if not callable(obj):
        raise TypeError("a wave-speed estimator must be callable as f(field, **options)")


#: Wave-speed estimators ``f(field: SpeedField, **options) -> WaveSpeed``; extend with
#: ``WAVE_SPEED_ESTIMATORS.register`` or the entry-point group ``trajflow.wave_speed_estimators``
#: (conformance: :func:`trajflow.testing.check_wave_speed_estimator`).
WAVE_SPEED_ESTIMATORS: Registry[Callable[..., WaveSpeed]] = Registry(
    "wave-speed estimator", "trajflow.wave_speed_estimators", _validate_estimator)
WAVE_SPEED_ESTIMATORS._builtin("cross_correlation", cross_correlation_estimator)
WAVE_SPEED_ESTIMATORS._builtin("shear", shear_estimator)


def wave_speed(field: SpeedField, method: str = "cross_correlation", **options: Any) -> WaveSpeed:
    """Wave speed of ``field`` with a registered estimator (module docstring)."""
    return WAVE_SPEED_ESTIMATORS[method](field, **options)


# --------------------------------------------------------------------------- Newell shifts
@dataclass(frozen=True)
class NewellShift(Describable):
    """Newell's shifts of one follower: ``x_f(t) = x_l(t - tau) - delta``.

    Attributes:
        tau: Time shift (s).
        delta: Space shift (m; between the reference points given).
        wave_speed: ``-delta / tau`` (m/s).
        rmse: Root-mean-square residual (m).
        n: Samples used.
    """

    tau: float
    delta: float
    wave_speed: float
    rmse: float
    n: int


def newell_shift(t: ArrayLike, x_leader: ArrayLike, x_follower: ArrayLike, *,
                 tau_max: float = 4.0, tau_step: float | None = None) -> NewellShift:  # fmt: skip
    """Least-squares Newell shifts on a grid of ``tau`` in ``(0, tau_max]`` (module docstring).

    ``tau_step`` defaults to a fifth of the median sampling step; for each ``tau`` the leader is
    interpolated linearly at ``t - tau``, ``delta`` is the mean residual and the chosen ``tau``
    minimises the residual spread.
    """
    tt, xl, xf = _f(t), _f(x_leader), _f(x_follower)
    if not (tt.size == xl.size == xf.size) or tt.size < 3 or np.any(np.diff(tt) <= 0):
        raise ValueError("need increasing t and equal lengths (>= 3)")
    if not tau_max > 0:
        raise ValueError("tau_max must be positive")
    step = float(np.median(np.diff(tt))) / 5 if tau_step is None else float(tau_step)
    if not step > 0:
        raise ValueError("tau_step must be positive")
    best: tuple[float, float, float, int] = (math.inf, math.nan, math.nan, 0)
    for tau in np.arange(step, tau_max + 0.5 * step, step):
        m = tt - tau >= tt[0]
        if m.sum() < 3:
            break
        d = np.interp(tt[m] - tau, tt, xl) - xf[m]
        dl = float(d.mean())
        e = float(np.sqrt(np.mean((d - dl) ** 2)))
        if e < best[0]:
            best = (e, float(tau), dl, int(m.sum()))
    e, tau, dl, n = best
    return NewellShift(tau, dl, -dl / tau if tau > 0 else math.nan, e, n)


@dataclass(frozen=True, eq=False)
class NewellShifts:
    """Newell shifts per following episode.

    Attributes:
        follower: Follower uid.
        leader: Leader uid.
        episode: Episode number.
        tau: Time shift (s).
        delta: Space shift (m): leader front to follower front with ``lengths``, else the
            shift of the clear gap.
        wave_speed: ``-delta / tau`` (m/s; NaN without ``lengths``).
        rmse: Residual (m).
        n: Samples.
        settings: Options.
    """

    follower: NDArray[np.int64]
    leader: NDArray[np.int64]
    episode: NDArray[np.int64]
    tau: FloatArray
    delta: FloatArray
    wave_speed: FloatArray
    rmse: FloatArray
    n: NDArray[np.int64]
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of episodes."""
        return int(self.tau.size)

    def describe(self) -> dict[str, Any]:
        """Means: ``delta`` arithmetic, wave speed harmonic (Chiabaut et al. 2010)."""
        w = self.wave_speed[np.isfinite(self.wave_speed) & (self.wave_speed != 0)]
        return {"n": len(self), "tau_mean": float(np.mean(self.tau)) if len(self) else math.nan,
                "delta_mean": float(np.mean(self.delta)) if len(self) else math.nan,
                "wave_speed_harmonic_mean": float(w.size / np.sum(1.0 / w)) if w.size
                else math.nan, "settings": self.settings}  # fmt: skip


def newell_shifts(pairs: Any, *, lengths: Mapping[int, float] | None = None,
                  tau_max: float = 4.0, tau_step: float | None = None,
                  min_duration: float = 10.0,
                  max_speed: float | None = None) -> NewellShifts:  # fmt: skip
    """:func:`newell_shift` for every episode of :class:`.FollowingPairs`.

    Positions are rebuilt along the follower's heading: the leader front ``x_l`` by trapezoidal
    integration of ``v_l``, the follower front ``x_l - L_l - gap`` (``L_l`` from ``lengths`` by
    leader uid; 0 without, then ``delta`` is the gap shift and the wave speed NaN). Episodes
    shorter than ``min_duration`` s are skipped; with ``max_speed`` only episodes whose
    follower speed stays at or below it (congestion) are used.
    """
    rows: list[tuple[float, ...]] = []
    ep = np.asarray(pairs.episode)
    for e in np.unique(ep):
        m = ep == e
        t = np.asarray(pairs.t, float)[m]
        if t.size < 3 or t[-1] - t[0] < min_duration:
            continue
        vf = np.asarray(pairs.v_f, float)[m]
        if max_speed is not None and np.nanmax(vf) > max_speed:
            continue
        vl = np.asarray(pairs.v_l, float)[m]
        gap = np.asarray(pairs.gap, float)[m]
        if not (np.isfinite(vl).all() and np.isfinite(gap).all()):
            continue
        lead = int(np.asarray(pairs.leader)[m][0])
        ln = float(lengths.get(lead, math.nan)) if lengths is not None else 0.0
        xl = np.r_[0.0, np.cumsum(0.5 * (vl[1:] + vl[:-1]) * np.diff(t))]
        r = newell_shift(t, xl, xl - (0.0 if math.isnan(ln) else ln) - gap, tau_max=tau_max,
                         tau_step=tau_step)
        ws = r.wave_speed if lengths is not None and not math.isnan(ln) else math.nan
        rows.append((float(np.asarray(pairs.follower)[m][0]), float(lead), float(e), r.tau,
                     r.delta, ws, r.rmse, float(r.n)))
    a = np.array(rows, float).reshape(-1, 8)
    return NewellShifts(a[:, 0].astype(np.int64), a[:, 1].astype(np.int64),
                        a[:, 2].astype(np.int64), a[:, 3], a[:, 4], a[:, 5], a[:, 6],
                        a[:, 7].astype(np.int64),
                        {"tau_max": tau_max, "tau_step": tau_step, "min_duration": min_duration,
                         "max_speed": max_speed, "lengths": lengths is not None,
                         "positions": "integrated leader speed along the follower heading"})


# --------------------------------------------------------------------------- oscillations
@dataclass(frozen=True, eq=False)
class Oscillations:
    """Oscillations of a speed series.

    Attributes:
        period: Dominant period of the periodogram (s).
        power_share: Share of the periodogram power at the dominant bin.
        trough_times: Times of the troughs (s).
        trough_speeds: Speeds at the troughs (m/s).
        periods: Differences of trough times (s).
        amplitudes: Half the rise from each trough to the next peak (m/s).
        settings: Options.
    """

    period: float
    power_share: float
    trough_times: FloatArray
    trough_speeds: FloatArray
    periods: FloatArray
    amplitudes: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Dominant and cycle periods, amplitudes, settings."""
        def m(a: FloatArray) -> float:
            return float(np.mean(a)) if a.size else math.nan

        return {"period": self.period, "power_share": self.power_share,
                "n_troughs": int(self.trough_times.size), "mean_cycle_period": m(self.periods),
                "mean_amplitude": m(self.amplitudes), "settings": self.settings}  # fmt: skip


def oscillations(t: ArrayLike, v: ArrayLike, *, detrend: str = "linear",
                 band: float | None = None, min_period: float | None = None,
                 max_period: float | None = None) -> Oscillations:  # fmt: skip
    """Dominant period and cycles of a uniformly sampled speed series (module docstring).

    Args:
        t: Times (s), uniform.
        v: Speeds (m/s), finite.
        detrend: ``"linear"``, ``"mean"`` or ``"none"``.
        band: Hysteresis half-width (m/s; default half the standard deviation).
        min_period: Shortest period searched (default 4 steps).
        max_period: Longest period searched (default half the duration).
    """
    tt, vv = _f(t), _f(v)
    dt = _uniform_step(tt)
    if vv.size != tt.size or not np.isfinite(vv).all():
        raise ValueError("v must be finite with the length of t")
    if detrend == "linear":
        x = vv - np.polyval(np.polyfit(tt - tt[0], vv, 1), tt - tt[0])
    elif detrend == "mean":
        x = vv - vv.mean()
    elif detrend == "none":
        x = vv.copy()
    else:
        raise ValueError("detrend must be 'linear', 'mean' or 'none'")
    n = x.size
    pmin = 4 * dt if min_period is None else float(min_period)
    pmax = 0.5 * n * dt if max_period is None else float(max_period)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freq = np.fft.rfftfreq(n, dt)
    sel = (freq >= 1.0 / pmax) & (freq <= 1.0 / pmin) & (freq > 0)
    period, share = math.nan, math.nan
    if sel.any():
        idx = np.flatnonzero(sel)
        k = int(idx[np.argmax(spec[idx])])
        off = 0.0
        if 0 < k < spec.size - 1:
            a, b, c = np.log(spec[k - 1] + 1e-300), np.log(spec[k] + 1e-300), np.log(
                spec[k + 1] + 1e-300)
            den = a - 2 * b + c
            off = float(0.5 * (a - c) / den) if den < 0 else 0.0
        period = float(1.0 / ((k + off) * (freq[1] - freq[0])))
        share = float(spec[k] / spec[1:].sum()) if spec[1:].sum() > 0 else math.nan
    h = 0.5 * float(np.std(x)) if band is None else float(band)
    troughs: list[int] = []
    peaks: list[int] = []
    state, cur = 0, -1
    for i in range(n):
        if x[i] < -h:
            if state != -1:
                if state == 1:
                    peaks.append(cur)
                state, cur = -1, i
            elif x[i] < x[cur]:
                cur = i
        elif x[i] > h:
            if state != 1:
                if state == -1:
                    troughs.append(cur)
                state, cur = 1, i
            elif x[i] > x[cur]:
                cur = i
    if state == 1:
        peaks.append(cur)
    tr = np.array(troughs, np.int64)
    amp = []
    for k in tr:
        later = [p for p in peaks if p > k]
        if later:
            amp.append(0.5 * (vv[later[0]] - vv[k]))
    return Oscillations(period, share, tt[tr], vv[tr], np.diff(tt[tr]), np.array(amp, float),
                        {"detrend": detrend, "band": h, "min_period": pmin, "max_period": pmax,
                         "window": "hann", "dt": dt})  # fmt: skip


# --------------------------------------------------------------------------- breakdowns
@dataclass(frozen=True, eq=False)
class Breakdowns:
    """Breakdown events of a section series (module docstring).

    Attributes:
        start: Breakdown interval starts (s).
        end: Start of the first recovered interval (s; NaN if congested to the end).
        flow_before: Mean flow of the free intervals before (veh/s).
        flow_max_before: Largest of them (veh/s).
        discharge_flow: Queue discharge flow (veh/s; NaN if too short).
        capacity_drop: ``1 - discharge_flow / flow_before``.
        state: Per interval ``"B"``, ``"F"`` or ``"C"`` (Brilon et al. 2005).
        flow: Flows of the intervals (veh/s).
        settings: Options.
    """

    start: FloatArray
    end: FloatArray
    flow_before: FloatArray
    flow_max_before: FloatArray
    discharge_flow: FloatArray
    capacity_drop: FloatArray
    state: NDArray[np.str_]
    flow: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of breakdowns."""
        return int(self.start.size)

    def classification(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        """``(flow, is_capacity)`` of the ``B`` and ``F`` intervals, for
        :func:`stochastic_capacity` (``C`` intervals are excluded).
        """  # noqa: D205
        m = self.state != "C"
        return self.flow[m], self.state[m] == "B"

    def describe(self) -> dict[str, Any]:
        """Counts, mean capacity drop and settings."""
        cd = self.capacity_drop[np.isfinite(self.capacity_drop)]
        return {"n": len(self), "n_B": int((self.state == "B").sum()),
                "n_F": int((self.state == "F").sum()), "n_C": int((self.state == "C").sum()),
                "mean_capacity_drop": float(cd.mean()) if cd.size else math.nan,
                "settings": self.settings}  # fmt: skip


def breakdowns(t: ArrayLike, flow: ArrayLike, speed: ArrayLike, *,
               v_threshold: float = 70 * KMH, recovery_threshold: float | None = None,
               min_intervals: int = 2, min_recovery: int = 2, pre_window: int = 3,
               skip: int = 1) -> Breakdowns:  # fmt: skip
    """Breakdowns, capacity drop and the B/F/C classification (module docstring).

    Args:
        t: Interval starts (s), uniform.
        flow: Flow per interval (veh/s), at or downstream of the bottleneck.
        speed: Speed per interval (m/s), just upstream of the bottleneck.
        v_threshold: Breakdown when the speed falls below it.
        recovery_threshold: Recovery speed (default ``v_threshold``).
        min_intervals: Shortest congestion counted as a breakdown.
        min_recovery: Intervals at or above the recovery speed that end it.
        pre_window: Free intervals averaged for the flow before.
        skip: Congested intervals skipped before the discharge flow.
    """
    tt, q, v = _f(t), _f(flow), _f(speed)
    dt = _uniform_step(tt)
    if not (q.size == v.size == tt.size) or not (np.isfinite(q).all() and np.isfinite(v).all()):
        raise ValueError("flow and speed must be finite with the length of t")
    if min_intervals < 1 or min_recovery < 1 or pre_window < 1 or skip < 0:
        raise ValueError("need min_intervals, min_recovery, pre_window >= 1 and skip >= 0")
    vr = v_threshold if recovery_threshold is None else float(recovery_threshold)
    n = tt.size
    state = np.full(n, "F", dtype="<U1")
    ev: list[tuple[float, ...]] = []
    i = 0
    while i < n:
        if v[i] >= v_threshold:
            i += 1
            continue
        j, ok = i, 0
        while j < n:
            ok = ok + 1 if v[j] >= vr else 0
            if ok >= min_recovery:
                break
            j += 1
        end = j - min_recovery + 1 if ok >= min_recovery else n
        state[i:end] = "C"
        if end - i >= min_intervals and i > 0 and state[i - 1] == "F" and v[i - 1] >= v_threshold:
            state[i - 1] = "B"
            lo = i - 1
            while lo > 0 and i - lo < pre_window and state[lo - 1] != "C":
                lo -= 1
            qb = q[lo:i]
            dis = q[i + skip:end]
            qd = float(dis.mean()) if dis.size else math.nan
            ev.append((tt[i], tt[end] if end < n else math.nan, float(qb.mean()),
                       float(qb.max()), qd, 1 - qd / float(qb.mean()) if qb.mean() > 0
                       else math.nan))  # fmt: skip
        i = max(end, i + 1)
    a = np.array(ev, float).reshape(-1, 6)
    return Breakdowns(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], state, q,
                      {"v_threshold": v_threshold, "recovery_threshold": vr,
                       "min_intervals": min_intervals, "min_recovery": min_recovery,
                       "pre_window": pre_window, "skip": skip, "interval": dt,
                       "classification": "Brilon et al. (2005): B before a breakdown, F free, "
                       "C congested or short dip"})  # fmt: skip


# --------------------------------------------------------------------------- capacity
@dataclass(frozen=True, eq=False)
class StochasticCapacity:
    """Capacity distribution from capacity and censored flow observations.

    Attributes:
        values: Distinct capacity observations (veh/s), increasing.
        survival: Product-limit ``S`` just after each value.
        n_capacity: Capacity observations.
        n_censored: Censored (demand) observations.
        median: Smallest value with ``1 - S >= 0.5`` (NaN if not reached).
        distribution: Parametric family or ``None``.
        params: Its ML parameters.
        loglik: Its log-likelihood.
        settings: Options.
    """

    values: FloatArray
    survival: FloatArray
    n_capacity: int
    n_censored: int
    median: float
    distribution: str | None
    params: dict[str, float]
    loglik: float
    settings: dict[str, Any] = field(default_factory=dict)

    def cdf(self, q: ArrayLike, parametric: bool = False) -> FloatArray:
        """Breakdown probability ``F_c(q)``: product-limit step function or the fitted law."""
        x = np.asarray(q, float)
        if parametric:
            if self.distribution is None:
                raise ValueError("no parametric fit")
            par: FloatArray = 1.0 - np.exp(_logsf(self.distribution, self.params, x))
            return par
        k = np.searchsorted(self.values, x, side="right")
        s = np.r_[1.0, self.survival]
        out: FloatArray = 1.0 - s[k]
        return out

    def describe(self) -> dict[str, Any]:
        """Counts, median, fit and settings."""
        return {"n_capacity": self.n_capacity, "n_censored": self.n_censored,
                "median": self.median, "distribution": self.distribution, "params": self.params,
                "loglik": self.loglik, "settings": self.settings}  # fmt: skip


def _logsf(dist: str, p: Mapping[str, float], x: FloatArray) -> FloatArray:
    if dist == "weibull":
        out: FloatArray = -((np.maximum(x, 0) / p["scale"]) ** p["shape"])
        return out
    from scipy.stats import norm

    return np.asarray(norm.logsf(x, p["mean"], p["sd"]), float)


def _logpdf(dist: str, p: Mapping[str, float], x: FloatArray) -> FloatArray:
    if dist == "weibull":
        a, b = p["shape"], p["scale"]
        z = x / b
        out: FloatArray = np.log(a / b) + (a - 1) * np.log(z) - z ** a
        return out
    from scipy.stats import norm

    return np.asarray(norm.logpdf(x, p["mean"], p["sd"]), float)


def stochastic_capacity(flow: ArrayLike, is_capacity: ArrayLike, *,
                        distribution: str | None = "weibull") -> StochasticCapacity:  # fmt: skip
    """Product-limit capacity distribution and a censored-ML fit (module docstring).

    Args:
        flow: Flows of the observation intervals (veh/s), positive.
        is_capacity: True for capacity observations (``B``), False for censored ones (``F``).
        distribution: ``"weibull"``, ``"normal"`` or ``None`` (product limit only; the fit
            needs scipy).
    """
    q, c = _f(flow), np.asarray(is_capacity, bool).ravel()
    if q.size != c.size or q.size == 0 or not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError("flow must be positive and finite with the length of is_capacity")
    if not c.any():
        raise ValueError("no capacity observation")
    if distribution not in (None, "weibull", "normal"):
        raise ValueError("distribution must be 'weibull', 'normal' or None")
    vals = np.unique(q[c])
    m = np.array([(q >= x).sum() for x in vals], float)
    d = np.array([(q[c] == x).sum() for x in vals], float)
    surv = np.cumprod((m - d) / m)
    reach = np.flatnonzero(1 - surv >= 0.5)
    med = float(vals[reach[0]]) if reach.size else math.nan
    params: dict[str, float] = {}
    ll = math.nan
    if distribution is not None:
        from scipy.optimize import minimize

        names = ("shape", "scale") if distribution == "weibull" else ("mean", "sd")

        def unpack(z: FloatArray) -> dict[str, float]:
            if distribution == "weibull":
                return {"shape": float(np.exp(z[0])), "scale": float(np.exp(z[1]))}
            return {"mean": float(z[0]), "sd": float(np.exp(z[1]))}

        def nll(z: FloatArray) -> float:
            p = unpack(z)
            val = _logpdf(distribution, p, q[c]).sum() + _logsf(distribution, p, q[~c]).sum()
            return float(-val) if np.isfinite(val) else 1e300

        mu, sd = float(q[c].mean()), float(q[c].std()) or 0.1 * float(q[c].mean())
        z0 = np.array([math.log(1.2 * mu / sd), math.log(mu)]) if distribution == "weibull" \
            else np.array([mu, math.log(sd)])  # fmt: skip
        res = minimize(nll, z0, method="Nelder-Mead",
                       options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 4000})
        params = unpack(np.asarray(res.x, float))
        params = {k: params[k] for k in names}
        ll = -float(res.fun)
    return StochasticCapacity(vals, surv, int(c.sum()), int((~c).sum()), med, distribution,
                              params, ll, {"estimator": "product limit (Kaplan-Meier)",
                                           "risk_set": "all observations with flow >= value",
                                           "fit": "censored maximum likelihood"})  # fmt: skip


# --------------------------------------------------------------------------- hysteresis
@dataclass(frozen=True, eq=False)
class HysteresisLoop(Describable):
    """One deceleration-acceleration cycle in the (speed, spacing) plane.

    Attributes:
        area: Signed loop area (m^2/s; positive counter-clockwise, speed on the abscissa).
        orientation: ``"counterclockwise"``, ``"clockwise"`` or ``"none"``.
        v_min: Lowest speed (m/s).
        t_min: Its time (s; sample index without ``t``).
        speeds: Bin centres (m/s).
        spacing_decel: Mean spacing per bin, deceleration branch (m).
        spacing_accel: Same, acceleration branch (m).
        mean_difference: Mean of ``spacing_accel - spacing_decel`` (m).
    """

    area: float
    orientation: str
    v_min: float
    t_min: float
    speeds: FloatArray
    spacing_decel: FloatArray
    spacing_accel: FloatArray
    mean_difference: float


def _bin_mean(v: FloatArray, s: FloatArray, edges: FloatArray) -> FloatArray:
    k = np.searchsorted(edges, v, side="right") - 1
    out = np.full(edges.size - 1, np.nan)
    for b in range(out.size):
        sel = k == b
        if sel.any():
            out[b] = float(s[sel].mean())
    return out


def hysteresis_loop(speed: ArrayLike, spacing: ArrayLike, t: ArrayLike | None = None, *,
                    bins: int = 10) -> HysteresisLoop:  # fmt: skip
    """Loop area, orientation and branch difference of one cycle (module docstring)."""
    v, s = _f(speed), _f(spacing)
    if v.size != s.size or v.size < 3 or not (np.isfinite(v).all() and np.isfinite(s).all()):
        raise ValueError("speed and spacing must be finite, equal length >= 3")
    if bins < 1:
        raise ValueError("bins must be >= 1")
    tt = np.arange(v.size, dtype=float) if t is None else _f(t)
    area = 0.5 * float(np.sum(v * np.roll(s, -1) - np.roll(v, -1) * s))
    tol = 1e-12 * max(float(np.ptp(v) * np.ptp(s)), 1e-300)
    orient = "counterclockwise" if area > tol else "clockwise" if area < -tol else "none"
    k = int(np.argmin(v))
    vd, sd, va, sa = v[:k + 1], s[:k + 1], v[k:], s[k:]
    lo, hi = max(vd.min(), va.min()), min(vd.max(), va.max())
    if hi > lo:
        edges = np.linspace(lo, hi, bins + 1)
        edges[-1] = np.nextafter(hi, math.inf)
        dec, acc = _bin_mean(vd, sd, edges), _bin_mean(va, sa, edges)
        centres = 0.5 * (edges[1:] + edges[:-1])
    else:
        dec = acc = centres = np.array([], float)
    diff = acc - dec
    md = float(np.nanmean(diff)) if np.isfinite(diff).any() else math.nan
    return HysteresisLoop(area, orient, float(v[k]), float(tt[k]), centres, dec, acc, md)


@dataclass(frozen=True, eq=False)
class HysteresisLoops:
    """Loops per following episode (:func:`hysteresis_loops`).

    Attributes:
        follower: Follower uid.
        leader: Leader uid.
        episode: Episode number.
        drop: Speed drop to the minimum (m/s).
        loops: The :class:`HysteresisLoop` objects.
        settings: Options.
    """

    follower: NDArray[np.int64]
    leader: NDArray[np.int64]
    episode: NDArray[np.int64]
    drop: FloatArray
    loops: list[HysteresisLoop]
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of loops."""
        return len(self.loops)

    def describe(self) -> dict[str, Any]:
        """Counts by orientation, mean branch difference and settings."""
        o = [lp.orientation for lp in self.loops]
        md = np.array([lp.mean_difference for lp in self.loops], float)
        return {"n": len(self), "clockwise": o.count("clockwise"),
                "counterclockwise": o.count("counterclockwise"),
                "mean_difference": float(np.nanmean(md)) if np.isfinite(md).any() else math.nan,
                "settings": self.settings}  # fmt: skip


def hysteresis_loops(pairs: Any, *, min_drop: float = 3.0, bins: int = 10) -> HysteresisLoops:
    """Loops of the episodes of :class:`.FollowingPairs` whose follower speed falls by at least
    ``min_drop`` to its minimum and recovers by at least ``min_drop`` after it; the spacing is
    the clear ``gap``.
    """  # noqa: D205
    ep = np.asarray(pairs.episode)
    fol, led, eps, drops, loops = [], [], [], [], []
    for e in np.unique(ep):
        m = ep == e
        v = np.asarray(pairs.v_f, float)[m]
        g = np.asarray(pairs.gap, float)[m]
        ok = np.isfinite(v) & np.isfinite(g)
        if ok.sum() < 3:
            continue
        v, g, t = v[ok], g[ok], np.asarray(pairs.t, float)[m][ok]
        k = int(np.argmin(v))
        before, after = v[:k + 1].max() - v[k], v[k:].max() - v[k]
        if min(before, after) < min_drop:
            continue
        loops.append(hysteresis_loop(v, g, t, bins=bins))
        fol.append(int(np.asarray(pairs.follower)[m][0]))
        led.append(int(np.asarray(pairs.leader)[m][0]))
        eps.append(int(e))
        drops.append(float(before))
    return HysteresisLoops(np.array(fol, np.int64), np.array(led, np.int64),
                           np.array(eps, np.int64), np.array(drops, float), loops,
                           {"min_drop": min_drop, "bins": bins, "spacing": "gap"})
