r"""Lateral profiles and durations of lane changes.

The lateral coordinate ``e(t)`` of an accepted event of :func:`.detect_lane_changes` is taken
exactly as the detector defined it (same handedness, ``span``, geometry or lateral column; see
:mod:`.events`), with time relative to ``t_cross``. A profile model is a shape ``f`` on the
normalised time ``z = (t - t_c) / T`` and the fitted curve is

.. math:: e(t) = c + W \, f\big((t - t_c) / T\big),

with centre ``t_c`` (s), duration ``T`` (s), width ``W`` (m, signed, positive to the left) and
offset ``c`` (m). Bounded shapes go from 0 at ``z = -1/2`` to 1 at ``z = 1/2`` and are constant
outside; for an unbounded shape (``logistic``) ``T`` is the time between the fractions ``q`` and
``1 - q`` (default ``q = 0.05``). Built-in shapes (:data:`LATERAL_PROFILES`, entry-point group
``trajflow.lateral_profiles``; check with :func:`trajflow.testing.check_lateral_profile`):

* ``cosine``: :math:`f = (1 - \cos \pi s) / 2`, ``s = z + 1/2`` (the half-sine lateral speed
  often used in simulators);
* ``quintic``: :math:`f = 10 s^3 - 15 s^4 + 6 s^5` (minimum jerk, zero lateral speed and
  acceleration at both ends);
* ``logistic``: :math:`f = 1 / (1 + e^{-k z})`, :math:`k = 2 \ln((1 - q) / q)`;
* ``linear``: :math:`f = s` (constant lateral speed; a baseline with infinite end accelerations).

Each shape gives its derivatives, so the peak lateral speed :math:`|W| \max f' / T` and peak
lateral acceleration :math:`|W| \max |f''| / T^2` follow from the fit. Fits are ordinary least
squares over the event's samples (three starting durations), with the AIC
:math:`n \ln(\mathrm{RSS}/n) + 2 \cdot 4` for comparing shapes on the same samples. Durations are
plain values: fit a distribution with :func:`trajflow.flow.headways.fit_distribution` (for
instance ``"lognormal"``) or regress them on attributes with any model.

Limitations: the lateral coordinate assumes a straight road over ``span`` unless the detector
used a road- or lane-relative column, and its reference direction (over ``t_cross - span`` to
``t_cross - span / 2``) is tilted when the maneuver has already started there, which distorts
the profile: take ``span`` well above half the longest duration, or a lateral column. A
maneuver longer than ``2 span`` is truncated: the fit reports ``truncated`` when the fitted
maneuver extends beyond the samples, but a much shorter window may be fitted as a shorter,
narrower maneuver. Aborted or double lane changes are not separated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.lane_change.events import LaneChangeEvents, _lateral, _sorted
from trajflow.registry import Registry
from trajflow.summary import Describable
from trajflow.trajectories import Trajectories

__all__ = [
    "LATERAL_PROFILES",
    "Cosine",
    "LateralFits",
    "LateralProfiles",
    "Linear",
    "Logistic",
    "Quintic",
    "compare_lateral_profiles",
    "fit_lateral_profile",
    "fit_lateral_profiles",
    "lateral_profiles",
]


def _s(z: ArrayLike) -> tuple[Any, Any]:
    s = np.asarray(z, float) + 0.5
    return np.clip(s, 0.0, 1.0), (s > 0.0) & (s < 1.0)


class Cosine:
    """Half-cosine shape (half-sine lateral speed)."""

    name = "cosine"
    bounded = True
    peak_rate = math.pi / 2
    peak_curvature = math.pi**2 / 2
    settings: dict[str, Any] = {}

    def fraction(self, z: ArrayLike) -> Any:
        """Share of the width reached at ``z``."""
        s, _ = _s(z)
        return (1.0 - np.cos(np.pi * s)) / 2.0

    def rate(self, z: ArrayLike) -> Any:
        """``df/dz``."""
        s, inside = _s(z)
        return np.where(inside, np.pi / 2 * np.sin(np.pi * s), 0.0)

    def curvature(self, z: ArrayLike) -> Any:
        """``d2f/dz2``."""
        s, inside = _s(z)
        return np.where(inside, np.pi**2 / 2 * np.cos(np.pi * s), 0.0)


class Quintic:
    """Minimum-jerk quintic shape."""

    name = "quintic"
    bounded = True
    peak_rate = 15.0 / 8.0
    peak_curvature = 10.0 / math.sqrt(3.0)
    settings: dict[str, Any] = {}

    def fraction(self, z: ArrayLike) -> Any:
        """Share of the width reached at ``z``."""
        s, _ = _s(z)
        return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)

    def rate(self, z: ArrayLike) -> Any:
        """``df/dz``."""
        s, inside = _s(z)
        return np.where(inside, 30.0 * s * s * (1.0 - s) ** 2, 0.0)

    def curvature(self, z: ArrayLike) -> Any:
        """``d2f/dz2``."""
        s, inside = _s(z)
        return np.where(inside, 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s), 0.0)


class Logistic:
    """Logistic shape; the duration spans the fractions ``q`` to ``1 - q``.

    Args:
        q: Fraction that defines start and end (0 < q < 0.5).
    """

    name = "logistic"
    bounded = False

    def __init__(self, q: float = 0.05) -> None:
        """Store ``q`` and the slope ``k``."""
        if not 0.0 < q < 0.5:
            raise ValueError("q must lie in (0, 0.5)")
        self.q = float(q)
        self.k = 2.0 * math.log((1.0 - q) / q)
        self.peak_rate = self.k / 4.0
        self.peak_curvature = self.k**2 / (6.0 * math.sqrt(3.0))
        self.settings = {"q": self.q}

    def fraction(self, z: ArrayLike) -> Any:
        """Share of the width reached at ``z``."""
        return 1.0 / (1.0 + np.exp(-self.k * np.asarray(z, float)))

    def rate(self, z: ArrayLike) -> Any:
        """``df/dz``."""
        f = self.fraction(z)
        return self.k * f * (1.0 - f)

    def curvature(self, z: ArrayLike) -> Any:
        """``d2f/dz2``."""
        f = self.fraction(z)
        return self.k**2 * f * (1.0 - f) * (1.0 - 2.0 * f)


class Linear:
    """Constant lateral speed between start and end."""

    name = "linear"
    bounded = True
    peak_rate = 1.0
    peak_curvature = math.inf
    settings: dict[str, Any] = {}

    def fraction(self, z: ArrayLike) -> Any:
        """Share of the width reached at ``z``."""
        return _s(z)[0]

    def rate(self, z: ArrayLike) -> Any:
        """``df/dz``."""
        return np.where(_s(z)[1], 1.0, 0.0)

    def curvature(self, z: ArrayLike) -> Any:
        """``d2f/dz2`` (0 inside; the ends are impulses)."""
        return np.zeros_like(np.asarray(z, float))


def _validate(cls: Any) -> None:
    obj = cls() if isinstance(cls, type) else cls
    need = ("name", "bounded", "fraction", "rate", "curvature", "peak_rate", "peak_curvature")
    missing = [a for a in need if not hasattr(obj, a)]
    if missing:
        raise TypeError(f"a lateral profile needs {', '.join(missing)}")


#: Lateral profile shapes by name (entry-point group ``trajflow.lateral_profiles``).
LATERAL_PROFILES: Registry[Any] = Registry("lateral profile", "trajflow.lateral_profiles",
                                           _validate)  # fmt: skip
for _c in (Cosine, Quintic, Logistic, Linear):
    LATERAL_PROFILES._builtin(_c.name, _c)


def _shape(model: Any) -> Any:
    if isinstance(model, str):
        return LATERAL_PROFILES[model]()
    return model() if isinstance(model, type) else model


@dataclass(frozen=True)
class LateralProfiles(Describable):
    """Lateral coordinate around each event.

    Attributes:
        t: Per event, times relative to ``t_cross`` (s).
        e: Per event, lateral coordinate (m, positive to the left, the detector's origin).
        t_cross: Crossing time per event (s).
        side: ``"left"`` or ``"right"`` per event.
        uid: Road user per event.
        settings: The detector settings used.
    """

    t: list[NDArray[np.float64]]
    e: list[NDArray[np.float64]]
    t_cross: NDArray[np.float64]
    side: NDArray[np.str_]
    uid: NDArray[np.int64]
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of events."""
        return len(self.t)


def lateral_profiles(traj: Trajectories, events: LaneChangeEvents,
                     span: float | None = None) -> LateralProfiles:  # fmt: skip
    """Lateral coordinate of every event in ``events`` (detected on ``traj``).

    Args:
        traj: The trajectories the events were detected on.
        events: Accepted events.
        span: Half-window (s); default the detector's ``span``.
    """
    st = events.settings
    sp = float(st.get("span", 6.0) if span is None else span)
    hand = 1.0 if st.get("handedness", "right") == "right" else -1.0
    lat = None
    if st.get("lateral_column") is not None:
        lat = np.asarray(traj.column(st["lateral_column"]), float) * (
            1.0 if st.get("lateral_left_positive", True) else -1.0)  # fmt: skip
    order = _sorted(traj)
    pos = np.empty(order.size, np.intp)
    pos[order] = np.arange(order.size)
    us = traj.uid[order]
    ts, es, tcs = [], [], []
    for rb, u in zip(events.row_before, events.uid, strict=True):
        a = int(np.searchsorted(us, u, "left"))
        b = int(np.searchsorted(us, u, "right"))
        tc, tw, e = _lateral(traj, order[a:b], int(pos[rb]) - a, hand, sp, lat)
        tcs.append(tc)
        ts.append(np.asarray([] if tw is None else tw - tc, float))
        es.append(np.asarray([] if e is None else e, float))
    cfg = {k: st.get(k) for k in ("method", "handedness", "lateral_column",
                                  "lateral_left_positive")}  # fmt: skip
    return LateralProfiles(ts, es, np.asarray(tcs, float), events.side.copy(),
                           events.uid.copy(), {**cfg, "span": sp})  # fmt: skip


def fit_lateral_profile(t: ArrayLike, e: ArrayLike, model: Any = "cosine",
                        durations: Sequence[float] = (2.0, 4.0, 6.0),
                        min_duration: float = 0.5) -> dict[str, Any]:  # fmt: skip
    """Least-squares fit of one lateral profile (see the module docstring).

    Args:
        t: Times (s; relative to the crossing, so ``t_c`` starts at 0).
        e: Lateral coordinate (m).
        model: Name in :data:`LATERAL_PROFILES` or a shape.
        durations: Starting durations (s); the best fit is kept.
        min_duration: Lower bound of ``T`` (s).

    Returns:
        ``t_c``, ``duration``, ``width``, ``offset``, ``rmse``, ``aic``, ``n``, ``converged``,
        ``truncated`` (the fitted maneuver extends beyond the samples), ``v_lat_peak``
        (m/s) and ``a_lat_peak`` (m/s^2).
    """
    from scipy.optimize import least_squares

    f = _shape(model)
    tt, ee = np.asarray(t, float), np.asarray(e, float)
    ok = np.isfinite(tt) & np.isfinite(ee)
    tt, ee = tt[ok], ee[ok]
    nan = float("nan")
    out: dict[str, Any] = {"t_c": nan, "duration": nan, "width": nan, "offset": nan,
                           "rmse": nan, "aic": nan, "n": int(tt.size), "converged": False,
                           "truncated": False, "v_lat_peak": nan, "a_lat_peak": nan}  # fmt: skip
    if tt.size < 6:
        return out
    lo_t, hi_t = float(tt.min()), float(tt.max())
    max_d = max(2.0 * (hi_t - lo_t), min_duration * 2)

    def res(p: Any) -> Any:
        return p[3] + p[2] * f.fraction((tt - p[0]) / p[1]) - ee

    w0 = float(np.median(ee[-3:]) - np.median(ee[:3]))
    best: Any = None
    for d0 in durations:
        p0 = np.array([0.0, min(max(float(d0), min_duration), max_d), w0 or 1.0,
                       float(np.median(ee[:3]))])  # fmt: skip
        try:
            r = least_squares(res, p0, bounds=([lo_t, min_duration, -np.inf, -np.inf],
                                               [hi_t, max_d, np.inf, np.inf]))  # fmt: skip
        except ValueError:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return out
    tc, dur, wd, off = (float(v) for v in best.x)
    rss = float(2.0 * best.cost)
    n = tt.size
    out.update(t_c=tc, duration=dur, width=wd, offset=off, rmse=math.sqrt(rss / n),
               aic=n * math.log(max(rss, 1e-300) / n) + 8.0, converged=bool(best.success),
               v_lat_peak=abs(wd) * float(f.peak_rate) / dur,
               a_lat_peak=abs(wd) * float(f.peak_curvature) / dur**2)  # fmt: skip
    out["truncated"] = bool(tc - dur / 2 < lo_t or tc + dur / 2 > hi_t)
    return out


_KEYS = ("t_c", "duration", "width", "offset", "rmse", "aic", "n", "converged", "truncated",
         "v_lat_peak", "a_lat_peak")


@dataclass(frozen=True)
class LateralFits:
    """Fitted profiles, one entry per event (keys of :func:`fit_lateral_profile` as arrays).

    ``t_start`` and ``t_end`` are absolute times (s): ``t_cross + t_c -+ duration / 2``.
    """

    model: str
    values: dict[str, NDArray[Any]]
    t_start: NDArray[np.float64]
    t_end: NDArray[np.float64]
    side: NDArray[np.str_]
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of events."""
        return int(self.t_start.size)

    @property
    def durations(self) -> NDArray[np.float64]:
        """Durations of converged, untruncated fits (s)."""
        v = self.values
        return np.asarray(v["duration"][v["converged"] & ~v["truncated"]], float)

    def describe(self) -> dict[str, Any]:
        """Aggregates only: counts, medians and quartiles of duration and peak values."""
        v = self.values
        good = v["converged"] & ~v["truncated"]

        def q(x: Any) -> list[float]:
            x = np.asarray(x, float)[good]
            x = x[np.isfinite(x)]
            return [float(np.quantile(x, p)) for p in (0.25, 0.5, 0.75)] if x.size else []

        return {"model": self.model, "n_events": len(self), "n_used": int(good.sum()),
                "n_truncated": int(v["truncated"].sum()),
                "n_not_converged": int((~v["converged"]).sum()),
                "duration_q": q(v["duration"]), "v_lat_peak_q": q(v["v_lat_peak"]),
                "a_lat_peak_q": q(v["a_lat_peak"]), "rmse_q": q(v["rmse"]),
                "settings": dict(self.settings)}  # fmt: skip


def fit_lateral_profiles(profiles: LateralProfiles, model: Any = "cosine",
                         **options: Any) -> LateralFits:  # fmt: skip
    """Fit ``model`` to every profile (options of :func:`fit_lateral_profile`)."""
    f = _shape(model)
    rows = [fit_lateral_profile(t, e, f, **options)
            for t, e in zip(profiles.t, profiles.e, strict=True)]  # fmt: skip
    vals = {k: np.asarray([r[k] for r in rows]) for k in _KEYS}
    if not rows:
        vals = {k: np.asarray([], bool if k in ("converged", "truncated") else float)
                for k in _KEYS}  # fmt: skip
    tc = profiles.t_cross + np.asarray(vals["t_c"], float)
    half = np.asarray(vals["duration"], float) / 2
    opts = {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in options.items()}
    return LateralFits(f.name, vals, tc - half, tc + half, profiles.side.copy(),
                       {**profiles.settings, "shape": dict(f.settings), **opts})  # fmt: skip


def compare_lateral_profiles(profiles: LateralProfiles,
                             models: Sequence[Any] | None = None,
                             **options: Any) -> dict[str, Any]:  # fmt: skip
    """Fit several shapes to the same profiles and compare them.

    Returns:
        ``fits`` (name -> :class:`LateralFits`) and ``table`` (per shape: events used, median
        RMSE, median AIC, and ``n_best``, the events where the shape has the lowest AIC among
        the shapes that converged on it).
    """
    names = list(models) if models is not None else list(LATERAL_PROFILES)
    fits: dict[str, LateralFits] = {}
    for m in names:
        fi = fit_lateral_profiles(profiles, m, **options)
        fits[fi.model] = fi
    keys = list(fits)
    aic: Any = np.zeros((len(keys), 0))
    if keys and len(profiles):
        aic = np.array([np.where(fits[k].values["converged"], fits[k].values["aic"], np.inf)
                        for k in keys])  # fmt: skip
    has = np.isfinite(aic).any(axis=0) if aic.size else np.zeros(0, bool)
    best = np.argmin(aic, axis=0) if aic.size else np.zeros(0, int)
    table: list[dict[str, Any]] = []
    for i, k in enumerate(keys):
        v = fits[k].values
        c = np.asarray(v["converged"], bool)

        def med(x: Any, c: Any = c) -> float:
            x = np.asarray(x, float)[c]
            return float(np.median(x)) if x.size else float("nan")

        table.append({"model": k, "n_converged": int(c.sum()), "rmse_median": med(v["rmse"]),
                      "aic_median": med(v["aic"]),
                      "n_best": int(np.sum(has & (best == i)))})  # fmt: skip
    return {"fits": fits, "table": table}
