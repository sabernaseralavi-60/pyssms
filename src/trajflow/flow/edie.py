r"""Generalised (Edie) traffic quantities from trajectories on time-space regions.

For a region :math:`A` of the time-space plane (time ``t`` in s, road coordinate ``s`` in m)
with area :math:`|A|` (m s), Edie's definitions (Daganzo 1997, ch. 4; Treiber and Kesting 2025,
ch. 2; Ni 2026, ch. 2-3; Hoogendoorn, ch. 2) are

.. math::  q = \frac{\sum_i d_i}{|A|}, \qquad k = \frac{\sum_i t_i}{|A|}, \qquad
           v = \frac{q}{k} = \frac{\sum_i d_i}{\sum_i t_i},

where :math:`d_i` is the distance travelled and :math:`t_i` the time spent in :math:`A` by
road user :math:`i`. Here a trajectory is the polyline through its samples in the ``(t, s)``
plane (linear between samples, as in the detector module), so its part inside a convex region is
found exactly by clipping (Cyrus-Beck). Distances are signed ``Δs``: use a reference line per
direction of travel. Gaps between samples are bridged unless longer than ``max_gap``.

* :class:`Region`: any convex polygon in ``(t, s)``; :meth:`Region.rectangle` (fixed
  section and interval) and :meth:`Region.moving` (a section moving at constant speed: the
  region of a moving observer) are the usual cases. In stationary traffic every region gives
  the same ``q`` and ``k`` (micro-macro equivalence; tested on synthetic streams).
* :func:`edie`, :func:`edie_grid` (rectangular cells), per lane through a lane column (a
  segment between two samples belongs to the lane of its first sample).
* :func:`moving_observer`: road users passing a moving observer minus those it overtakes;
  in stationary traffic ``net / T = q - k v_obs``.
* :func:`snapshot`: instantaneous density, space-mean speed and its variance at one time.
* :func:`edie_area`: two-dimensional quantities on a convex area of the plane (Treiber and
  Kesting 2025, sec. 2.5): density ``sum t_i / (|S| T)`` (veh/m^2), flow vector
  ``sum Δx_i / (|S| T)`` (veh/(m s)) and the mean velocity vector.

The road coordinate comes from ``road`` (:class:`.RoadCoordinates`) or from an ``s`` column made
by :meth:`.RoadCoordinates.annotate`; nothing is taken from ``x`` silently.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.summary import Describable

__all__ = [
    "AreaQuantities",
    "EdieGrid",
    "EdieResult",
    "MovingObserverCounts",
    "Region",
    "edie",
    "edie_area",
    "edie_grid",
    "moving_observer",
    "snapshot",
]

FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- regions
def _shoelace(v: FloatArray) -> float:
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _convex_ccw(v: ArrayLike, what: str) -> FloatArray:
    p = np.asarray(v, float)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 3:
        raise ValueError(f"{what}: need at least 3 vertices of shape (k, 2)")
    if _shoelace(p) < 0:
        p = p[::-1].copy()
    if not _shoelace(p) > 0:
        raise ValueError(f"{what}: zero area")
    e = np.roll(p, -1, axis=0) - p
    cr = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    if np.any(cr < -1e-12 * np.abs(cr).max()):
        raise ValueError(f"{what}: polygon is not convex (split it into convex parts)")
    return p


@dataclass(frozen=True, eq=False)
class Region:
    """Convex polygon in the ``(t, s)`` plane (vertices ``(k, 2)`` as ``[t, s]``).

    Attributes:
        vertices: Counter-clockwise vertices (reordered if given clockwise).
        label: Description.
    """

    vertices: FloatArray
    label: str = ""

    def __post_init__(self) -> None:
        """Check convexity and orient counter-clockwise."""
        object.__setattr__(self, "vertices", _convex_ccw(self.vertices, "region"))

    @classmethod
    def rectangle(cls, t0: float, t1: float, s0: float, s1: float) -> Region:
        """Section ``[s0, s1]`` during ``[t0, t1]``."""
        if not (t1 > t0 and s1 > s0):
            raise ValueError("need t1 > t0 and s1 > s0")
        return cls(np.array([[t0, s0], [t1, s0], [t1, s1], [t0, s1]], float),
                   f"t [{t0:g}, {t1:g}] s [{s0:g}, {s1:g}]")  # fmt: skip

    @classmethod
    def moving(cls, t0: float, t1: float, s0: float, length: float, speed: float) -> Region:
        """Section ``[s0 + v (t - t0), s0 + length + v (t - t0)]`` during ``[t0, t1]``."""
        if not (t1 > t0 and length > 0):
            raise ValueError("need t1 > t0 and length > 0")
        ds = speed * (t1 - t0)
        return cls(np.array([[t0, s0], [t1, s0 + ds], [t1, s0 + ds + length],
                             [t0, s0 + length]], float),
                   f"moving at {speed:g} m/s from t {t0:g}, "
                   f"s [{s0:g}, {s0 + length:g}]")  # fmt: skip

    @property
    def area(self) -> float:
        """Area (m s)."""
        return _shoelace(self.vertices)

    def describe(self) -> dict[str, Any]:
        """Vertices, area and label."""
        return {"vertices": self.vertices.tolist(), "area": self.area, "label": self.label}


# --------------------------------------------------------------------------- segments
def _road_s(traj: Any, road: Any, s_column: str) -> FloatArray:
    if road is not None:
        return np.asarray(road.project(traj.x, traj.y)["s"], float)
    if s_column in traj.columns:
        return np.asarray(traj.columns[s_column], float)
    raise KeyError(f"no road coordinate: give road= or add a {s_column!r} column "
                   "(RoadCoordinates.annotate)")  # fmt: skip


def _keep(traj: Any, uids: ArrayLike | None, kinds: Sequence[str] | None) -> NDArray[np.bool_]:
    m = np.ones(len(traj), bool)
    if uids is not None:
        m &= np.isin(traj.uid, np.asarray(uids))
    if kinds is not None:
        m &= np.isin(traj.uid, np.unique(traj.uid[np.isin(traj.kind, kinds)]))
    return m


def _segments(traj: Any, s: FloatArray, lane_column: str | None, lanes: Sequence[int] | None,
              uids: ArrayLike | None, kinds: Sequence[str] | None,
              max_gap: float | None) -> dict[str, NDArray[Any]]:  # fmt: skip
    """Consecutive sample pairs of each road user: ``ta, tb, sa, sb, uid, lane``."""
    keep = _keep(traj, uids, kinds) & np.isfinite(s)
    t, uid, sv = np.asarray(traj.t, float)[keep], np.asarray(traj.uid)[keep], s[keep]
    lane = (np.asarray(traj.column(lane_column)).astype(np.int64)[keep] if lane_column
            else np.full(t.size, -1, np.int64))  # fmt: skip
    o = np.lexsort((t, uid))
    t, uid, sv, lane = t[o], uid[o], sv[o], lane[o]
    ok = (uid[1:] == uid[:-1]) & (np.diff(t) > 0)
    if max_gap is not None:
        ok &= np.diff(t) <= max_gap
    if lanes is not None:
        if not lane_column:
            raise ValueError("lanes= needs lane_column=")
        ok &= np.isin(lane[:-1], np.asarray(lanes))
    return {"ta": t[:-1][ok], "tb": t[1:][ok], "sa": sv[:-1][ok], "sb": sv[1:][ok],
            "uid": uid[:-1][ok], "lane": lane[:-1][ok]}  # fmt: skip


def _clip(p0: FloatArray, d: FloatArray, poly: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Cyrus-Beck: parameter interval ``[lo, hi]`` of ``p0 + λ d`` (λ in [0, 1]) in ``poly``."""
    lo: NDArray[Any] = np.zeros(p0.shape[0])
    hi: NDArray[Any] = np.ones(p0.shape[0])
    for k in range(poly.shape[0]):
        v, w = poly[k], poly[(k + 1) % poly.shape[0]]
        nx, ny = -(w[1] - v[1]), w[0] - v[0]  # inward normal of a ccw polygon
        num = nx * (p0[:, 0] - v[0]) + ny * (p0[:, 1] - v[1])
        den = nx * d[:, 0] + ny * d[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = -num / den
        lo = np.where(den > 0, np.maximum(lo, lam), lo)
        hi = np.where(den < 0, np.minimum(hi, lam), hi)
        out = (den == 0) & (num < 0)
        hi = np.where(out, -1.0, hi)
    return lo, hi


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class EdieResult:
    """Generalised quantities on one region.

    Attributes:
        flow: ``q`` (veh/s).
        density: ``k`` (veh/m).
        speed: ``v = q / k`` (m/s; space-mean).
        total_distance: Sum of distances in the region (m).
        total_time: Sum of times in the region (s).
        area: Region area (m s).
        n_users: Road users with time in the region.
        settings: Region and options.
    """

    flow: float
    density: float
    speed: float
    total_distance: float
    total_time: float
    area: float
    n_users: int
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """All values; flow also in veh/h and density in veh/km."""
        return {"flow": self.flow, "flow_veh_per_h": self.flow * 3600, "density": self.density,
                "density_veh_per_km": self.density * 1000, "speed": self.speed,
                "total_distance": self.total_distance, "total_time": self.total_time,
                "area": self.area, "n_users": self.n_users, "settings": self.settings}  # fmt: skip


def _opts(road: Any, s_column: str, lane_column: str | None, lanes: Sequence[int] | None,
          max_gap: float | None) -> dict[str, Any]:  # fmt: skip
    return {"road": road.describe() if road is not None else None,
            "s_column": None if road is not None else s_column, "lane_column": lane_column,
            "lanes": list(lanes) if lanes is not None else None, "max_gap": max_gap,
            "segment_lane": "lane of the first sample", "interpolation": "linear"}  # fmt: skip


def edie(traj: Any, region: Region, *, road: Any = None, s_column: str = "s",
         lane_column: str | None = None, lanes: Sequence[int] | None = None,
         uids: ArrayLike | None = None, kinds: Sequence[str] | None = None,
         max_gap: float | None = None) -> EdieResult:  # fmt: skip
    """Edie's ``q``, ``k``, ``v`` on ``region`` (see the module docstring).

    Args:
        traj: :class:`.Trajectories`.
        region: Convex ``(t, s)`` region.
        road: Reference line giving ``s``; else the ``s_column`` column.
        s_column: Column with ``s`` when ``road`` is not given.
        lane_column: Lane column (needed for ``lanes``).
        lanes: Only segments that start in these lanes.
        uids: Only these road users.
        kinds: Only these road-user classes.
        max_gap: Sample gaps longer than this (s) are not bridged.
    """
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    p0 = np.column_stack([sg["ta"], sg["sa"]])
    d = np.column_stack([sg["tb"] - sg["ta"], sg["sb"] - sg["sa"]])
    lo, hi = _clip(p0, d, region.vertices)
    frac = np.clip(hi - lo, 0.0, None)
    ttd = float(np.sum(frac * d[:, 1]))
    ttt = float(np.sum(frac * d[:, 0]))
    a = region.area
    users = int(np.unique(sg["uid"][frac > 0]).size)
    return EdieResult(ttd / a, ttt / a, ttd / ttt if ttt > 0 else math.nan, ttd, ttt, a, users,
                      {"region": region.describe(),
                       **_opts(road, s_column, lane_column, lanes, max_gap)})  # fmt: skip


@dataclass(frozen=True, eq=False)
class EdieGrid:
    """Edie quantities on rectangular cells; arrays of shape ``(n_t, n_s)``.

    Attributes:
        t_edges: Interval edges (s).
        s_edges: Section edges (m).
        flow: veh/s.
        density: veh/m.
        speed: m/s (``NaN`` in empty cells).
        total_distance: m.
        total_time: s.
        settings: Options.
    """

    t_edges: FloatArray
    s_edges: FloatArray
    flow: FloatArray
    density: FloatArray
    speed: FloatArray
    total_distance: FloatArray
    total_time: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Shape, ranges and settings."""
        return {"shape": list(self.flow.shape), "t_range": [float(self.t_edges[0]),
                float(self.t_edges[-1])], "s_range": [float(self.s_edges[0]),
                float(self.s_edges[-1])], "settings": self.settings}  # fmt: skip


def edie_grid(traj: Any, t_edges: ArrayLike, s_edges: ArrayLike, *, road: Any = None,
              s_column: str = "s", lane_column: str | None = None,
              lanes: Sequence[int] | None = None, uids: ArrayLike | None = None,
              kinds: Sequence[str] | None = None,
              max_gap: float | None = None) -> EdieGrid:  # fmt: skip
    """Edie's quantities on the cells ``[t_edges[i], t_edges[i+1]) x [s_edges[j], s_edges[j+1])``.

    Arguments as :func:`edie`; the edges must be increasing.
    """
    te, se = np.asarray(t_edges, float), np.asarray(s_edges, float)
    if te.size < 2 or se.size < 2 or np.any(np.diff(te) <= 0) or np.any(np.diff(se) <= 0):
        raise ValueError("edges must be increasing with at least two values")
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    nt, ns = te.size - 1, se.size - 1
    ttd = np.zeros((nt, ns))
    ttt = np.zeros((nt, ns))
    ta, tb, sa, sb = sg["ta"], sg["tb"], sg["sa"], sg["sb"]
    ia = np.searchsorted(te, ta, side="right") - 1
    ib = np.searchsorted(te, tb, side="right") - 1
    ja = np.searchsorted(se, sa, side="right") - 1
    jb = np.searchsorted(se, sb, side="right") - 1
    whole = (ia == ib) & (ja == jb) & (ia >= 0) & (ia < nt) & (ja >= 0) & (ja < ns)
    np.add.at(ttd, (ia[whole], ja[whole]), (sb - sa)[whole])
    np.add.at(ttt, (ia[whole], ja[whole]), (tb - ta)[whole])
    for k in np.flatnonzero(~whole):
        lam = [0.0, 1.0]
        dt, ds = tb[k] - ta[k], sb[k] - sa[k]
        inner_t = te[(te > ta[k]) & (te < tb[k])]
        lam.extend(((inner_t - ta[k]) / dt).tolist())
        if ds != 0:
            lo_s, hi_s = min(sa[k], sb[k]), max(sa[k], sb[k])
            inner_s = se[(se > lo_s) & (se < hi_s)]
            lam.extend(((inner_s - sa[k]) / ds).tolist())
        lam_arr = np.unique(np.asarray(lam))
        mid = 0.5 * (lam_arr[1:] + lam_arr[:-1])
        dl = np.diff(lam_arr)
        i = np.searchsorted(te, ta[k] + mid * dt, side="right") - 1
        j = np.searchsorted(se, sa[k] + mid * ds, side="right") - 1
        ok = (i >= 0) & (i < nt) & (j >= 0) & (j < ns)
        np.add.at(ttd, (i[ok], j[ok]), dl[ok] * ds)
        np.add.at(ttt, (i[ok], j[ok]), dl[ok] * dt)
    area = np.outer(np.diff(te), np.diff(se))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(ttt > 0, ttd / ttt, np.nan)
    return EdieGrid(te, se, ttd / area, ttt / area, v, ttd, ttt,
                    _opts(road, s_column, lane_column, lanes, max_gap))  # fmt: skip


# --------------------------------------------------------------------------- moving observer
@dataclass(frozen=True, eq=False)
class MovingObserverCounts(Describable):
    """Passings of an observer moving at constant speed along ``s``.

    Attributes:
        passing: Road users that pass the observer (from behind to ahead).
        overtaken: Road users the observer passes.
        net: ``passing - overtaken``.
        relative_flow: ``net / T`` (veh/s); ``q - k v_obs`` in stationary traffic.
        times: Passing times (s), ``+1``/``-1`` per event in ``sign``.
        sign: Event sign.
        settings: Observer and options.
    """

    passing: int
    overtaken: int
    net: int
    relative_flow: float
    times: FloatArray
    sign: NDArray[np.int64]
    settings: dict[str, Any] = field(default_factory=dict)


def moving_observer(traj: Any, s0: float, speed: float, t0: float, t1: float, *,
                    road: Any = None, s_column: str = "s", lane_column: str | None = None,
                    lanes: Sequence[int] | None = None, uids: ArrayLike | None = None,
                    kinds: Sequence[str] | None = None,
                    max_gap: float | None = None) -> MovingObserverCounts:  # fmt: skip
    """Count road users passing an observer at ``s0 + speed (t - t0)`` during ``[t0, t1)``.

    Only observed trajectories count: keep the observer inside the observed section.
    Other arguments as :func:`edie`.
    """
    if not t1 > t0:
        raise ValueError("need t1 > t0")
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    ra = sg["sa"] - (s0 + speed * (sg["ta"] - t0))
    rb = sg["sb"] - (s0 + speed * (sg["tb"] - t0))
    up = (ra < 0) & (rb >= 0)
    down = (ra >= 0) & (rb < 0)
    ev = up | down
    with np.errstate(divide="ignore", invalid="ignore"):
        tc = sg["ta"] + (-ra / (rb - ra)) * (sg["tb"] - sg["ta"])
    ev &= (tc >= t0) & (tc < t1)
    sign = np.where(up, 1, -1)[ev].astype(np.int64)
    tcs = tc[ev]
    o = np.argsort(tcs, kind="stable")
    n_up, n_down = int((sign > 0).sum()), int((sign < 0).sum())
    return MovingObserverCounts(n_up, n_down, n_up - n_down, (n_up - n_down) / (t1 - t0),
                                tcs[o], sign[o],
                                {"s0": s0, "speed": speed, "t0": t0, "t1": t1,
                                 **_opts(road, s_column, lane_column, lanes, max_gap)})  # fmt: skip


# --------------------------------------------------------------------------- snapshot
def snapshot(traj: Any, t: float, s_lo: float, s_hi: float, *, road: Any = None,
             s_column: str = "s", lane_column: str | None = None,
             lanes: Sequence[int] | None = None, uids: ArrayLike | None = None,
             kinds: Sequence[str] | None = None,
             max_gap: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Instantaneous quantities on ``[s_lo, s_hi)`` at time ``t`` (aerial-photo view).

    Returns:
        ``{"count", "density" (veh/m), "mean_speed" (space-mean, m/s), "speed_variance"
        ((m/s)^2, ddof 1), "uid", "s", "speed"}``; speeds are ``Δs/Δt`` of the segment
        around ``t``.
    """
    if not s_hi > s_lo:
        raise ValueError("need s_hi > s_lo")
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    on = (sg["ta"] <= t) & (t < sg["tb"])
    f = (t - sg["ta"][on]) / (sg["tb"][on] - sg["ta"][on])
    s = sg["sa"][on] + f * (sg["sb"][on] - sg["sa"][on])
    v = (sg["sb"][on] - sg["sa"][on]) / (sg["tb"][on] - sg["ta"][on])
    inside = (s >= s_lo) & (s < s_hi)
    n = int(inside.sum())
    vi = v[inside]
    return {"count": n, "density": n / (s_hi - s_lo),
            "mean_speed": float(vi.mean()) if n else math.nan,
            "speed_variance": float(vi.var(ddof=1)) if n > 1 else math.nan,
            "uid": sg["uid"][on][inside], "s": s[inside], "speed": vi}  # fmt: skip


# --------------------------------------------------------------------------- 2D
@dataclass(frozen=True)
class AreaQuantities(Describable):
    """Two-dimensional generalised quantities on a convex area during ``[t0, t1]``.

    Attributes:
        density: Total time in the area over ``|S| T`` (veh/m^2).
        flow: Flow vector ``(Q_x, Q_y)`` (veh/(m s)).
        intensity: Total path length over ``|S| T`` (veh/(m s)); equals ``|flow|`` when all
            move in one direction.
        velocity: ``flow / density`` (m/s).
        total_time: s.
        area: ``|S|`` (m^2).
        duration: ``T`` (s).
        n_users: Road users with time in the area.
        settings: Polygon and options.
    """

    density: float
    flow: tuple[float, float]
    intensity: float
    velocity: tuple[float, float]
    total_time: float
    area: float
    duration: float
    n_users: int
    settings: dict[str, Any] = field(default_factory=dict)


def edie_area(traj: Any, polygon: ArrayLike, t0: float, t1: float, *,
              uids: ArrayLike | None = None, kinds: Sequence[str] | None = None,
              max_gap: float | None = None) -> AreaQuantities:  # fmt: skip
    """Edie's definitions on the convex area ``polygon`` (``(k, 2)`` x, y) during ``[t0, t1]``.

    Suited to mixed and two-dimensional traffic (pedestrians, cyclists, intersections).
    """
    if not t1 > t0:
        raise ValueError("need t1 > t0")
    poly = _convex_ccw(polygon, "area")
    keep = _keep(traj, uids, kinds)
    t, uid = np.asarray(traj.t, float)[keep], np.asarray(traj.uid)[keep]
    x, y = np.asarray(traj.x, float)[keep], np.asarray(traj.y, float)[keep]
    o = np.lexsort((t, uid))
    t, uid, x, y = t[o], uid[o], x[o], y[o]
    ok = (uid[1:] == uid[:-1]) & (np.diff(t) > 0)
    if max_gap is not None:
        ok &= np.diff(t) <= max_gap
    ta, dt = t[:-1][ok], np.diff(t)[ok]
    p0 = np.column_stack([x[:-1][ok], y[:-1][ok]])
    d = np.column_stack([np.diff(x)[ok], np.diff(y)[ok]])
    lo, hi = _clip(p0, d, poly)
    lo = np.maximum(lo, (t0 - ta) / dt)
    hi = np.minimum(hi, (t1 - ta) / dt)
    frac = np.clip(hi - lo, 0.0, None)
    st = float(abs(_shoelace(poly)))
    norm = st * (t1 - t0)
    ttt = float(np.sum(frac * dt))
    qx, qy = float(np.sum(frac * d[:, 0])) / norm, float(np.sum(frac * d[:, 1])) / norm
    inten = float(np.sum(frac * np.hypot(d[:, 0], d[:, 1]))) / norm
    k = ttt / norm
    vel = (qx / k, qy / k) if k > 0 else (math.nan, math.nan)
    return AreaQuantities(k, (qx, qy), inten, vel, ttt, st, t1 - t0,
                          int(np.unique(uid[:-1][ok][frac > 0]).size),
                          {"polygon": poly.tolist(), "t0": t0, "t1": t1, "max_gap": max_gap,
                           "interpolation": "linear"})  # fmt: skip
