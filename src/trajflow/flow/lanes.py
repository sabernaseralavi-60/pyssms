r"""Lane use: lane flow distribution, lane use by speed, lane-change rates and overtakings.

* :func:`lane_flow_distribution`: from per-lane detector aggregates, the flow of each lane and
  its share of the total in every interval, and the mean shares as a function of the total flow
  (:meth:`LaneFlowDistribution.binned`), ordered from the driver's left to right when an order
  is given.
* :func:`lane_use`: share of the passages in each lane by classes of a per-passage quantity
  (spot speed by default, or e.g. the body length to separate trucks).
* :func:`lane_change_rates`: lane changes per unit area of the ``(t, s)`` plane, counted where
  the reference point crosses into the new lane (``t_cross`` and ``s`` interpolated between the
  two rows around it), with Edie's ``q``, ``k``, ``v`` of the same region over all lanes. The
  rate ``r = n / |A|`` is also given per km and hour (``r`` times 3.6e6) and per vehicle
  kilometre (``n / total distance``), the form that relates lane-changing intensity to density
  (Treiber and Kesting 2025, sec. 17.3).
* :func:`overtakings`: on a section ``[s0, s1]``, pairs of users who cross ``s0`` in one order
  and ``s1`` in the other; each such pair is one net overtaking (an overtaking undone inside the
  section counts zero). The users' first upward crossings are used (``s`` reaches the station);
  the count is per vehicle kilometre too (Hoogendoorn, ch. 3).

Road coordinates come from ``road`` (:class:`.RoadCoordinates`) or an ``s`` column, as in
:mod:`trajflow.flow.edie`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "LaneChangeRates",
    "LaneFlowDistribution",
    "LaneUse",
    "Overtakings",
    "lane_change_rates",
    "lane_flow_distribution",
    "lane_use",
    "overtakings",
]

FloatArray = NDArray[np.float64]


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


def _lane_order(present: Sequence[int], order: Sequence[int] | None) -> list[int]:
    if order is None:
        return sorted(int(k) for k in present)
    missing = sorted(set(int(k) for k in present) - set(int(k) for k in order))
    if missing:
        raise ValueError(f"lanes {missing} are not in order")
    return [int(k) for k in order]


# --------------------------------------------------------------------------- distribution
@dataclass(frozen=True, eq=False)
class LaneFlowDistribution:
    """Flow per lane and interval, and lane shares.

    Attributes:
        start: Interval starts (s).
        lanes: Lane ids (columns), left to right when an order was given.
        flow: ``(n_intervals, n_lanes)`` flows (veh/s).
        total: Total flow per interval (veh/s).
        share: ``flow / total`` (``NaN`` for an empty interval).
        settings: Source aggregates and order.
    """

    start: FloatArray
    lanes: tuple[int, ...]
    flow: FloatArray
    total: FloatArray
    share: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def binned(self, edges: ArrayLike | int = 10) -> dict[str, Any]:
        """Mean and standard deviation of the shares by classes of the total flow.

        Args:
            edges: Class edges of the total flow (veh/s), or a number of equal-width classes.
        """
        tot = self.total
        if isinstance(edges, (int, np.integer)):
            pos = tot[tot > 0]
            e = np.linspace(float(pos.min()), float(pos.max()), int(edges) + 1)
        else:
            e = _f(edges)
        b = np.clip(np.searchsorted(e, tot, side="right") - 1, 0, e.size - 2)
        ok = (tot > 0) & (tot >= e[0]) & (tot <= e[-1])
        n = np.array([int(np.sum(ok & (b == i))) for i in range(e.size - 1)])
        mean = np.full((e.size - 1, len(self.lanes)), math.nan)
        sd = np.full_like(mean, math.nan)
        for i in range(e.size - 1):
            m = ok & (b == i)
            if m.any():
                mean[i] = self.share[m].mean(axis=0)
                if m.sum() > 1:
                    sd[i] = self.share[m].std(axis=0, ddof=1)
        return {"edges": e, "centre": 0.5 * (e[1:] + e[:-1]), "n": n, "lanes": self.lanes,
                "mean_share": mean, "sd_share": sd}  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Overall share per lane (passage weighted), flows in veh/h, settings."""
        tot = float(self.flow.sum())
        return {"n_intervals": int(self.start.size), "lanes": list(self.lanes),
                "overall_share": {str(k): float(self.flow[:, j].sum() / tot) if tot else
                                  math.nan for j, k in enumerate(self.lanes)},
                "total_flow_veh_per_h": [float(self.total.min() * 3600),
                                         float(self.total.max() * 3600)],
                "settings": self.settings}  # fmt: skip


def lane_flow_distribution(aggregates: Any,
                           order: Sequence[int] | None = None) -> LaneFlowDistribution:
    """Lane flow distribution from per-lane :class:`.DetectorAggregates` (``by_lane=True``).

    Args:
        aggregates: The aggregates.
        order: Lane ids from the driver's left to right (e.g. ``LaneSet.order[d]``); default
            ascending ids.
    """
    if not aggregates.settings.get("by_lane", True):
        raise ValueError("aggregates must be per lane (aggregate(..., by_lane=True))")
    lanes = _lane_order(np.unique(aggregates.lane).tolist(), order)
    starts = np.unique(_f(aggregates.start))
    q = np.zeros((starts.size, len(lanes)))
    ti = np.searchsorted(starts, _f(aggregates.start))
    col = {k: j for j, k in enumerate(lanes)}
    for i, ln, fl in zip(ti, np.asarray(aggregates.lane), _f(aggregates.flow), strict=True):
        if int(ln) in col:
            q[i, col[int(ln)]] = fl
    tot = q.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(tot[:, None] > 0, q / tot[:, None], math.nan)
    return LaneFlowDistribution(starts, tuple(lanes), q, tot, share,
                                {"order": "given" if order is not None else "ascending ids",
                                 "aggregates": aggregates.settings})  # fmt: skip


@dataclass(frozen=True, eq=False)
class LaneUse:
    """Passages per lane by classes of a per-passage quantity.

    Attributes:
        edges: Class edges.
        lanes: Lane ids.
        counts: ``(n_classes, n_lanes)`` passages.
        share: Row shares (``NaN`` for empty classes).
        settings: Quantity and order.
    """

    edges: FloatArray
    lanes: tuple[int, ...]
    counts: NDArray[np.int64]
    share: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Edges, counts and shares as lists."""
        return {"edges": self.edges.tolist(), "lanes": list(self.lanes),
                "counts": self.counts.tolist(), "share": self.share.tolist(),
                "settings": self.settings}  # fmt: skip


def lane_use(data: Any, edges: ArrayLike, *, values: ArrayLike | None = None,
             order: Sequence[int] | None = None, quantity: str = "speed") -> LaneUse:
    """Share of passages per lane by classes of ``values`` (default the spot speeds).

    Args:
        data: :class:`.SingleVehicleData` with a lane column.
        edges: Class edges (passages outside are left out).
        values: One value per passage (default ``data.speed``).
        order: Lane ids from left to right.
        quantity: Name recorded for ``values``.
    """
    x = _f(data.speed if values is None else values)
    lane = np.asarray(data.lane)
    if x.shape != lane.shape:
        raise ValueError("one value per passage needed")
    e = _f(edges)
    lanes = _lane_order(np.unique(lane).tolist(), order)
    b = np.searchsorted(e, x, side="right") - 1
    ok = np.isfinite(x) & (b >= 0) & (b < e.size - 1)
    b = np.where(x == e[-1], e.size - 2, b)
    ok |= np.isfinite(x) & (x == e[-1])
    c = np.zeros((e.size - 1, len(lanes)), np.int64)
    for j, k in enumerate(lanes):
        m = ok & (lane == k)
        c[:, j] = np.bincount(b[m], minlength=e.size - 1)
    rs = c.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where(rs > 0, c / rs, math.nan)
    return LaneUse(e, tuple(lanes), c, sh, {"quantity": quantity, "n_outside": int((~ok).sum()),
                                            "order": "given" if order is not None
                                            else "ascending ids"})  # fmt: skip


# --------------------------------------------------------------------------- lane changes
def _inside(vertices: FloatArray, t: FloatArray, s: FloatArray) -> NDArray[np.bool_]:
    """Points in a counter-clockwise convex polygon (boundary included)."""
    v = vertices
    w = np.roll(v, -1, axis=0)
    cross = ((w[:, 0] - v[:, 0])[:, None] * (s[None, :] - v[:, 1][:, None])
             - (w[:, 1] - v[:, 1])[:, None] * (t[None, :] - v[:, 0][:, None]))  # fmt: skip
    out: NDArray[np.bool_] = np.all(cross >= -1e-9, axis=0)
    return out


@dataclass(frozen=True, eq=False)
class LaneChangeRates:
    """Lane changes per region with the region's traffic state.

    Attributes:
        n_changes: Lane changes in each region.
        n_left: To the left.
        n_right: To the right.
        area: ``|A|`` (m s).
        rate: ``n / |A|`` (1/(m s)).
        rate_per_km_h: ``rate * 3.6e6`` (1/(km h)).
        per_vehicle_km: ``n / total distance * 1000`` (1/veh-km).
        flow: Edie flow over all lanes (veh/s).
        density: Edie density over all lanes (veh/m).
        speed: Edie space-mean speed (m/s).
        n_outside: Events outside every region.
        settings: Regions, road and event settings.
    """

    n_changes: NDArray[np.int64]
    n_left: NDArray[np.int64]
    n_right: NDArray[np.int64]
    area: FloatArray
    rate: FloatArray
    rate_per_km_h: FloatArray
    per_vehicle_km: FloatArray
    flow: FloatArray
    density: FloatArray
    speed: FloatArray
    n_outside: int
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of regions."""
        return int(self.area.size)

    def describe(self) -> dict[str, Any]:
        """Totals and overall rates (veh/km, veh/h, 1/(km h), 1/veh-km)."""
        n, a = int(self.n_changes.sum()), float(self.area.sum())
        dist = float(np.sum(self.flow * self.area))
        return {"regions": len(self), "n_changes": n, "n_left": int(self.n_left.sum()),
                "n_right": int(self.n_right.sum()), "n_outside": self.n_outside,
                "rate_per_km_h": n / a * 3.6e6 if a else math.nan,
                "per_vehicle_km": n / dist * 1000 if dist else math.nan,
                "density_veh_per_km": [float(np.nanmin(self.density) * 1000),
                                       float(np.nanmax(self.density) * 1000)],
                "settings": self.settings}  # fmt: skip


def lane_change_rates(traj: Any, events: Any, regions: Sequence[Any], *, road: Any = None,
                      s_column: str = "s", uids: ArrayLike | None = None,
                      kinds: Sequence[str] | None = None,
                      max_gap: float | None = None) -> LaneChangeRates:  # fmt: skip
    """Lane-change rates of :class:`.LaneChangeEvents` in convex ``(t, s)`` regions.

    Args:
        traj: The trajectories the events were detected on (rows are matched by index).
        events: :class:`.LaneChangeEvents`.
        regions: :class:`.Region` objects (e.g. rectangles of a grid).
        road: Reference line giving ``s``; else the ``s_column`` column.
        s_column: Column with ``s``.
        uids: Only events and traffic of these users.
        kinds: Only these road-user classes (events and traffic).
        max_gap: Passed to :func:`.edie`.
    """
    from trajflow.flow.edie import _road_s, edie

    s_all = _road_s(traj, road, s_column)
    rb, ra = np.asarray(events.row_before), np.asarray(events.row_after)
    if rb.size and (rb.max() >= len(traj) or np.any(np.asarray(traj.uid)[rb] != events.uid)):
        raise ValueError("events do not belong to traj (row indices or ids differ)")
    tb, ta = _f(traj.t)[rb], _f(traj.t)[ra]
    f = np.clip((_f(events.t_cross) - tb) / np.where(ta > tb, ta - tb, 1.0), 0, 1)
    sc = s_all[rb] + f * (s_all[ra] - s_all[rb])
    tc = _f(events.t_cross)
    keep = np.ones(tc.size, bool)
    if uids is not None:
        keep &= np.isin(events.uid, np.asarray(uids))
    if kinds is not None:
        keep &= np.isin(np.asarray(traj.kind)[rb], np.asarray(kinds))
    side = np.asarray(events.side)
    rows: dict[str, list[float]] = {k: [] for k in ("n", "l", "r", "a", "q", "k", "v", "d")}
    hit = np.zeros(tc.size, bool)
    for reg in regions:
        m = keep & _inside(reg.vertices, tc, sc)
        hit |= m
        e = edie(traj, reg, road=road, s_column=s_column, uids=uids, kinds=kinds,
                 max_gap=max_gap)
        for key, val in (("n", m.sum()), ("l", np.sum(m & (side == "left"))),
                         ("r", np.sum(m & (side == "right"))), ("a", e.area), ("q", e.flow),
                         ("k", e.density), ("v", e.speed), ("d", e.total_distance)):
            rows[key].append(float(val))
    c = {k: np.asarray(v, float) for k, v in rows.items()}
    n = c["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        per_km = np.where(c["d"] > 0, n / c["d"] * 1000, math.nan)
    return LaneChangeRates(
        n.astype(np.int64), c["l"].astype(np.int64), c["r"].astype(np.int64), c["a"],
        n / c["a"], n / c["a"] * 3.6e6, per_km, c["q"], c["k"], c["v"], int((keep & ~hit).sum()),
        {"location": "crossing into the new lane (t_cross, s interpolated)",
         "traffic": "Edie over all lanes", "road": road is not None, "s_column": s_column,
         "n_regions": len(regions), "events": dict(events.settings)},
    )  # fmt: skip


# --------------------------------------------------------------------------- overtakings
@dataclass(frozen=True, eq=False)
class Overtakings:
    """Net overtakings on a section.

    Attributes:
        uid: Users that cross both stations, in order of entry.
        t_in: Crossing time of ``s0`` (s).
        t_out: Crossing time of ``s1`` (s).
        overtook: Users each one passed (entered before, left after it).
        overtaken: Users that passed it.
        n_overtakings: Total (``overtook.sum()``).
        settings: Section and rule.
    """

    uid: NDArray[np.int64]
    t_in: FloatArray
    t_out: FloatArray
    overtook: NDArray[np.int64]
    overtaken: NDArray[np.int64]
    n_overtakings: int
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Counts and rate per vehicle kilometre (no ids)."""
        n = int(self.uid.size)
        length = float(self.settings["s1"] - self.settings["s0"])
        return {"n_users": n, "n_overtakings": self.n_overtakings,
                "share_overtaking": float(np.mean(self.overtook > 0)) if n else math.nan,
                "per_vehicle_km": self.n_overtakings / (n * length) * 1000 if n else math.nan,
                "settings": self.settings}  # fmt: skip


def _first_up(sg: dict[str, NDArray[Any]], sj: float) -> dict[int, float]:
    m = (sg["sa"] < sj) & (sg["sb"] >= sj)
    t = sg["ta"][m] + (sj - sg["sa"][m]) / (sg["sb"][m] - sg["sa"][m]) * (
        sg["tb"][m] - sg["ta"][m])  # fmt: skip
    out: dict[int, float] = {}
    for u, tt in zip(sg["uid"][m], t, strict=True):
        if int(u) not in out or tt < out[int(u)]:
            out[int(u)] = float(tt)
    return out


def overtakings(traj: Any, s0: float, s1: float, *, road: Any = None, s_column: str = "s",
                lane_column: str | None = None, lanes: Sequence[int] | None = None,
                uids: ArrayLike | None = None, kinds: Sequence[str] | None = None,
                max_gap: float | None = None) -> Overtakings:  # fmt: skip
    """Net overtakings on ``[s0, s1]`` (module docstring); options as in :func:`.edie`."""
    from trajflow.flow.edie import _road_s, _segments

    if not s1 > s0:
        raise ValueError("need s1 > s0")
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    a, b = _first_up(sg, s0), _first_up(sg, s1)
    both = [u for u in a if u in b and b[u] > a[u]]
    uid = np.array(both, np.int64)
    t_in = np.array([a[u] for u in both], float)
    t_out = np.array([b[u] for u in both], float)
    o = np.argsort(t_in, kind="mergesort")
    uid, t_in, t_out = uid[o], t_in[o], t_out[o]
    n = uid.size
    # Fenwick tree over exit ranks: overtook[j] = #{i < j: out_i > out_j}
    rank = np.empty(n, np.int64)
    rank[np.argsort(t_out, kind="mergesort")] = np.arange(1, n + 1)
    tree = [0] * (n + 1)
    overtook = np.zeros(n, np.int64)
    for j in range(n):
        r, below = int(rank[j]), 0
        k = r
        while k > 0:
            below += tree[k]
            k -= k & -k
        overtook[j] = j - below
        k = r
        while k <= n:
            tree[k] += 1
            k += k & -k
    # overtaken[i] = #{j > i: out_j < out_i} = (rank_i - 1) - #{j < i: out_j < out_i}
    overtaken = (rank - 1) - (np.arange(n) - overtook)
    return Overtakings(uid, t_in, t_out, overtook, overtaken.astype(np.int64),
                       int(overtook.sum()),
                       {"s0": float(s0), "s1": float(s1), "rule": "order of first upward "
                        "crossings at s0 and s1; one per inverted pair",
                        "lane_column": lane_column, "lanes": list(lanes) if lanes else None,
                        "road": road is not None, "s_column": s_column})  # fmt: skip
