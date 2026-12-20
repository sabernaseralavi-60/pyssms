r"""Cumulative vehicle counts ``N(t, s)`` from trajectories, trip times and conservation.

Stations are road coordinates ``s_0 < s_1 < ...`` (m) along one direction of travel. A road
user has *passed* station ``j`` at time ``t`` when ``s(t) >= s_j`` (trajectories are linear
between samples, as in :mod:`trajflow.flow.edie`). Every passage in the direction of ``s`` adds
one to the count of the station and every passage back (noise near standstill) subtracts one,
so that the count is the net number of passages. Counts start at a reference time ``t_0``
(default the first sample) and are labelled consistently (Daganzo 1997, ch. 2; Hoogendoorn,
ch. 2): with :math:`m_j` the road users between ``s_0`` (passed) and ``s_j`` (not passed) at
``t_0``,

.. math::  N_j(t) = \#\{\text{net passages of } s_j \text{ in } (t_0, t]\} - m_j ,

so that ``N_0(t) - N_j(t)`` is the number of road users between the two stations (the
accumulation) as long as nobody enters or leaves in between (ramps, a lane filter, the edge of
the observed area): :func:`conservation` compares it with the trajectories.

* :meth:`CumulativeCounts.oblique`: ``N(t) - q_0 (t - t_ref)`` with a chosen background rate
  ``q_0`` (veh/s), the reduced curve in which changes of flow become visible.
* :meth:`CumulativeCounts.total_time`: :math:`\int (N_u - N_d)\,dt`, the total time spent
  between two stations (veh s).
* :meth:`CumulativeCounts.trip_times`: from the curves, the horizontal distance between
  ``N_u`` and ``N_d`` at the same vehicle number (first-in-first-out labelling); with
  ``by_user=True`` from the trajectories instead (the method of trajectories: each user's own
  passage times). Individual values differ when users overtake; totals over all users that
  pass both stations agree. The curves' labels hold only while conservation holds: each user
  entering between the stations after ``t0`` shifts the downstream labels by one, and the
  curve-based trip times by about one headway; check :func:`conservation` first.
* :meth:`CumulativeCounts.count_trajectories`: the level curves ``N(t, s) = n``, i.e. the
  times at which vehicle number ``n`` passes each station: the trajectories implied by the
  counts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.flow.edie import _road_s, _segments

__all__ = ["CumulativeCounts", "conservation", "cumulative_counts"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class CumulativeCounts:
    """Net passages at stations, labelled from ``t0`` (see the module docstring).

    Attributes:
        stations: Station positions ``s_j`` (m), increasing.
        t0: Reference time (s).
        t_end: Last sample time used (s).
        offset: ``m_j``: users between ``s_0`` and ``s_j`` at ``t0``.
        times: Passage times per station, sorted (s).
        signs: ``+1`` (in the direction of ``s``) or ``-1`` per passage.
        uids: Road user per passage.
        settings: Options.
    """

    stations: FloatArray
    t0: float
    t_end: float
    offset: NDArray[np.int64]
    times: tuple[FloatArray, ...]
    signs: tuple[NDArray[np.int64], ...]
    uids: tuple[NDArray[np.int64], ...]
    settings: dict[str, Any] = field(default_factory=dict)

    def _j(self, station: int) -> int:
        n = self.stations.size
        if not -n <= station < n:
            raise IndexError(f"station {station} out of range for {n} stations")
        return station % n

    def count(self, t: ArrayLike, station: int = 0) -> FloatArray:
        """``N_j(t)`` (right-continuous step function)."""
        j = self._j(station)
        c = np.concatenate([[0], np.cumsum(self.signs[j])])
        i = np.searchsorted(self.times[j], np.asarray(t, float), side="right")
        out: FloatArray = (c[i] - self.offset[j]).astype(float)
        return out

    def rate(self, station: int = 0) -> float:
        """Mean net rate ``N_j(t_end) / (t_end - t0)`` (veh/s)."""
        span = self.t_end - self.t0
        return float(self.count(self.t_end, station) + self.offset[self._j(station)]) / span

    def oblique(self, t: ArrayLike, station: int = 0, rate: float | None = None,
                t_ref: float | None = None) -> FloatArray:  # fmt: skip
        """Reduced curve ``N_j(t) - rate (t - t_ref)``; defaults: station 0's mean rate, ``t0``."""
        q0 = self.rate(0) if rate is None else float(rate)
        tr = self.t0 if t_ref is None else float(t_ref)
        out: FloatArray = self.count(t, station) - q0 * (np.asarray(t, float) - tr)
        return out

    def accumulation(self, t: ArrayLike, upstream: int = 0, downstream: int = -1) -> FloatArray:
        """``N_u(t) - N_d(t)``: road users between the two stations."""
        out: FloatArray = self.count(t, upstream) - self.count(t, downstream)
        return out

    def _integral(self, j: int, ta: float, tb: float) -> float:
        tt = self.times[j]
        pts = np.concatenate([[ta], tt[(tt > ta) & (tt < tb)], [tb]])
        return float(np.sum(self.count(pts[:-1], j) * np.diff(pts)))

    def total_time(self, t_a: float | None = None, t_b: float | None = None,
                   upstream: int = 0, downstream: int = -1) -> float:  # fmt: skip
        """Total time spent between the stations in ``[t_a, t_b]`` (veh s): the exact integral
        of the accumulation (defaults ``t0`` and ``t_end``).
        """  # noqa: D205
        ta = self.t0 if t_a is None else float(t_a)
        tb = self.t_end if t_b is None else float(t_b)
        if not tb > ta:
            raise ValueError("t_b must be after t_a")
        return (self._integral(self._j(upstream), ta, tb)
                - self._integral(self._j(downstream), ta, tb))  # fmt: skip

    def level_times(self, levels: ArrayLike, station: int = 0) -> FloatArray:
        """First time at which ``N_j`` reaches each level (``NaN`` if never)."""
        j = self._j(station)
        lv = np.asarray(levels, float)
        c = np.maximum.accumulate(np.cumsum(self.signs[j])) - self.offset[j]
        i = np.searchsorted(c, lv, side="left")
        tt = self.times[j]
        out = np.full(lv.shape, np.nan)
        ok = (i < tt.size) & (lv > -self.offset[j])
        out[ok] = tt[i[ok]]
        return out

    def count_trajectories(self, levels: ArrayLike) -> FloatArray:
        """Times at which vehicle number ``n`` passes each station: shape ``(n_levels, n_st)``."""
        lv = np.atleast_1d(np.asarray(levels, float))
        return np.column_stack([self.level_times(lv, j) for j in range(self.stations.size)])

    def trip_times(self, upstream: int = 0, downstream: int = -1, *, by_user: bool = False,
                   free_speed: float | None = None) -> dict[str, NDArray[Any]]:  # fmt: skip
        """Trip times between two stations.

        Args:
            upstream: Station index.
            downstream: Station index (after ``upstream``).
            by_user: From each user's own first passages (method of trajectories); else from
                the curves at equal vehicle numbers ``1, 2, ...`` (first-in-first-out).
            free_speed: If given, ``delay = trip - distance / free_speed`` is added.

        Returns:
            ``{"t_in", "t_out", "trip"}`` (s), ``"uid"`` (by user) or ``"level"`` (curves),
            and ``"delay"`` with ``free_speed``.
        """
        u, d = self._j(upstream), self._j(downstream)
        if not self.stations[d] > self.stations[u]:
            raise ValueError("downstream must lie after upstream")
        out: dict[str, NDArray[Any]] = {}
        if by_user:
            fu = self._first(u)
            fd = self._first(d)
            common = np.intersect1d(np.fromiter(fu, np.int64), np.fromiter(fd, np.int64))
            t_in = np.array([fu[int(k)] for k in common])
            t_out = np.array([fd[int(k)] for k in common])
            ok = t_out > t_in
            out = {"uid": common[ok], "t_in": t_in[ok], "t_out": t_out[ok]}
        else:
            n_max = max(int(self.count(self.t_end, u)), 0)
            lv = np.arange(1, n_max + 1, dtype=float)
            t_in, t_out = self.level_times(lv, u), self.level_times(lv, d)
            ok = np.isfinite(t_in) & np.isfinite(t_out)
            out = {"level": lv[ok].astype(np.int64), "t_in": t_in[ok], "t_out": t_out[ok]}
        out["trip"] = out["t_out"] - out["t_in"]
        if free_speed is not None:
            if not free_speed > 0:
                raise ValueError("free_speed must be positive")
            out["delay"] = out["trip"] - float(self.stations[d] - self.stations[u]) / free_speed
        return out

    def _first(self, j: int) -> dict[int, float]:
        m = self.signs[j] > 0
        first: dict[int, float] = {}
        for k, t in zip(self.uids[j][m].tolist(), self.times[j][m].tolist(), strict=True):
            first.setdefault(int(k), float(t))
        return first

    def describe(self) -> dict[str, Any]:
        """Stations, offsets, passages and mean rates per station."""
        return {"stations": self.stations.tolist(), "t0": self.t0, "t_end": self.t_end,
                "offset": self.offset.tolist(),
                "passages": [int(s.size) for s in self.signs],
                "backward_passages": [int(np.sum(s < 0)) for s in self.signs],
                "rate": [self.rate(j) for j in range(self.stations.size)],
                "settings": self.settings}  # fmt: skip


def _state_at(sg: dict[str, NDArray[Any]], t: float) -> tuple[NDArray[Any], FloatArray]:
    """Users present at ``t`` (a sample pair with ``ta <= t < tb``) and their ``s``."""
    m = (sg["ta"] <= t) & (t < sg["tb"])
    lam = (t - sg["ta"][m]) / (sg["tb"][m] - sg["ta"][m])
    s = sg["sa"][m] + lam * (sg["sb"][m] - sg["sa"][m])
    return sg["uid"][m], s


def cumulative_counts(traj: Any, stations: ArrayLike, *, road: Any = None,
                      s_column: str = "s", t0: float | None = None,
                      lane_column: str | None = None, lanes: Sequence[int] | None = None,
                      uids: ArrayLike | None = None, kinds: Sequence[str] | None = None,
                      max_gap: float | None = None) -> CumulativeCounts:  # fmt: skip
    """Cumulative counts of ``traj`` at ``stations`` (see the module docstring).

    Args:
        traj: :class:`.Trajectories`.
        stations: Increasing road coordinates (m).
        road: Reference line giving ``s`` (:class:`.RoadCoordinates`); else ``s_column``.
        s_column: Column with ``s`` when ``road`` is not given.
        t0: Reference time (default the first sample time).
        lane_column: Lane column (needed for ``lanes``).
        lanes: Only sample pairs that start in these lanes (users changing lane in or out
            between the stations then break conservation).
        uids: Only these road users.
        kinds: Only these road-user classes.
        max_gap: Sample gaps longer than this (s) are not bridged.
    """
    st = np.asarray(stations, float).ravel()
    if st.size < 1 or np.any(np.diff(st) <= 0) or not np.all(np.isfinite(st)):
        raise ValueError("stations must be finite and increasing")
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    if sg["ta"].size == 0:
        raise ValueError("no sample pairs to count")
    ref = float(sg["ta"].min()) if t0 is None else float(t0)
    t_end = float(sg["tb"].max())
    if not t_end > ref:
        raise ValueError("t0 must be before the last sample")
    pu, ps = _state_at(sg, ref)
    offset = np.array([int(np.unique(pu[(ps >= st[0]) & (ps < sj)]).size) for sj in st],
                      np.int64)  # fmt: skip
    ta, tb, sa, sb = sg["ta"], sg["tb"], sg["sa"], sg["sb"]
    times, signs, who = [], [], []
    for sj in st:
        fwd = (sa < sj) & (sj <= sb)
        bwd = (sb < sj) & (sj <= sa)
        m = fwd | bwd
        with np.errstate(divide="ignore", invalid="ignore"):
            tc = ta[m] + (sj - sa[m]) / (sb[m] - sa[m]) * (tb[m] - ta[m])
        sg_ = np.where(fwd[m], 1, -1).astype(np.int64)
        keep = tc > ref
        o = np.argsort(tc[keep], kind="stable")
        times.append(tc[keep][o])
        signs.append(sg_[keep][o])
        who.append(np.asarray(sg["uid"][m][keep][o], np.int64))
    return CumulativeCounts(
        st, ref, t_end, offset, tuple(times), tuple(signs), tuple(who),
        {"road": road.describe() if road is not None else None,
         "s_column": None if road is not None else s_column, "lane_column": lane_column,
         "lanes": list(lanes) if lanes is not None else None, "max_gap": max_gap,
         "kinds": list(kinds) if kinds is not None else None,
         "passed": "s(t) >= s_j", "interpolation": "linear"},
    )  # fmt: skip


def conservation(traj: Any, counts: CumulativeCounts, times: ArrayLike, *, road: Any = None,
                 s_column: str = "s", upstream: int = 0, downstream: int = -1,
                 lane_column: str | None = None, lanes: Sequence[int] | None = None,
                 uids: ArrayLike | None = None, kinds: Sequence[str] | None = None,
                 max_gap: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Accumulation from the counts against the users observed between the stations.

    Use the same selection options as for :func:`cumulative_counts`. A user is observed between
    ``s_u`` and ``s_d`` at ``t`` when it has a sample pair with ``ta <= t < tb`` and
    ``s_u <= s(t) < s_d``. Differences come from users entering or leaving between the stations
    or tracks that start or end inside the section after ``t0``.

    Returns:
        ``{"times", "from_counts", "observed", "difference", "max_abs_difference"}``.
    """
    tt = np.atleast_1d(np.asarray(times, float))
    u, d = counts.stations[counts._j(upstream)], counts.stations[counts._j(downstream)]
    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    obs = []
    for t in tt.tolist():
        pu, ps = _state_at(sg, t)
        obs.append(int(np.unique(pu[(ps >= u) & (ps < d)]).size))
    acc = counts.accumulation(tt, upstream, downstream)
    diff = acc - np.asarray(obs, float)
    return {"times": tt.tolist(), "from_counts": acc.tolist(), "observed": obs,
            "difference": diff.tolist(),
            "max_abs_difference": (float(np.max(np.abs(diff))) if diff.size
                                   else math.nan)}  # fmt: skip
