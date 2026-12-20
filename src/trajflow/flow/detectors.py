r"""Virtual detectors: single-vehicle data at a cross-section and their aggregation.

A :class:`VirtualDetector` is a line segment across the road. Every passage of a road user's
reference point (the body centre in :class:`.Trajectories`) through it, in the chosen direction,
gives one record of **single-vehicle data** (Treiber and Kesting 2025, ch. 5; Hoogendoorn,
ch. 2), interpolated linearly between the samples around the passage:

* passage time ``t`` (s), spot speed ``speed = |v|`` (m/s), lane (from a lane column, the
  sample before the passage), body length (m);
* time headway ``h_i = t_i - t_{i-1}`` to the previous passage in the same lane (gross,
  centre to centre; ``NaN`` for the first);
* time gap (net, rear of the leader to the front of the follower, from the centre passages
  and the lengths): ``g_i = h_i - L_{i-1} / (2 v_{i-1}) - L_i / (2 v_i)``;
* occupancy time ``o_i = L_i / v_i`` (time the body covers the line);
* spacing estimate ``v_i h_i`` (the follower's speed times its headway, the usual estimate of
  the distance headway from detector data).

:meth:`SingleVehicleData.aggregate` gives, per lane (or all lanes) and time interval ``T``:
count ``n``, flow ``q = n / T``, time-mean speed ``v_t`` (arithmetic mean of spot speeds),
harmonic mean speed ``v_h`` (the space-mean speed estimate under stationarity), the spot-speed
variance, occupancy ``O = sum(o_i) / T``, densities ``k_h = q / v_h`` and
``k_O = O / mean(L)`` (point detector), the space-mean speed variance implied by the stationary
relation between time and space speed distributions, ``v_t v_h - v_h^2`` (Leutzbach's relation
``v_t = v_s + var_s / v_s`` then holds with ``v_s = v_h``), and a confidence interval for the
flow assuming Poisson counts (score interval ``n + z^2/2 +- z sqrt(n + z^2/4)``; Daganzo 1997,
ch. 6). The dispersion index of the counts (variance over mean across intervals) is in
:meth:`DetectorAggregates.describe`: values far from 1 mean the Poisson interval is not
appropriate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.gap_acceptance.gaps import segment_crossings
from trajflow.summary import Describable

__all__ = ["DetectorAggregates", "SingleVehicleData", "VirtualDetector", "passages"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class VirtualDetector(Describable):
    """A cross-section line from ``a`` to ``b``.

    Attributes:
        a: First end ``(x, y)``.
        b: Second end.
        name: Label.
        direction: Passages counted, as in :func:`.crossing_times`: ``+1`` those for which
            ``b - a`` points to the right of the motion (right-handed drawing; the travel
            direction when made with :meth:`across`), ``-1`` the reverse, ``0`` both.
    """

    a: tuple[float, float]
    b: tuple[float, float]
    name: str = ""
    direction: int = 1

    @classmethod
    def across(cls, road: Any, s: float, half_width: float = 10.0,
               name: str = "") -> VirtualDetector:  # fmt: skip
        """Detector across a :class:`.RoadCoordinates` line at arc length ``s`` (the segment
        reaches ``half_width`` m to each side); travel along increasing ``s`` is counted.
        """  # noqa: D205
        foot = road.to_xy([s])[0]
        tx, ty = road.tangent([s])[0]
        nx, ny = -ty, tx  # counter-clockwise normal (frame geometry)
        a = (float(foot[0] + half_width * nx), float(foot[1] + half_width * ny))
        b = (float(foot[0] - half_width * nx), float(foot[1] - half_width * ny))
        return cls(a, b, name or f"s={s:g}", 1)


@dataclass(frozen=True, eq=False)
class SingleVehicleData:
    """One record per passage, sorted by lane and time (see the module docstring).

    Attributes:
        uid: Road-user id.
        t: Passage time (s).
        speed: Spot speed (m/s).
        lane: Lane id (``-1`` without a lane column).
        length: Body length (m; 0 where unknown).
        headway: Time headway to the previous passage in the lane (s).
        time_gap: Net time gap (s).
        occupancy_time: ``length / speed`` (s).
        spacing_estimate: ``speed * headway`` (m).
        settings: Detector and options.
    """

    uid: NDArray[np.int64]
    t: FloatArray
    speed: FloatArray
    lane: NDArray[np.int64]
    length: FloatArray
    headway: FloatArray
    time_gap: FloatArray
    occupancy_time: FloatArray
    spacing_estimate: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of passages."""
        return int(self.t.size)

    def describe(self) -> dict[str, Any]:
        """Counts and settings."""
        lanes, counts = np.unique(self.lane, return_counts=True)
        return {"n": len(self), "per_lane": {str(int(k)): int(c) for k, c in zip(lanes, counts,
                                                                              strict=True)},
                "t_range": [float(self.t.min()), float(self.t.max())] if len(self) else [],
                "settings": self.settings}  # fmt: skip

    def aggregate(self, interval: float, start: float | None = None, end: float | None = None,
                  by_lane: bool = True, z: float = 1.96) -> DetectorAggregates:  # fmt: skip
        """Aggregates per lane (or over all lanes) and interval ``[start + k T, start + (k+1) T)``.

        Args:
            interval: ``T`` (s).
            start: First interval start (default: the first passage, floored to ``T``).
            end: End of the last interval (default: the last passage); a last partial interval
                is dropped.
            by_lane: Per lane; else all lanes together (headway-free quantities only).
            z: Normal quantile of the flow interval (1.96: 95 %).
        """
        if not interval > 0:
            raise ValueError("interval must be positive")
        if len(self) == 0:
            raise ValueError("no passages")
        t0 = math.floor(self.t.min() / interval) * interval if start is None else float(start)
        t1 = float(self.t.max()) if end is None else float(end)
        nb = int(math.floor((t1 - t0) / interval + 1e-9))
        if nb < 1:
            raise ValueError("no complete interval between start and end")
        groups = [int(k) for k in np.unique(self.lane)] if by_lane else [-1]
        rows: dict[str, list[float]] = {k: [] for k in _AGG_FIELDS}
        for g in groups:
            m = (self.lane == g) if by_lane else np.ones(len(self), bool)
            k = np.floor((self.t[m] - t0) / interval).astype(np.int64)
            ok = (k >= 0) & (k < nb)
            k = k[ok]
            v = self.speed[m][ok]
            occ = self.occupancy_time[m][ok]
            ln = self.length[m][ok]
            for b in range(nb):
                sel = k == b
                n = int(sel.sum())
                vb = v[sel]
                q = n / interval
                vt = float(vb.mean()) if n else math.nan
                vh = float(n / np.sum(1.0 / vb)) if n and np.all(vb > 0) else math.nan
                var = float(vb.var(ddof=1)) if n > 1 else math.nan
                o = float(occ[sel].sum() / interval)
                lm = float(ln[sel].mean()) if n else math.nan
                half = z * math.sqrt(n + z * z / 4)
                vals = [t0 + b * interval, float(g), float(n), q, vt, vh, var, o,
                        q / vh if vh > 0 else math.nan, o / lm if lm > 0 else math.nan,
                        vt * vh - vh * vh if n else math.nan,
                        (n + z * z / 2 - half) / interval, (n + z * z / 2 + half) / interval]
                for name, val in zip(_AGG_FIELDS, vals, strict=True):
                    rows[name].append(val)
        arr = {k: np.asarray(v, float) for k, v in rows.items()}
        return DetectorAggregates(
            start=arr["start"], lane=arr["lane"].astype(np.int64), count=arr["count"].astype(
                np.int64), flow=arr["flow"], time_mean_speed=arr["time_mean_speed"],
            harmonic_mean_speed=arr["harmonic_mean_speed"], speed_variance=arr["speed_variance"],
            occupancy=arr["occupancy"], density_harmonic=arr["density_harmonic"],
            density_occupancy=arr["density_occupancy"],
            space_speed_variance=arr["space_speed_variance"], flow_lo=arr["flow_lo"],
            flow_hi=arr["flow_hi"],
            settings={"interval": interval, "start": t0, "n_intervals": nb, "by_lane": by_lane,
                      "z": z, "flow_interval": "Poisson score interval",
                      "detector": self.settings},
        )  # fmt: skip


_AGG_FIELDS = ("start", "lane", "count", "flow", "time_mean_speed", "harmonic_mean_speed",
               "speed_variance", "occupancy", "density_harmonic", "density_occupancy",
               "space_speed_variance", "flow_lo", "flow_hi")  # fmt: skip


@dataclass(frozen=True, eq=False)
class DetectorAggregates:
    """Aggregated detector data, one row per (lane, interval) (see the module docstring).

    Units: s, veh, veh/s, m/s, (m/s)^2, fraction, veh/m.
    """

    start: FloatArray
    lane: NDArray[np.int64]
    count: NDArray[np.int64]
    flow: FloatArray
    time_mean_speed: FloatArray
    harmonic_mean_speed: FloatArray
    speed_variance: FloatArray
    occupancy: FloatArray
    density_harmonic: FloatArray
    density_occupancy: FloatArray
    space_speed_variance: FloatArray
    flow_lo: FloatArray
    flow_hi: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of rows."""
        return int(self.start.size)

    def to_dict(self) -> dict[str, list[Any]]:
        """Columns as lists."""
        return {k: getattr(self, k).tolist() for k in _AGG_FIELDS}

    def describe(self) -> dict[str, Any]:
        """Totals, the dispersion index of the counts per lane and the settings."""
        disp: dict[str, float] = {}
        for g in np.unique(self.lane):
            c = self.count[self.lane == g].astype(float)
            disp[str(int(g))] = float(c.var(ddof=1) / c.mean()) if c.size > 1 and c.mean() > 0 \
                else math.nan
        return {"rows": len(self), "total_count": int(self.count.sum()),
                "dispersion_index": disp, "settings": self.settings}  # fmt: skip


def passages(traj: Any, detector: VirtualDetector, lane_column: str | None = None,
             uids: ArrayLike | None = None,
             kinds: Sequence[str] | None = None) -> SingleVehicleData:  # fmt: skip
    """Single-vehicle data of ``traj`` at ``detector`` (see the module docstring).

    Args:
        traj: :class:`.Trajectories`.
        detector: The cross-section.
        lane_column: Extra column with the lane per row; ``None``: one lane (``-1``).
        uids: Only these road users.
        kinds: Only these road-user classes (``traj.kind``), e.g. ``("car", "truck")``.
    """
    if kinds is not None:
        keep = np.isin(np.asarray(traj.uid), np.unique(traj.uid[np.isin(traj.kind, kinds)]))
        sel = np.asarray(traj.uid)[keep]
        uids = sel if uids is None else np.intersect1d(np.asarray(uids), sel)
    c = segment_crossings(traj, detector.a, detector.b, detector.direction, uids)
    r0, r1, f = c["row0"], c["row1"], c["frac"]
    vx = traj.vx[r0] + f * (traj.vx[r1] - traj.vx[r0])
    vy = traj.vy[r0] + f * (traj.vy[r1] - traj.vy[r0])
    speed = np.hypot(vx, vy)
    length = np.asarray(traj.length, float)[r0]
    lane = (np.asarray(traj.column(lane_column)).astype(np.int64)[r0] if lane_column
            else np.full(r0.size, -1, np.int64))  # fmt: skip
    o = np.lexsort((c["t"], lane))
    uid, t, speed, lane, length = c["uid"][o], c["t"][o], speed[o], lane[o], length[o]
    with np.errstate(divide="ignore", invalid="ignore"):
        occ = np.where(speed > 0, length / speed, np.nan)
    first = np.ones(t.size, bool)
    first[1:] = lane[1:] != lane[:-1]
    h = np.full(t.size, np.nan)
    h[1:] = np.diff(t)
    h[first] = np.nan
    half = 0.5 * occ
    g = np.full(t.size, np.nan)
    g[1:] = h[1:] - half[:-1] - half[1:]
    g[first] = np.nan
    return SingleVehicleData(
        uid=np.asarray(uid, np.int64), t=t, speed=speed, lane=lane, length=length, headway=h,
        time_gap=g, occupancy_time=occ, spacing_estimate=speed * h,
        settings={"name": detector.name, "a": list(detector.a), "b": list(detector.b),
                  "direction": detector.direction, "lane_column": lane_column,
                  "kinds": list(kinds) if kinds is not None else None,
                  "reference_point": "body centre", "interpolation": "linear"},
    )  # fmt: skip
