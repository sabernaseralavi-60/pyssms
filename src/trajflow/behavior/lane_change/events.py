r"""Lane-change events from trajectories, with explicit noise handling and definitions.

A lane-ID change is not taken as a lane change by itself (lane coding, lanelet borders and
classification noise also change ids). A detector proposes candidates; every candidate must then
pass the same checks, each counted when it fails:

* ``gap``: the track is interrupted (a step longer than ``max_step``) between the two lanes;
* ``flicker``: a lane run shorter than ``min_dwell`` (s) is classification noise; it is removed
  and its neighbours are merged (``A B A`` with a short ``B`` is no change; ``A B C`` with a
  short ``B`` becomes one change ``A -> C`` with ``n_merged = 1``);
* ``boundary``: the run before or after is shorter than ``min_dwell`` because the track begins
  or ends (the change cannot be confirmed);
* ``no_shift``: the lateral displacement over ``t_cross +- window`` is below ``min_shift`` (m):
  an id change without a lateral movement (lane begins, ends or is renumbered).

Definitions (one accepted event):

* ``t_cross``: midpoint between the last sample in the old lane and the first in the new lane;
* lateral coordinate ``e``: by default perpendicular to the travel direction before the
  maneuver (the displacement from ``t_cross - span`` to ``t_cross - span / 2``; neither the
  heading, which turns during the maneuver, nor a road model is used), positive to the driver's
  left in the frame's handedness (highD's image frame is left-handed; see
  :attr:`trajflow.catalog.DatasetInfo.handedness`); or a road- or lane-relative column
  (``lateral_column``), with the jump of a lane-relative value at the crossing removed. The
  default assumes a road that is straight over ``span``; on curved roads give a lane-relative
  column;
* ``shift``: ``e(t_cross + window) - e(t_cross - window)`` (m); ``side`` is ``"left"`` or
  ``"right"`` from its sign;
* ``t_start`` / ``t_end``: maneuver start and end, the last time before and the first time after
  ``t_cross`` (within ``span`` s) at which ``|de/dt|`` is below ``v_lat_max`` (m/s); NaN when not
  reached.

Detectors are extensible (:data:`DETECTORS`, entry-point group ``trajflow.lane_change_detectors``):
a detector has ``name``, ``settings`` and ``candidates(traj) -> (row_before, row_after, from,
to)`` arrays; the checks above are applied by :func:`detect_lane_changes`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.registry import Registry
from trajflow.trajectories import Trajectories

__all__ = [
    "DETECTORS",
    "PRESETS",
    "REJECTIONS",
    "FlagDetector",
    "LaneChangeEvents",
    "LaneIdDetector",
    "detect_lane_changes",
    "frame_handedness",
]

#: Reasons a candidate is rejected (see the module docstring).
REJECTIONS = ("gap", "flicker", "boundary", "no_shift")

IntArray = NDArray[np.intp]

#: Recommended columns to read and detector settings per data set. exiD: the provider's
#: ``laneChange`` flag (lanelet ids also change along the road: in recording 00, 13 931 lanelet
#: changes against 543 flags) and the lane-relative ``latLaneCenterOffset``, whose positive
#: direction is left (checked against the geometry on straight sections: 95 of 95 events agree).
#: highD and NGSIM: the lane id and the geometry (straight motorway sections).
PRESETS: dict[str, dict[str, Any]] = {
    "highD": {"extra_columns": ("laneId",), "detect": {"method": "lane_id"}},
    "exiD": {
        "extra_columns": ("laneChange", "laneletId", "latLaneCenterOffset"),
        "detect": {
            "method": "flag",
            "lane_column": "lanelet_id",
            "lateral_column": "latLaneCenterOffset",
            "lateral_left_positive": True,
        },
    },
    "NGSIM": {"extra_columns": (), "detect": {"method": "lane_id"}},
}


def frame_handedness(traj: Trajectories) -> str:
    """``"right"`` or ``"left"`` for the coordinate frame of ``traj`` (from the catalogue)."""
    from trajflow.catalog import DATASETS

    cat = traj.meta.get("catalog")
    if isinstance(cat, Mapping) and cat.get("dataset") in DATASETS:
        return DATASETS[str(cat["dataset"])].handedness
    return "left" if traj.meta.get("layout") == "highD" else "right"


@dataclass(frozen=True)
class LaneChangeEvents:
    """Accepted lane changes (one entry per event) and the counts of rejected candidates.

    Attributes:
        uid: Road user.
        t_cross: Crossing time (s).
        t_start: Maneuver start (s; NaN if not found).
        t_end: Maneuver end (s; NaN if not found).
        from_lane: Lane id before.
        to_lane: Lane id after.
        side: ``"left"`` or ``"right"`` (driver's view).
        shift: Signed lateral displacement (m, positive to the left).
        n_merged: Short noise runs merged into the event.
        row_before: Row of the last sample in the old lane.
        row_after: Row of the first sample in the new lane.
        rejected: Count of rejected candidates per reason of :data:`REJECTIONS`.
        settings: Detector name and settings, and the frame's handedness.
    """

    uid: NDArray[np.int64]
    t_cross: NDArray[np.float64]
    t_start: NDArray[np.float64]
    t_end: NDArray[np.float64]
    from_lane: NDArray[np.int64]
    to_lane: NDArray[np.int64]
    side: NDArray[np.str_]
    shift: NDArray[np.float64]
    n_merged: NDArray[np.int64]
    row_before: IntArray
    row_after: IntArray
    rejected: dict[str, int] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of events."""
        return int(self.uid.size)

    def describe(self) -> dict[str, Any]:
        """Aggregate counts only (no ids or coordinates): events by side, rejections, settings."""
        sides, counts = np.unique(self.side, return_counts=True)
        dur = self.t_end - self.t_start
        fin = dur[np.isfinite(dur)]
        return {
            "n_events": len(self), "n_road_users": int(np.unique(self.uid).size),
            "by_side": {str(a): int(b) for a, b in zip(sides, counts, strict=True)},
            "n_merged_noise": int(self.n_merged.sum()), "rejected": dict(self.rejected),
            "duration_s": {"n": int(fin.size),
                           "median": float(np.median(fin)) if fin.size else float("nan")},
            "settings": dict(self.settings),
        }  # fmt: skip


class LaneIdDetector:
    """Candidates from changes of a lane-id column (highD ``laneId``, NGSIM ``Lane_ID``).

    Args:
        column: Extra column with the lane id (``"lane_id"`` after reading).
    """

    name = "lane_id"

    def __init__(self, column: str = "lane_id") -> None:
        """Store settings."""
        self.column = column
        self.settings = {"column": column}

    def runs(self, traj: Trajectories) -> Any:
        """Lane column of ``traj`` as integers."""
        return np.asarray(traj.column(self.column)).astype(np.int64)


class FlagDetector:
    """Candidates from a provider's lane-change flag (exiD ``laneChange`` = 1).

    The flag marks the first sample in the new lane; lanes are read from ``lane_column`` when
    given (exiD ``lanelet_id``; lanelets also change along the road, which is why the flag and
    not the lanelet id proposes the candidate), otherwise ``-1``.

    Args:
        column: Flag column.
        lane_column: Lane or lanelet id column, or ``None``.
    """

    name = "flag"

    def __init__(self, column: str = "laneChange", lane_column: str | None = None) -> None:
        """Store settings."""
        self.column, self.lane_column = column, lane_column
        self.settings = {"column": column, "lane_column": lane_column}

    def runs(self, traj: Trajectories) -> Any:
        """A lane label that increases at every flagged row (one run per flagged segment)."""
        flag = np.asarray(traj.column(self.column)).astype(np.int64) == 1
        new_track = np.r_[True, traj.uid[1:] != traj.uid[:-1]]
        return np.cumsum(flag & ~new_track).astype(np.int64)

    def lanes(self, traj: Trajectories) -> Any:
        """Lane ids reported for the events (``-1`` without ``lane_column``)."""
        if self.lane_column is None:
            return np.full(len(traj), -1, dtype=np.int64)
        return np.asarray(traj.column(self.lane_column)).astype(np.int64)


def _validate_detector(cls: Any) -> None:
    if not (callable(cls) and hasattr(cls, "name") and hasattr(cls, "runs")):
        raise TypeError("a detector needs 'name' and runs(traj) -> per-row lane labels")


#: Detectors by name; extend with ``DETECTORS.register`` or the entry-point group
#: ``trajflow.lane_change_detectors``.
DETECTORS: Registry[Any] = Registry("lane-change detector", "trajflow.lane_change_detectors",
                                    _validate_detector)  # fmt: skip
DETECTORS._builtin("lane_id", LaneIdDetector)
DETECTORS._builtin("flag", FlagDetector)


def _sorted(traj: Trajectories) -> IntArray:
    out: IntArray = np.lexsort((traj.t, traj.uid)).astype(np.intp)
    return out


def _lateral(traj: Trajectories, r: IntArray, k: int, hand: float, span: float, lat: Any
             ) -> tuple[float, Any, Any]:  # fmt: skip
    """Crossing time, times and lateral coordinate within ``span`` of the change between
    positions ``k`` and ``k + 1`` of rows ``r`` (``None`` arrays when undefined).
    """  # noqa: D205
    t = traj.t[r]
    tc = 0.5 * (t[k] + t[k + 1])
    w = np.flatnonzero((t >= tc - span) & (t <= tc + span))
    if lat is None:
        # lateral coordinate perpendicular to the travel direction before the maneuver
        i_a = w[0]
        i_b = max(int(np.searchsorted(t, tc - span / 2)), i_a + 1)
        i_b = min(i_b, k)
        ux, uy = traj.x[r[i_b]] - traj.x[r[i_a]], traj.y[r[i_b]] - traj.y[r[i_a]]
        norm = float(np.hypot(ux, uy))
        if i_b <= i_a or norm == 0:
            return tc, None, None
        e = hand * (ux * (traj.y[r[w]] - traj.y[r[i_a]]) - uy * (traj.x[r[w]] - traj.x[r[i_a]])
                    ) / norm  # fmt: skip
    else:
        e = np.asarray(lat, float)[r[w]].copy()
        e[t[w] > tc] -= float(lat[r[k + 1]] - lat[r[k]])  # remove the jump of a lane-relative value
    return tc, t[w], e


def _profile(traj: Trajectories, r: IntArray, k: int, hand: float, window: float, span: float,
             vmax: float, lat: Any) -> tuple[float, float, float]:  # fmt: skip
    """Shift, start and end of the change between positions ``k`` and ``k + 1`` of rows ``r``."""
    tc, tw, e = _lateral(traj, r, k, hand, span, lat)
    if tw is None:
        return float("nan"), float("nan"), float("nan")
    j0 = min(int(np.searchsorted(tw, tc - window)), tw.size - 1)
    j1 = max(int(np.searchsorted(tw, tc + window, side="right")) - 1, 0)
    shift = float(e[j1] - e[j0])
    if tw.size < 3:
        return shift, float("nan"), float("nan")
    vlat = np.abs(np.gradient(e, tw))
    before = np.flatnonzero((tw < tc) & (vlat < vmax))
    after = np.flatnonzero((tw > tc) & (vlat < vmax))
    ts = float(tw[before[-1]]) if before.size else float("nan")
    te = float(tw[after[0]]) if after.size else float("nan")
    return shift, ts, te


def detect_lane_changes(
    traj: Trajectories,
    method: str | Any = "lane_id",
    min_dwell: float = 1.0,
    window: float = 2.0,
    min_shift: float = 1.0,
    span: float = 6.0,
    v_lat_max: float = 0.2,
    max_step: float | None = None,
    handedness: str | None = None,
    lateral_column: str | None = None,
    lateral_left_positive: bool = True,
    **settings: Any,
) -> LaneChangeEvents:
    """Accepted lane changes of every road user in ``traj`` (see the module docstring).

    Args:
        traj: Trajectories with the detector's columns.
        method: Name in :data:`DETECTORS` or a detector object.
        min_dwell: Shortest lane run that is not noise (s).
        window: Half-window for the lateral shift (s).
        min_shift: Smallest lateral shift of a lane change (m).
        span: Half-window for maneuver start and end (s).
        v_lat_max: Lateral speed below which the maneuver has not started or has ended (m/s).
        max_step: Largest step inside a track segment (default 1.5 times ``traj.dt``).
        handedness: ``"right"`` or ``"left"`` (default :func:`frame_handedness`).
        lateral_column: Road- or lane-relative lateral position to use instead of the geometry
            (for instance highD ``y`` is not a column, but exiD ``latLaneCenterOffset`` is); a
            jump at the crossing (lane-relative values) is removed.
        lateral_left_positive: Whether positive values of ``lateral_column`` point left.
        **settings: Passed to the detector when ``method`` is a name.
    """
    det = DETECTORS[method](**settings) if isinstance(method, str) else method
    hand_s = handedness or frame_handedness(traj)
    if hand_s not in ("right", "left"):
        raise ValueError("handedness must be 'right' or 'left'")
    hand = 1.0 if hand_s == "right" else -1.0
    step = 1.5 * traj.dt if max_step is None else float(max_step)
    order = _sorted(traj)
    lab = np.asarray(det.runs(traj))[order]
    lanes = (np.asarray(det.lanes(traj)) if hasattr(det, "lanes") else
             np.asarray(det.runs(traj)))[order]  # fmt: skip
    uid, t = traj.uid[order], traj.t[order]
    lat = None
    if lateral_column is not None:
        lat = np.asarray(traj.column(lateral_column), float) * (1.0 if lateral_left_positive
                                                                else -1.0)  # fmt: skip
    rej = dict.fromkeys(REJECTIONS, 0)
    out: dict[str, list[Any]] = {k: [] for k in ("uid", "tc", "ts", "te", "fr", "to", "side",
                                                 "shift", "merged", "rb", "ra")}  # fmt: skip
    seg_break = np.r_[True, (uid[1:] != uid[:-1]) | (np.diff(t) > step)]
    track_break = np.r_[True, uid[1:] != uid[:-1]]
    # changes across interruptions (inside one road user)
    gap_rows = np.flatnonzero(seg_break & ~track_break)
    rej["gap"] += int(np.sum(lab[gap_rows] != lab[gap_rows - 1]))
    bounds = np.r_[np.flatnonzero(seg_break), uid.size]
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        rows = np.arange(a, b)
        lr = lab[rows]
        cut = np.r_[0, np.flatnonzero(lr[1:] != lr[:-1]) + 1, rows.size]
        if cut.size <= 2:
            continue
        starts, ends = cut[:-1], cut[1:] - 1
        dur = t[rows[ends]] - t[rows[starts]] + traj.dt
        keep = dur >= min_dwell
        inner = np.ones(keep.size, bool)
        inner[[0, -1]] = False
        rej["boundary"] += int(np.sum(~keep & ~inner))
        # merge kept runs with the same label (noise between them removed)
        prev: int | None = None
        for r in np.flatnonzero(keep):
            if prev is None:
                prev = int(r)
                continue
            n_mid = int(r - prev - 1)
            if lr[starts[r]] == lr[starts[prev]]:
                rej["flicker"] += n_mid  # A B A: B was noise; the later A continues the run
                prev = int(r)
                continue
            kb, ka = rows[ends[prev]], rows[starts[r]]
            tc = 0.5 * (t[kb] + t[ka])
            sh, ts, te = _profile(traj, order[rows], int(kb - a), hand, window, span, v_lat_max,
                                  lat)  # fmt: skip
            if not abs(sh) >= min_shift:
                rej["no_shift"] += 1
            else:
                for key, val in (
                    ("uid", uid[kb]),
                    ("tc", tc),
                    ("ts", ts),
                    ("te", te),
                    ("fr", lanes[kb]),
                    ("to", lanes[ka]),
                    ("side", "left" if sh > 0 else "right"),
                    ("shift", sh),
                    ("merged", n_mid),
                    ("rb", order[kb]),
                    ("ra", order[ka]),
                ):
                    out[key].append(val)
            prev = int(r)
    cfg = {"method": det.name, **dict(det.settings), "min_dwell": min_dwell, "window": window,
           "min_shift": min_shift, "span": span, "v_lat_max": v_lat_max, "max_step": step,
           "handedness": hand_s, "lateral_column": lateral_column,
           "lateral_left_positive": lateral_left_positive}  # fmt: skip
    return LaneChangeEvents(
        np.asarray(out["uid"], np.int64), np.asarray(out["tc"], float),
        np.asarray(out["ts"], float), np.asarray(out["te"], float),
        np.asarray(out["fr"], np.int64), np.asarray(out["to"], np.int64),
        np.asarray(out["side"], dtype=str), np.asarray(out["shift"], float),
        np.asarray(out["merged"], np.int64), np.asarray(out["rb"], np.intp),
        np.asarray(out["ra"], np.intp), rej, cfg)  # fmt: skip
