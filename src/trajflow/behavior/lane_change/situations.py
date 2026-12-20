r"""Choice situations from trajectories: lane topology, decision points and feasible alternatives.

The builder turns trajectories and accepted lane changes (:func:`.detect_lane_changes`) into
choice situations in long format (one row per available alternative), ready for
:class:`.ChoiceData`, :class:`.MNL`, :class:`.MOBILChoice` or :class:`.ClassifierChoice`.

**Lane topology** (:class:`LaneTopology`). Which lanes exist, in which order and where, comes
from the data set's lane coding, never from an assumption that left and right exist:

* highD: the lane markings of the recording metadata (``upperLaneMarkings``,
  ``lowerLaneMarkings``): with ``n`` markings in a direction there are ``n - 1`` lanes, numbered
  ``2 .. n_u`` in the upper and ``n_u + 2 .. n_u + n_l`` in the lower direction
  (:meth:`LaneTopology.from_highd`);
* NGSIM freeways: the data dictionaries' lane coding (:data:`NGSIM_LANES`; US-101 lanes 1-5 and
  the auxiliary lane 6, I-80 lanes 1-6; ramps and shoulders excluded)
  (:meth:`LaneTopology.from_ngsim`);
* anything else: :meth:`LaneTopology.from_lanes` with the lane ids of each direction.

The travel axis of each direction is the mean unit velocity of its moving samples (a straight
section is assumed; curved roads such as exiD need a lanelet model and are not handled here).
The longitudinal coordinate ``s`` is the position along that axis, the lateral one is positive
to the driver's left (frame handedness from :func:`.frame_handedness`). Lanes are ordered from
the driver's left to right by the lateral position of their centre (markings, else the median
of their samples); a given coding order is checked against the data and refused when they
disagree. A ``"main"`` lane exists over the whole observed section of its direction (quantiles
``quantile`` and ``1 - quantile`` of ``s``); any other kind (an auxiliary lane) only where it
was occupied (the same quantiles of its own samples).

**Decision points** (:data:`DECISION_RULES`): a lane change is decided at the maneuver start
``t_start`` (:class:`ManeuverStart`, default) or a fixed time before the crossing
(:class:`BeforeCrossing`). "Stay" situations are sampled on a regular time grid
(``stay_phase + k * stay_interval``), not at every frame (serial dependence, imbalance), and
not within ``exclude = (before, after)`` s of any lane change of the same road user. With
``stay_fraction < 1`` a random share of them is kept and given the weight ``1 / stay_fraction``
(reported; change situations have weight 1).

**Alternatives and attributes.** ``"stay"`` is always available; ``"left"``/``"right"`` when
the adjacent lane in that direction exists at the subject's position. The chosen alternative
of a change must be the adjacent lane (``from_lane`` -> ``to_lane``), else the event is dropped
and counted. For each alternative's lane, the leader (centre ahead of the subject's centre) and
the lag vehicle (centre behind) at the decision time give:

* ``lead_gap`` / ``lag_gap``: clear (bumper-to-bumper) gaps along the axis (m; negative when
  the vehicles overlap longitudinally), capped at ``max_range``; a vehicle beyond ``max_range``
  or none counts as absent (gap ``max_range``, ``*_present`` 0, speed difference 0);
* ``lead_dv = v_lead - v``, ``lag_dv = v_lag - v`` (m/s), ``lead_v``/``lag_v`` (m/s; the
  subject's speed when absent), ``lead_thw = lead_gap / v`` and ``lag_thw = lag_gap / v_lag``
  (s, within ``+- max_time_gap``, ``max_time_gap`` when absent); ``lead_uid``/``lag_uid``: the
  nearest vehicle ahead or behind in that lane whatever its distance (``-1``: none), for
  traceability only (ids are never reported by :meth:`ChoiceSituations.describe`).

Checks are applied in this order: decision time, sample, lanes, adjacency (changes only),
``edge``, ``lane_unstable``, ``chosen_unavailable``.
Censoring: a situation is kept only if ``max_range`` ahead of and behind the subject lies
inside the observed section, so an absent neighbour is truly absent (counted as ``edge``
otherwise). Every dropped event or situation is counted by reason (:data:`DROPS`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.behavior.lane_change.events import LaneChangeEvents, frame_handedness
from trajflow.registry import Registry
from trajflow.trajectories import Trajectories

__all__ = [
    "DECISION_RULES",
    "DROPS",
    "NGSIM_LANES",
    "BeforeCrossing",
    "ChoiceSituations",
    "LaneTopology",
    "ManeuverStart",
    "choice_situations",
]

ALTERNATIVES = ("left", "stay", "right")

#: Reasons a lane change or a stay situation is dropped (see the module docstring).
DROPS = (
    "no_decision_time",  # the rule gives no time (for instance t_start not found)
    "no_row",  # the subject has no sample at the decision time
    "excluded_lane",  # a ramp, a shoulder or a lane outside the topology
    "lane_mismatch",  # the subject is not in from_lane at the decision time
    "not_adjacent",  # to_lane is not the adjacent lane on the event's side
    "lane_unstable",  # lane differs at t -+ stable, or the track does not cover it
    "chosen_unavailable",  # the chosen adjacent lane does not exist at the position
    "edge",  # max_range ahead or behind is outside the observed section
)

#: Lane coding of the NGSIM freeway sites (data dictionaries, column 14 "Lane Identification"):
#: order from the driver's left to right, lane kinds other than ``"main"``, excluded lanes.
NGSIM_LANES: dict[str, dict[str, Any]] = {
    "US-101": {
        "order": (1, 2, 3, 4, 5, 6),
        "kinds": {6: "auxiliary"},
        "excluded": {7: "on-ramp (Ventura Boulevard)", 8: "off-ramp (Cahuenga Boulevard)"},
    },
    "I-80": {
        "order": (1, 2, 3, 4, 5, 6),
        "kinds": {},
        "excluded": {7: "on-ramp (Powell Street)", 9: "right shoulder"},
    },
}

FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- topology
@dataclass(frozen=True)
class LaneTopology:
    """Lanes per direction, their order, kinds and where they exist (see the module docstring).

    Attributes:
        order: Lane ids per direction, from the driver's left to right.
        axis: Unit travel vector per direction in the trajectory frame.
        section: Observed ``(s_lo, s_hi)`` per direction (m along its axis).
        extent: ``(s_lo, s_hi)`` per lane where it exists.
        kind: ``"main"``, ``"auxiliary"``, ... per lane.
        excluded: Lanes left out of choice situations, with the reason (ramps, shoulders).
        handedness: Handedness of the frame.
        source: Where the lane coding comes from.
        lateral_iqr: Interquartile range of the lateral position per lane (m; a check of the
            straight-section assumption; NaN without samples).
        centre: Lateral position of each lane's centre line (m, positive to the driver's left
            of the direction's travel axis through the frame origin).
    """

    order: dict[int, tuple[int, ...]]
    axis: dict[int, tuple[float, float]]
    section: dict[int, tuple[float, float]]
    extent: dict[int, tuple[float, float]]
    kind: dict[int, str]
    excluded: dict[int, str] = field(default_factory=dict)
    handedness: str = "right"
    source: str = ""
    lateral_iqr: dict[int, float] = field(default_factory=dict)
    centre: dict[int, float] = field(default_factory=dict)

    def direction(self, lane: int) -> int | None:
        """Direction of ``lane`` (``None`` if it is not in the topology)."""
        for d, lanes in self.order.items():
            if lane in lanes:
                return d
        return None

    def adjacent(self, lane: int, side: str) -> int | None:
        """Lane next to ``lane`` on the driver's ``side`` (``None`` if there is none)."""
        d = self.direction(lane)
        if d is None:
            return None
        lanes = self.order[d]
        i = lanes.index(lane) + (-1 if side == "left" else 1)
        return lanes[i] if 0 <= i < len(lanes) else None

    def exists(self, lane: int, s: Any) -> Any:
        """Whether ``lane`` exists at longitudinal position(s) ``s``."""
        lo, hi = self.extent.get(lane, (math.nan, math.nan))
        s = np.asarray(s, float)
        return (s >= lo) & (s <= hi)

    def describe(self) -> dict[str, Any]:
        """Everything as JSON-serialisable values."""
        return {
            "order": {str(d): list(v) for d, v in self.order.items()},
            "axis": {str(d): list(v) for d, v in self.axis.items()},
            "section": {str(d): list(v) for d, v in self.section.items()},
            "extent": {str(k): list(v) for k, v in self.extent.items()},
            "kind": {str(k): v for k, v in self.kind.items()},
            "excluded": {str(k): v for k, v in self.excluded.items()},
            "handedness": self.handedness, "source": self.source,
            "lateral_iqr": {str(k): v for k, v in self.lateral_iqr.items()},
            "centre": {str(k): v for k, v in self.centre.items()},
        }  # fmt: skip

    @classmethod
    def from_lanes(
        cls,
        traj: Trajectories,
        lanes: Mapping[int, Sequence[int]],
        *,
        order_given: bool = False,
        kinds: Mapping[int, str] | None = None,
        excluded: Mapping[int, str] | None = None,
        centres: Mapping[int, tuple[float, float]] | None = None,
        lane_column: str = "lane_id",
        quantile: float = 0.001,
        min_speed: float = 1.0,
        source: str = "",
    ) -> LaneTopology:
        """Topology from the lane ids of each direction (see the module docstring).

        Args:
            traj: Trajectories with the lane column.
            lanes: Lane ids per direction id.
            order_given: ``lanes`` lists each direction from left to right; checked on the data.
            kinds: Lane kinds other than ``"main"``.
            excluded: Lanes to leave out of situations, with the reason.
            centres: A point on each lane's centre line (frame coordinates), else the median
                position of its samples.
            lane_column: Lane column.
            quantile: Tail share cut from the observed extents.
            min_speed: Samples slower than this (m/s) do not define the travel axis.
            source: Provenance of the coding.

        Raises:
            ValueError: A direction without moving samples or with mixed travel directions, a
                lane without centre or samples, or a given order that the data contradict.
        """
        lane = np.asarray(traj.column(lane_column)).astype(np.int64)
        hand = 1.0 if (h := frame_handedness(traj)) == "right" else -1.0
        speed = np.hypot(traj.vx, traj.vy)
        kinds = dict(kinds or {})
        order: dict[int, tuple[int, ...]] = {}
        axis: dict[int, tuple[float, float]] = {}
        section: dict[int, tuple[float, float]] = {}
        extent: dict[int, tuple[float, float]] = {}
        kind: dict[int, str] = {}
        iqr: dict[int, float] = {}
        centre: dict[int, float] = {}
        for d, ids in lanes.items():
            ids = [int(i) for i in ids]
            rows = np.isin(lane, ids)
            mov = rows & (speed > min_speed)
            if not mov.any():
                raise ValueError(f"direction {d}: no moving samples in lanes {ids}")
            ux = float(np.mean(traj.vx[mov] / speed[mov]))
            uy = float(np.mean(traj.vy[mov] / speed[mov]))
            norm = math.hypot(ux, uy)
            if norm < 0.9:
                raise ValueError(f"direction {d}: lanes {ids} do not share one travel direction")
            ux, uy = ux / norm, uy / norm
            s = traj.x * ux + traj.y * uy
            e = hand * (ux * traj.y - uy * traj.x)
            section[d] = (float(np.quantile(s[rows], quantile)),
                          float(np.quantile(s[rows], 1 - quantile)))  # fmt: skip
            lat: dict[int, float] = {}
            for i in ids:
                r = lane == i
                if centres is not None and i in centres:
                    cx, cy = centres[i]
                    lat[i] = hand * (ux * cy - uy * cx)
                elif r.any():
                    lat[i] = float(np.median(e[r]))
                else:
                    raise ValueError(f"lane {i}: no centre given and no samples")
                q = np.quantile(e[r], [0.25, 0.75]) if r.any() else [math.nan, math.nan]
                iqr[i] = float(q[1] - q[0])
                kind[i] = kinds.get(i, "main")
                if kind[i] == "main":
                    extent[i] = section[d]
                elif r.any():
                    extent[i] = (float(np.quantile(s[r], quantile)),
                                 float(np.quantile(s[r], 1 - quantile)))  # fmt: skip
                else:
                    extent[i] = (math.nan, math.nan)
            by_data = tuple(sorted(ids, key=lambda i: -lat[i]))
            if order_given:
                seen = [i for i in ids if (lane == i).any()]
                data_order = [i for i in by_data if i in seen]
                if data_order != seen:
                    raise ValueError(f"direction {d}: lane coding {ids} (left to right) "
                                     f"disagrees with the data ({data_order})")  # fmt: skip
                order[d] = tuple(ids)
            else:
                order[d] = by_data
            axis[d] = (ux, uy)
            centre.update(lat)
        return cls(order, axis, section, extent, kind, dict(excluded or {}), h, source, iqr,
                   centre)  # fmt: skip

    @classmethod
    def from_highd(cls, traj: Trajectories, lane_column: str = "lane_id",
                   **kwargs: Any) -> LaneTopology:  # fmt: skip
        """Topology of a highD recording from its lane markings (``meta["recording"]``).

        Direction 1 is the upper carriageway, 2 the lower one (highD ``drivingDirection``).
        """
        rec = traj.meta.get("recording")
        if not isinstance(rec, Mapping) or "upperLaneMarkings" not in rec:
            raise ValueError("highD recording metadata with lane markings is needed "
                             "(read with the recordingMeta file)")  # fmt: skip
        up = [float(v) for v in str(rec["upperLaneMarkings"]).split(";")]
        lo = [float(v) for v in str(rec["lowerLaneMarkings"]).split(";")]
        nu = len(up)
        lanes = {1: list(range(2, nu + 1)), 2: list(range(nu + 2, nu + len(lo) + 1))}
        cx = float(np.median(traj.x))
        centres = {2 + k: (cx, (up[k] + up[k + 1]) / 2) for k in range(nu - 1)}
        centres.update({nu + 2 + k: (cx, (lo[k] + lo[k + 1]) / 2) for k in range(len(lo) - 1)})
        return cls.from_lanes(traj, lanes, centres=centres, lane_column=lane_column,
                              source="highD lane markings (recordingMeta)", **kwargs)  # fmt: skip

    @classmethod
    def from_ngsim(cls, traj: Trajectories, site: str | None = None,
                   lane_column: str = "lane_id", **kwargs: Any) -> LaneTopology:  # fmt: skip
        """Topology of an NGSIM freeway file from :data:`NGSIM_LANES` (one direction, id 1).

        The file must be read with ``coordinates="local"`` (a straight section frame).
        """
        if site is None:
            cat = traj.meta.get("catalog")
            rid = str(cat.get("recording", "")) if isinstance(cat, Mapping) else ""
            site = rid.split("/", 1)[0]
        if site not in NGSIM_LANES:
            raise ValueError(f"no lane coding for NGSIM site {site!r}; known: {list(NGSIM_LANES)}")
        if traj.meta.get("coordinates") != "local":
            raise ValueError("read NGSIM with coordinates='local' (straight section frame)")
        c = NGSIM_LANES[site]
        return cls.from_lanes(traj, {1: c["order"]}, order_given=True, kinds=c["kinds"],
                              excluded=c["excluded"], lane_column=lane_column,
                              source=f"NGSIM {site} data dictionary (lane identification)",
                              **kwargs)  # fmt: skip


# --------------------------------------------------------------------------- decision rules
class ManeuverStart:
    """Decision at the maneuver start ``t_start`` (NaN when it was not found)."""

    name = "start"

    def __init__(self) -> None:
        """No settings."""
        self.settings: dict[str, Any] = {}

    def times(self, events: LaneChangeEvents) -> FloatArray:
        """Decision time per event (s)."""
        out: FloatArray = np.asarray(events.t_start, np.float64).copy()
        return out


class BeforeCrossing:
    """Decision a fixed time ``lead`` (s) before the crossing ``t_cross``.

    Args:
        lead: Time before the crossing (s, > 0).
    """

    name = "before_cross"

    def __init__(self, lead: float = 3.0) -> None:
        """Store settings."""
        if not lead > 0:
            raise ValueError("lead must be > 0")
        self.lead = float(lead)
        self.settings = {"lead": self.lead}

    def times(self, events: LaneChangeEvents) -> FloatArray:
        """Decision time per event (s)."""
        out: FloatArray = np.asarray(events.t_cross, float) - self.lead
        return out


def _validate_rule(cls: Any) -> None:
    if not (callable(cls) and hasattr(cls, "name") and hasattr(cls, "times")):
        raise TypeError("a decision rule needs 'name' and times(events) -> decision times")


#: Decision-point rules by name; extend with ``DECISION_RULES.register`` or the entry-point
#: group ``trajflow.decision_rules`` (check with :func:`trajflow.testing.check_decision_rule`).
DECISION_RULES: Registry[Any] = Registry("decision rule", "trajflow.decision_rules", _validate_rule)
DECISION_RULES._builtin("start", ManeuverStart)
DECISION_RULES._builtin("before_cross", BeforeCrossing)


# --------------------------------------------------------------------------- situations
@dataclass(frozen=True)
class ChoiceSituations:
    """Choice situations in long format (one row per available alternative).

    Attributes:
        columns: Per-row arrays: ``situation``, ``alternative``, ``chosen``, ``chooser``,
            ``time``, ``stratum`` (``"change"``/``"stay"``), ``weight``, ``lane`` (subject),
            ``alt_lane``, ``s``, ``v``, ``length``, ``kind``, ``n_alternatives`` and the
            attributes of the module docstring.
        counts: Events, situations per stratum, eligible stay samples, drops per reason.
        settings: Decision rule, sampling, ranges and the topology.
    """

    columns: dict[str, Any]
    counts: dict[str, Any]
    settings: dict[str, Any]

    def __len__(self) -> int:
        """Number of situations."""
        return int(np.unique(self.columns["situation"]).size)

    def choice_data(
        self,
        attributes: Sequence[str] = ("lead_gap", "lead_dv", "lag_gap", "lag_dv"),
        specific: Mapping[str, Sequence[str]] | None = None,
        constants: bool = True,
        reference: str = "stay",
        weights: bool = False,
    ) -> Any:
        """:class:`.ChoiceData` with chooser groups, times and (optionally) the weights."""
        from trajflow.behavior.lane_change.choice import ChoiceData

        return ChoiceData.from_columns(
            self.columns, "situation", "alternative", "chosen", attributes, constants,
            reference, group="chooser", time="time", specific=specific,
            weight="weight" if weights else None,
        )  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Aggregates only (no ids or positions): counts, choice shares, settings."""
        c = self.columns
        first = np.unique(c["situation"], return_index=True)[1]
        ch = c["chosen"].astype(bool)
        return {
            "counts": dict(self.counts),
            "chosen": {a: int(((c["alternative"] == a) & ch).sum()) for a in ALTERNATIVES},
            "available": {a: int((c["alternative"] == a).sum()) for a in ALTERNATIVES},
            "choice_set_sizes": {int(k): int(v) for k, v in zip(*np.unique(
                c["n_alternatives"][first], return_counts=True), strict=True)},
            "weights": {f"{float(k):g}": int(v) for k, v in zip(*np.unique(
                c["weight"][first], return_counts=True), strict=True)},
            "n_choosers": int(np.unique(c["chooser"]).size),
            "settings": dict(self.settings),
        }  # fmt: skip


def _snap(times: FloatArray, t: FloatArray, tol: float) -> NDArray[np.intp]:
    """Rank of each ``t`` among the sorted unique ``times`` (``-1`` if none within ``tol``)."""
    i = np.clip(np.searchsorted(times, t), 1, max(times.size - 1, 1))
    i0 = np.clip(i - 1, 0, times.size - 1)
    near = np.where(np.abs(times[i0] - t) <= np.abs(times[i] - t), i0, i)
    ok = np.isfinite(t) & (np.abs(times[near] - np.where(np.isfinite(t), t, 0)) <= tol)
    return np.where(ok, near, -1).astype(np.intp)


def choice_situations(
    traj: Trajectories,
    events: LaneChangeEvents,
    topology: LaneTopology,
    *,
    decision: str | Any = "start",
    stay_interval: float = 2.0,
    stay_phase: float = 0.0,
    exclude: tuple[float, float] = (10.0, 5.0),
    stay_fraction: float = 1.0,
    seed: int = 0,
    max_range: float = 80.0,
    max_time_gap: float = 10.0,
    stable: float = 0.5,
    lane_column: str = "lane_id",
    recording: str = "",
    **decision_settings: Any,
) -> ChoiceSituations:
    """Choice situations of lane changes and sampled stays (see the module docstring).

    Args:
        traj: Trajectories with the lane column (the ones ``events`` came from).
        events: Accepted lane changes of ``traj``.
        topology: Lanes of the section.
        decision: Name in :data:`DECISION_RULES` or a rule object.
        stay_interval: Time between stay samples of one road user (s).
        stay_phase: Offset of the stay grid (s).
        exclude: No stay samples from ``t_cross - exclude[0]`` to ``t_cross + exclude[1]``.
        stay_fraction: Share of eligible stay samples kept (random, ``seed``).
        seed: Seed of that sample.
        max_range: Neighbours farther than this (m) are absent; also the censoring margin.
        max_time_gap: Bound of the time gaps (s).
        stable: The subject's lane must be the same ``stable`` s before and after (s; rounded
            to a whole number of time steps).
        lane_column: Lane column.
        recording: Prefix of the chooser ids (``"<recording>/<uid>"``), to pool recordings.
        **decision_settings: Passed to the rule when ``decision`` is a name.
    """
    if not (stay_interval > 0 and 0 < stay_fraction <= 1 and max_range > 0):
        raise ValueError("stay_interval > 0, 0 < stay_fraction <= 1 and max_range > 0 required")
    rule = DECISION_RULES[decision](**decision_settings) if isinstance(decision, str) else decision
    drops = dict.fromkeys(DROPS, 0)
    n = len(traj)
    lane = np.asarray(traj.column(lane_column)).astype(np.int64)
    dirs = np.full(n, -1, np.int64)
    for d, ids in topology.order.items():
        dirs[np.isin(lane, ids) & ~np.isin(lane, list(topology.excluded))] = d
    s = np.full(n, np.nan)
    v = np.full(n, np.nan)
    for d, (ux, uy) in topology.axis.items():
        m = dirs == d
        s[m] = traj.x[m] * ux + traj.y[m] * uy
        v[m] = traj.vx[m] * ux + traj.vy[m] * uy
    times = np.unique(traj.t)
    dt = traj.dt
    tol = 0.5 * dt
    t_rank = np.searchsorted(times, traj.t)
    # subject lookup by (uid, time rank)
    uids, ucode = np.unique(traj.uid, return_inverse=True)
    nt = np.int64(max(times.size, 1))
    key_u = ucode.astype(np.int64) * nt + t_rank
    o_u = np.argsort(key_u, kind="stable")
    k_u = key_u[o_u]

    def row_at(uid: Any, t: Any) -> NDArray[np.intp]:
        uc = np.searchsorted(uids, uid)
        uc_ok = (uc < uids.size) & (uids[np.minimum(uc, uids.size - 1)] == uid)
        r = _snap(times, np.asarray(t, float), tol)
        want = np.minimum(uc, uids.size - 1).astype(np.int64) * nt + r
        p = np.minimum(np.searchsorted(k_u, want), k_u.size - 1)
        ok = uc_ok & (r >= 0) & (k_u[p] == want)
        return np.where(ok, o_u[p], -1).astype(np.intp)

    # neighbour index: rows of the topology sorted by (time rank, lane, s)
    valid = np.flatnonzero(dirs >= 0)
    lanes_all = np.array(sorted({i for v_ in topology.order.values() for i in v_}), np.int64)
    lcode = np.searchsorted(lanes_all, lane[valid])
    span = float(np.nanmax(s) - np.nanmin(s)) if valid.size else 0.0
    W = span + 4 * max_range + 10.0
    s0 = float(np.nanmin(s)) if valid.size else 0.0
    bkey = t_rank[valid].astype(np.int64) * lanes_all.size + lcode
    comb = bkey * W + (s[valid] - s0)
    o_n = np.argsort(comb, kind="stable")
    comb_s, bkey_s, row_s = comb[o_n], bkey[o_n], valid[o_n]
    pos_of = np.full(n, -1, np.intp)
    pos_of[row_s] = np.arange(row_s.size)

    def neighbours(r: NDArray[np.intp], tl: NDArray[np.int64]) -> tuple[Any, Any]:
        """Leader and lag rows (-1 none) of subjects ``r`` in lanes ``tl``."""
        lead = np.full(r.size, -1, np.intp)
        lag = np.full(r.size, -1, np.intp)
        if r.size == 0:
            return lead, lag
        own = tl == lane[r]
        bk = t_rank[r].astype(np.int64) * lanes_all.size + np.searchsorted(lanes_all, tl)
        m = row_s.size
        p_own = pos_of[r]
        p_oth = np.searchsorted(comb_s, bk * W + (s[r] - s0), side="right")
        p_lead = np.where(own, p_own + 1, p_oth)
        p_lag = np.where(own, p_own - 1, p_oth - 1)
        okl = (p_lead < m) & (bkey_s[np.minimum(p_lead, m - 1)] == bk)
        okg = (p_lag >= 0) & (bkey_s[np.maximum(p_lag, 0)] == bk)
        lead[okl] = row_s[p_lead[okl]]
        lag[okg] = row_s[p_lag[okg]]
        return lead, lag

    h = max(round(stable / dt), 1) * dt if stable > 0 else 0.0  # a whole number of steps

    def stable_lane(r: NDArray[np.intp]) -> Any:
        a, b = row_at(traj.uid[r], traj.t[r] - h), row_at(traj.uid[r], traj.t[r] + h)
        return (a >= 0) & (b >= 0) & (lane[np.maximum(a, 0)] == lane[r]) & (
            lane[np.maximum(b, 0)] == lane[r])  # fmt: skip

    def edge_ok(r: NDArray[np.intp]) -> Any:
        ok = np.zeros(r.size, bool)
        for d, (lo, hi) in topology.section.items():
            m = dirs[r] == d
            half = traj.length[r] / 2
            ok |= m & (s[r] - half - max_range >= lo) & (s[r] + half + max_range <= hi)
        return ok

    # ---- change situations
    td = np.asarray(rule.times(events), float)
    ch_rows, ch_side = [], []
    for k in range(len(events)):
        if not np.isfinite(td[k]):
            drops["no_decision_time"] += 1
            continue
        r = int(row_at(np.asarray([events.uid[k]]), np.asarray([td[k]]))[0])
        fl, tl_ = int(events.from_lane[k]), int(events.to_lane[k])
        if r < 0:
            drops["no_row"] += 1
        elif (topology.direction(fl) is None or topology.direction(tl_) is None
              or fl in topology.excluded or tl_ in topology.excluded):  # fmt: skip
            drops["excluded_lane"] += 1
        elif lane[r] != fl:
            drops["lane_mismatch"] += 1
        elif topology.adjacent(fl, str(events.side[k])) != tl_:
            drops["not_adjacent"] += 1
        else:
            ch_rows.append(r)
            ch_side.append(str(events.side[k]))
    ch_r = np.asarray(ch_rows, np.intp)
    ch_s = np.asarray(ch_side, dtype=object)
    ok = edge_ok(ch_r)
    drops["edge"] += int((~ok).sum())
    ch_r, ch_s = ch_r[ok], ch_s[ok]
    ok = stable_lane(ch_r)
    drops["lane_unstable"] += int((~ok).sum())
    ch_r, ch_s = ch_r[ok], ch_s[ok]

    # ---- stay situations on the time grid, away from the road user's lane changes
    ph = (traj.t - stay_phase) / stay_interval
    on_grid = np.abs(ph - np.round(ph)) * stay_interval <= tol
    cand = np.flatnonzero(on_grid & (dirs >= 0))
    keep = np.ones(cand.size, bool)
    for u, tc in zip(events.uid, events.t_cross, strict=True):
        keep &= ~((traj.uid[cand] == u) & (traj.t[cand] >= tc - exclude[0])
                  & (traj.t[cand] <= tc + exclude[1]))  # fmt: skip
    cand = cand[keep]
    ok = edge_ok(cand)
    drops["edge"] += int((~ok).sum())
    cand = cand[ok]
    ok = stable_lane(cand)
    drops["lane_unstable"] += int((~ok).sum())
    cand = cand[ok]

    # ---- shared: availability, chosen available, edge
    subj = np.r_[ch_r, cand].astype(np.intp)
    stratum = np.r_[np.full(ch_r.size, "change", dtype=object), np.full(cand.size, "stay",
                                                                         dtype=object)]  # fmt: skip
    chosen_alt = np.r_[ch_s, np.full(cand.size, "stay", dtype=object)]
    adj = {side: np.array([topology.adjacent(int(lane[r]), side) or -1 for r in subj], np.int64)
           for side in ("left", "right")}  # fmt: skip
    avail = {side: np.array([a >= 0 and bool(topology.exists(int(a), s[r]))
                             for a, r in zip(adj[side], subj, strict=True)], bool)
             for side in ("left", "right")}  # fmt: skip
    avail["stay"] = np.ones(subj.size, bool)
    ch_av = np.array([avail[c][i] for i, c in enumerate(chosen_alt)], bool)
    drops["chosen_unavailable"] += int((~ch_av).sum())
    sel = ch_av
    subj, stratum, chosen_alt = subj[sel], stratum[sel], chosen_alt[sel]
    adj = {k: a[sel] for k, a in adj.items()}
    avail = {k: a[sel] for k, a in avail.items()}
    n_stay_eligible = int((stratum == "stay").sum())
    weight = np.ones(subj.size)
    if stay_fraction < 1:
        rng = np.random.default_rng(seed)
        st = stratum == "stay"
        drop_stay = st & (rng.random(subj.size) >= stay_fraction)
        weight[st] = 1.0 / stay_fraction
        subj, stratum, chosen_alt, weight = (a[~drop_stay] for a in (subj, stratum, chosen_alt,
                                                                     weight))  # fmt: skip
        adj = {k: a[~drop_stay] for k, a in adj.items()}
        avail = {k: a[~drop_stay] for k, a in avail.items()}

    # ---- rows per alternative
    out: dict[str, list[Any]] = {}
    S = subj.size
    sit_id = np.arange(S)
    vv = v[subj]
    for alt in ALTERNATIVES:
        m = avail[alt]
        r = subj[m]
        tl = lane[r] if alt == "stay" else adj[alt][m]
        lead, lag = neighbours(r, tl.astype(np.int64))
        vs = vv[m]
        half = traj.length[r] / 2
        cols: dict[str, Any] = {}
        for nm, nb, sign in (("lead", lead, 1.0), ("lag", lag, -1.0)):
            has = nb >= 0
            nb0 = np.maximum(nb, 0)
            gap = np.where(has, sign * (s[nb0] - s[r]) - half - traj.length[nb0] / 2, np.inf)
            present = has & (gap < max_range)
            vn = np.where(present, v[nb0], vs)
            cols[f"{nm}_uid"] = np.where(has, traj.uid[nb0], -1)
            cols[f"{nm}_gap"] = np.where(present, gap, max_range)
            cols[f"{nm}_dv"] = vn - vs
            cols[f"{nm}_v"] = vn
            cols[f"{nm}_present"] = present.astype(float)
            denom = np.maximum(vs if nm == "lead" else vn, 0.1)
            cols[f"{nm}_thw"] = np.where(present, np.clip(cols[f"{nm}_gap"] / denom,
                                                          -max_time_gap, max_time_gap),
                                         max_time_gap)  # fmt: skip
        n_alt = avail["left"].astype(int) + avail["right"].astype(int) + 1
        base = {
            "situation": sit_id[m], "alternative": np.full(r.size, alt, dtype=object),
            "chosen": chosen_alt[m] == alt,
            "chooser": np.array([f"{recording}/{u}" if recording else str(u)
                                 for u in traj.uid[r]], dtype=object),
            "time": traj.t[r], "stratum": stratum[m], "weight": weight[m], "lane": lane[r],
            "alt_lane": tl, "s": s[r], "v": vs, "length": traj.length[r],
            "kind": np.asarray(traj.kind)[r].astype(object), "n_alternatives": n_alt[m],
        }  # fmt: skip
        for name, val in {**base, **cols}.items():
            out.setdefault(name, []).append(np.asarray(val))
    columns = {k: np.concatenate(v_) for k, v_ in out.items()}
    rank = {a: i for i, a in enumerate(ALTERNATIVES)}
    o = np.lexsort((np.array([rank[str(a)] for a in columns["alternative"]]),
                    columns["situation"]))  # fmt: skip
    columns = {k: a[o] for k, a in columns.items()}
    columns["alternative"] = columns["alternative"].astype(str)
    columns["chooser"] = columns["chooser"].astype(str)
    columns["stratum"] = columns["stratum"].astype(str)
    columns["kind"] = columns["kind"].astype(str)
    counts = {
        "events": len(events), "change": int((stratum == "change").sum()),
        "stay": int((stratum == "stay").sum()), "stay_eligible": n_stay_eligible,
        "dropped": drops,
    }  # fmt: skip
    settings = {
        "decision": {"rule": rule.name, **dict(rule.settings)},
        "stay_interval": stay_interval, "stay_phase": stay_phase, "exclude": list(exclude),
        "stay_fraction": stay_fraction, "seed": seed, "max_range": max_range,
        "max_time_gap": max_time_gap, "stable": stable, "lane_column": lane_column,
        "weights": {"change": 1.0, "stay": 1.0 / stay_fraction},
        "events": dict(events.settings), "topology": topology.describe(),
    }  # fmt: skip
    return ChoiceSituations(columns, counts, settings)
