r"""Decision, entry and conflict lines of a yield approach, and gap extraction from them.

The lines are **data**: either read from a Lanelet2 map of the site
(:func:`yield_approaches`, from its ``right_of_way`` regulatory elements) or given by the
caller (:meth:`YieldApproach.from_dict`, for instance from a JSON file). Every line carries its
source, and :meth:`YieldApproach.to_dict` records the full geometry, so an extraction can be
repeated and checked. Nothing about a site is assumed.

Rules of :func:`yield_approaches` (each recorded in ``source``):

* **yield lanelet** ``Y``: a ``yield`` member of a ``right_of_way`` element;
* **entry line**: the cross-section of ``Y`` where its centre line, extended straight by
  ``ref_tol`` m beyond its end, crosses one of the element's ``ref_line`` ways (the yield or
  stop line), clipped to ``Y``; otherwise the end of ``Y`` (where the conflict area begins).
  In the LevelX maps many ``ref_line`` ways lie metres away from the end of their yield
  lanelet, so the end is the usual result; the source says which;
* **decision line**: the cross-section ``decision_distance`` m upstream of the entry line along
  ``Y`` and its predecessors (while there is exactly one); shorter if the chain ends, with the
  distance used recorded;
* **yield path**: ``Y`` and the lanelets reachable from it within ``horizon`` m of the entry;
* **priority lanelets**: the element's ``right_of_way`` members and every lanelet reachable
  from them by successors, minus the yield path, of ``subtypes`` (roads);
* **conflicts**: a priority lanelet whose successor is on the yield path (a *merge*; line =
  its end) or whose centre line crosses that of a yield-path lanelet (a *cross*; line = its
  cross-section at the crossing). Merges and diverges between topologically connected
  lanelets are not crossings. Each conflict records the yield-path lanelet where it occurs
  (``branch``) and its distance downstream of the entry line.

:func:`approach_gaps` then applies :func:`.offered_gaps`: subjects cross the decision line
(arrival) and the entry line (departure) in the direction of travel; the conflicting stream
is the passages through the conflict lines in their direction of travel, without the subject
and without road users that crossed this approach's entry line (they enter from it). With
``conflicts="path"`` a subject faces only the conflicts on the yield-path lanelets it was
observed in after departing (all conflicts when it did not depart). Passages of one road user
through several conflict lines within ``dedup`` s count once.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.gap_acceptance.gaps import GapObservations, crossing_times, offered_gaps
from trajflow.maps import MOTOR_CLASSES, ROAD_SUBTYPES, LaneletMap, cross_section
from trajflow.summary import Describable

__all__ = ["Conflict", "Line", "YieldApproach", "approach_gaps", "concat_gaps",
           "yield_approaches"]  # fmt: skip


@dataclass(frozen=True)
class Line(Describable):
    """A directed line segment: road users cross it with ``b - a`` pointing to the right of
    their motion in a right-handed drawing (``direction=+1``), the reverse (``-1``) or both
    (``0``).
    """  # noqa: D205

    a: tuple[float, float]
    b: tuple[float, float]
    direction: int = 1
    source: str = ""

    @classmethod
    def from_segment(cls, seg: ArrayLike, source: str = "", direction: int = 1) -> Line:
        """From ``[[xa, ya], [xb, yb]]``."""
        s = np.asarray(seg, float)
        return cls((float(s[0, 0]), float(s[0, 1])), (float(s[1, 0]), float(s[1, 1])),
                   direction, source)  # fmt: skip

    def crossings(self, traj: Any, uids: ArrayLike | None = None) -> dict[str, NDArray[Any]]:
        """:func:`.crossing_times` through this line in its direction."""
        return crossing_times(traj, self.a, self.b, self.direction, uids)

    @property
    def midpoint(self) -> NDArray[np.float64]:
        """Centre of the segment."""
        return np.asarray(0.5 * (np.asarray(self.a, float) + np.asarray(self.b, float)), float)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {"a": list(self.a), "b": list(self.b), "direction": self.direction,
                "source": self.source}  # fmt: skip

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Line:
        """Inverse of :meth:`to_dict`."""
        return cls(tuple(map(float, d["a"])), tuple(map(float, d["b"])),  # type: ignore[arg-type]
                   int(d.get("direction", 1)), str(d.get("source", "")))  # fmt: skip


@dataclass(frozen=True)
class Conflict(Describable):
    """A conflict line with where it lies on the yield path.

    Attributes:
        line: The conflict line (crossed by the priority stream).
        kind: ``"merge"``, ``"cross"`` or ``"given"`` (by the caller).
        lanelet: Priority lanelet (``None`` if given).
        branch: Yield-path lanelet where the conflict occurs (``None``: applies to every
            subject).
        distance: Distance downstream of the entry line along the yield path (m).
    """

    line: Line
    kind: str = "given"
    lanelet: int | None = None
    branch: int | None = None
    distance: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {"line": self.line.to_dict(), "kind": self.kind, "lanelet": self.lanelet,
                "branch": self.branch, "distance": self.distance}  # fmt: skip

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Conflict:
        """Inverse of :meth:`to_dict`."""
        return cls(Line.from_dict(d["line"]), str(d.get("kind", "given")), d.get("lanelet"),
                   d.get("branch"), float(d.get("distance", float("nan"))))  # fmt: skip


@dataclass(frozen=True)
class YieldApproach(Describable):
    """Lines of one yield approach (one lane entering a roundabout or crossing a major road).

    Attributes:
        name: Label (used as the group of its rows).
        decision: Decision line (arrival).
        entry: Entry or yield line (departure).
        conflicts: Conflict lines.
        branches: ``{lanelet id: outline (k, 2)}`` of the yield-path lanelets, used to find the
            path of each subject (``conflicts="path"``); empty: every conflict applies.
        source: How the lines were obtained (map file, element, rules, registration).
    """

    name: str
    decision: Line
    entry: Line
    conflicts: tuple[Conflict, ...]
    branches: dict[int, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (complete geometry)."""
        return {"name": self.name, "decision": self.decision.to_dict(),
                "entry": self.entry.to_dict(),
                "conflicts": [c.to_dict() for c in self.conflicts],
                "branches": {str(k): np.asarray(v, float).round(3).tolist()
                             for k, v in self.branches.items()},
                "source": self.source}  # fmt: skip

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> YieldApproach:
        """From :meth:`to_dict` output or a hand-written description of a site."""
        return cls(str(d["name"]), Line.from_dict(d["decision"]), Line.from_dict(d["entry"]),
                   tuple(Conflict.from_dict(c) for c in d.get("conflicts", [])),
                   {int(k): np.asarray(v, float) for k, v in d.get("branches", {}).items()},
                   dict(d.get("source", {})))  # fmt: skip


# ---------------------------------------------------------------------------------- geometry
def _segments_cross(p: NDArray[np.float64], q: NDArray[np.float64]
                    ) -> list[tuple[float, float]]:  # fmt: skip
    """Arc lengths ``(on p, on q)`` of the crossings of two polylines."""
    sp = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    sq = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    out = []
    a0, da = p[:-1], np.diff(p, axis=0)
    for j in range(len(q) - 1):
        b0, db = q[j], q[j + 1] - q[j]
        den = da[:, 0] * db[1] - da[:, 1] * db[0]
        w = b0 - a0
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (w[:, 0] * db[1] - w[:, 1] * db[0]) / den
            u = (w[:, 0] * da[:, 1] - w[:, 1] * da[:, 0]) / den
        for i in np.flatnonzero((den != 0) & (s >= 0) & (s < 1) & (u >= 0) & (u < 1)):
            out.append((float(sp[i] + s[i] * (sp[i + 1] - sp[i])),
                        float(sq[j] + u[i] * (sq[j + 1] - sq[j]))))  # fmt: skip
    return out


def _upstream(lmap: LaneletMap, y: int, s_entry: float, dist: float
              ) -> tuple[NDArray[np.float64], float, list[int]]:  # fmt: skip
    """Cross-section ``dist`` m upstream of arc length ``s_entry`` on ``y``."""
    left, cur, chain = dist, y, [y]
    s = s_entry
    while True:
        if s - left >= 0:
            return cross_section(lmap.lanelets[cur], s - left), dist, chain
        left -= s
        pred = [p for p in lmap.predecessors(cur) if p in lmap.lanelets]
        if len(pred) != 1:
            return cross_section(lmap.lanelets[cur], 0.0), dist - left, chain
        cur = pred[0]
        chain.append(cur)
        s = lmap.lanelets[cur].length


def _connected(lmap: LaneletMap, a: int, b: int) -> bool:
    sa, sb = set(lmap.successors(a)), set(lmap.successors(b))
    pa, pb = set(lmap.predecessors(a)), set(lmap.predecessors(b))
    return bool(b in sa or a in sb or sa & sb or pa & pb)


def yield_approaches(
    lmap: LaneletMap,
    decision_distance: float,
    horizon: float = 50.0,
    subtypes: Sequence[str] = ROAD_SUBTYPES,
    ref_tol: float = 1.0,
    n_points: int = 100,
) -> list[YieldApproach]:
    """Yield approaches of a Lanelet2 map (rules in the module docstring).

    Args:
        lmap: The map, in the frame of the trajectories (see :func:`trajflow.maps.register`).
        decision_distance: Distance of the decision line upstream of the entry line (m); a
            choice of the analysis, no default.
        horizon: Length of the yield path searched for conflicts downstream of the entry (m).
        subtypes: Lanelet subtypes that can carry the priority stream.
        ref_tol: How far beyond the end of the yield lanelet a ``ref_line`` may lie (m).
        n_points: Points per centre line.

    Returns:
        One :class:`YieldApproach` per yield lanelet (name ``"<element>/<lanelet>"``).
    """
    if not decision_distance > 0:
        raise ValueError("decision_distance must be positive")
    msrc = {k: v for k, v in lmap.settings.items() if not k.startswith("_")}
    out = []
    for el in lmap.regulatory:
        if el["tags"].get("subtype") != "right_of_way":
            continue
        mem = el["members"]
        refs = [w for w in mem.get("ref_line", []) if w in lmap.ways]
        for y in mem.get("yield", []):
            if y not in lmap.lanelets:
                continue
            Y = lmap.lanelets[y]
            cy = Y.centerline(n_points)
            u = cy[-1] - cy[-2]
            ext = np.vstack([cy, cy[-1] + u / max(np.hypot(*u), 1e-9) * ref_tol])
            s_entry, ref_used = Y.length, None
            for w in refs:
                hits = _segments_cross(ext, lmap.way_xy(w))
                if hits:
                    s_entry, ref_used = min(hits[0][0], Y.length), w
                    break
            entry = Line.from_segment(cross_section(Y, s_entry), (
                f"ref_line way {ref_used} on lanelet {y}" if ref_used is not None
                else f"end of yield lanelet {y} (no ref_line crosses it)"))  # fmt: skip
            seg, used, chain = _upstream(lmap, y, s_entry, float(decision_distance))
            decision = Line.from_segment(
                seg, f"{used:.2f} m upstream of the entry along lanelets {chain}"
            )
            tree = {y: -s_entry}
            for k, d in lmap.reachable(lmap.successors(y), True, horizon).items():
                tree[k] = Y.length - s_entry + d
            for s_ in lmap.successors(y):
                tree.setdefault(s_, Y.length - s_entry)
            prio = {k for k in lmap.reachable([r for r in mem.get("right_of_way", [])
                                              if r in lmap.lanelets])
                    if lmap.lanelets[k].subtype in subtypes and k not in tree}  # fmt: skip
            conflicts: list[Conflict] = []
            for p in sorted(prio):
                P = lmap.lanelets[p]
                for s_ in lmap.successors(p):
                    if s_ in tree and tree[s_] >= 0:
                        conflicts.append(Conflict(Line.from_segment(
                            cross_section(P, P.length), f"end of priority lanelet {p} "
                            f"(merges into {s_})"), "merge", p, s_, float(tree[s_])))  # fmt: skip
                cp = P.centerline(n_points)
                for b, db in tree.items():
                    if _connected(lmap, p, b):
                        continue
                    for sp_, sb in _segments_cross(cp, lmap.lanelets[b].centerline(n_points)):
                        dist = db + sb
                        if dist < 0 or dist > horizon:
                            continue
                        conflicts.append(Conflict(Line.from_segment(
                            cross_section(P, sp_), f"priority lanelet {p} at its crossing "
                            f"with {b}"), "cross", p, b, float(dist)))  # fmt: skip
            branches = {k: lmap.lanelets[k].polygon() for k in tree}
            out.append(
                YieldApproach(
                    f"{el['id']}/{y}",
                    decision,
                    entry,
                    tuple(conflicts),
                    branches,
                    {
                        "map": msrc,
                        "element": el["id"],
                        "yield_lanelet": y,
                        "decision_distance": float(decision_distance),
                        "decision_distance_used": float(used),
                        "horizon": float(horizon),
                        "priority_subtypes": list(subtypes),
                        "ref_tol": float(ref_tol),
                        "rules": "trajflow.behavior.gap_acceptance.sites (module docstring)",
                    },
                )
            )
    return out


# -------------------------------------------------------------------------------- extraction
def _first_after(cr: Mapping[str, NDArray[Any]], after: Mapping[Any, float] | None = None
                 ) -> dict[Any, float]:  # fmt: skip
    out: dict[Any, float] = {}
    for u, t in zip(cr["uid"].tolist(), cr["t"].tolist(), strict=True):
        lo = -math.inf if after is None else after.get(u, math.inf)
        if t >= lo and u not in out:
            out[u] = t
    return out


def _inside(poly: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64]
            ) -> NDArray[np.bool_]:  # fmt: skip
    inside = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        cond = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cond & (x < xc)
    return inside


def approach_gaps(
    traj: Any,
    approach: YieldApproach,
    subject_classes: Sequence[str] = MOTOR_CLASSES,
    conflict_classes: Sequence[str] = MOTOR_CLASSES,
    conflicts: str = "path",
    observed: tuple[float, float] | None = None,
    dedup: float = 5.0,
    path_window: float = 10.0,
    prefix: str = "",
) -> GapObservations:
    """Offered lags and gaps at one yield approach (rules in the module docstring).

    Args:
        traj: :class:`.Trajectories` with ``kind`` (road-user class).
        approach: The lines.
        subject_classes: Classes of subjects.
        conflict_classes: Classes of the priority stream.
        conflicts: ``"path"`` (the conflicts on each subject's observed path) or ``"all"``.
        observed: Window over which the conflicting stream is completely observed (default:
            the first and last time stamp of ``traj``).
        dedup: Passages of one road user within this many seconds count once.
        path_window: Seconds after departure used to find a subject's path.
        prefix: Prepended to subject ids (``"<prefix><uid>"``) to keep them unique across
            recordings; empty keeps the integer ids.

    Returns:
        :class:`.GapObservations` (group = approach name; covariates ``speed_arrival`` (m/s)
        and ``kind``), with the approach and the extraction choices in ``settings``.
    """
    if conflicts not in ("path", "all"):
        raise ValueError("conflicts must be 'path' or 'all'")
    t, uid = np.asarray(traj.t, float), np.asarray(traj.uid)
    kind = np.asarray(traj.kind)
    win = (float(t.min()), float(t.max())) if observed is None else observed
    subj_uids = np.unique(uid[np.isin(kind, list(subject_classes))])
    conf_uids = np.unique(uid[np.isin(kind, list(conflict_classes))])
    arr = _first_after(approach.decision.crossings(traj, subj_uids))
    ent_all = approach.entry.crossings(traj)
    dep = _first_after({"uid": ent_all["uid"], "t": ent_all["t"]}, arr)
    entering = set(ent_all["uid"].tolist())
    no_arrival = len((entering & set(subj_uids.tolist())) - set(arr))
    passes = []
    for c in approach.conflicts:
        cr = c.line.crossings(traj, conf_uids)
        keep = ~np.isin(cr["uid"], list(entering))
        passes.append((c.branch, cr["uid"][keep], cr["t"][keep]))
    subjects = sorted(arr)
    vx, vy = np.asarray(traj.vx, float), np.asarray(traj.vy, float)
    x, y = np.asarray(traj.x, float), np.asarray(traj.y, float)
    order = np.lexsort((t, uid))
    us, first = np.unique(uid[order], return_index=True)
    bounds = dict(zip(us.tolist(), zip(first, np.r_[first[1:], order.size], strict=True),
                      strict=True))  # fmt: skip
    streams, ends, speed, kinds, modes = {}, [], [], [], {"path": 0, "all": 0, "none": 0}
    for u in subjects:
        lo, hi = bounds[u]
        r = order[lo:hi]
        ends.append(float(t[r].max()))
        speed.append(float(np.interp(arr[u], t[r], np.hypot(vx[r], vy[r]))))
        kinds.append(str(kind[r[0]]))
        use: set[Any] | None = None
        if conflicts == "path" and approach.branches and u in dep:
            m = (t[r] > dep[u]) & (t[r] <= dep[u] + path_window)
            use = {
                b
                for b, poly in approach.branches.items()
                if _inside(np.asarray(poly, float), x[r][m], y[r][m]).sum() >= 3
            }
            modes["path" if use else "none"] += 1
            use = use or None
        else:
            modes["all"] += 1
        ts: list[float] = []
        us_: list[Any] = []
        for b, pu, pt in passes:
            if use is None or b is None or b in use:
                k = pu != u
                ts.extend(pt[k].tolist())
                us_.extend(pu[k].tolist())
        o = np.argsort(ts, kind="stable")
        last: dict[Any, float] = {}
        kept = []
        for i in o:
            if ts[i] - last.get(us_[i], -math.inf) > dedup:
                kept.append(ts[i])
            last[us_[i]] = ts[i]
        streams[u] = np.asarray(kept, float)
    ids = [f"{prefix}{u}" for u in subjects] if prefix else subjects
    obs = offered_gaps(
        np.asarray(ids),
        [arr[u] for u in subjects],
        [dep.get(u, np.nan) for u in subjects],
        {i: streams[u] for i, u in zip(ids, subjects, strict=True)},
        win,
        end=ends,
        group=np.full(len(subjects), approach.name, dtype=object),
        covariates={"speed_arrival": np.asarray(speed), "kind": np.asarray(kinds, dtype=object)},
    )
    obs.settings.update({
        "approach": approach.to_dict(), "subject_classes": list(subject_classes),
        "conflict_classes": list(conflict_classes), "conflicts": conflicts,
        "dedup": dedup, "path_window": path_window, "observed_default": observed is None,
        "excluded": "the subject and road users that crossed this entry line",
        "entered_without_arrival": no_arrival, "path_modes": modes,
    })  # fmt: skip
    return obs


def concat_gaps(parts: Sequence[GapObservations]) -> GapObservations:
    """Stack observations of several approaches or recordings (subject ids must be unique)."""
    parts = [p for p in parts]
    if not parts:
        raise ValueError("nothing to concatenate")
    subs = np.concatenate([np.asarray(p.subjects.get("subject", [])) for p in parts])
    if np.unique(subs).size != subs.size:
        raise ValueError("subject ids repeat across parts; use prefix= to make them unique")
    cols = ("subject", "kind", "order", "size", "accepted", "start", "end", "size_censored",
            "wait", "n_rejected_before")  # fmt: skip
    rows = {k: np.concatenate([np.asarray(getattr(p, k)) for p in parts]) for k in cols}
    grp = None
    if all(p.group is not None for p in parts):
        grp = np.concatenate([np.asarray(p.group, dtype=object) for p in parts])
    keys = set.intersection(*(set(p.covariates) for p in parts))
    cov = {k: np.concatenate([np.asarray(p.covariates[k]) for p in parts]) for k in sorted(keys)}
    sk = set.intersection(*(set(p.subjects) for p in parts))
    sub = {k: np.concatenate([np.asarray(p.subjects[k], dtype=object if k == "status" else None)
                              for p in parts]) for k in sk}  # fmt: skip
    return GapObservations(
        **rows,
        group=grp,
        covariates=cov,
        subjects=sub,
        settings={"parts": [p.settings for p in parts]},
    )
