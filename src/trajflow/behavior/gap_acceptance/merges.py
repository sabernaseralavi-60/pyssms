r"""Adjacent gaps for merges: lead and lag vehicles in the target lane over the decision interval.

At a ramp merge (or any forced lane change into a lane with traffic) the subject does not wait
at a line for passages; it travels alongside the target lane and is offered the space between
two consecutive vehicles of that lane. Operational definitions (positions are body centres on
the longitudinal coordinate ``s``, increasing in the direction of travel):

* **subject**: a road user in the ramp lane; **arrival**: it passes ``merge_start`` in the ramp
  lane (default ``"first_observed"``: the smallest ``s`` at which any subject entered the
  target lane, a property of the data, recorded); **departure**: its first sample in the
  target lane after the ramp lane;
* at each of its samples in ``[arrival, departure)`` the **lag** is the nearest target-lane
  vehicle with ``s <= s_subject`` and the **lead** the nearest with ``s > s_subject`` (same
  time stamp); each run of samples with the same ``(lag, lead)`` pair is one **offered gap**;
* its size is measured when it is first offered: ``space_gap`` = rear of the lead minus front
  of the lag (m) and ``size`` = ``space_gap`` divided by the lag's speed (s, the time the lag
  needs to reach the lead's rear position); ``lead_gap`` (lead rear minus subject front),
  ``lag_gap`` (subject rear minus lag front), ``dv_lead``, ``dv_lag`` (speed differences to
  the subject) and ``speed`` (the subject's) are covariates;
* **accepted**: the pair offered at the last sample before the departure; **rejected**: the
  earlier ones; a subject without departure is ``right_censored`` (its completed pairs are
  rejected rows, the open one is no row); arrival not observed (first seen past
  ``merge_start``): ``left_censored``;
* a subject offered a pair whose lead and lag overlap (negative space gap: a data error, for
  instance a lane-id switch of one of them) is ``invalid`` (no rows; counted in
  ``settings["invalid_overlap"]``);
* a missing lead or lag (none within the observed section ``[s_min, s_max]``) makes the size a
  lower bound (``size_censored``): the section end (start) stands in for the missing lead's rear
  (lag's front); with no lag the subject's speed is used; a lag slower than ``min_lag_speed``
  (a queue) gives the lower bound ``space_gap / min_lag_speed``.

The accepted gap is measured when it was first offered, not at the moment of merging; gaps
are not independent offers (the same pair can be offered to several subjects). ``lead_id`` and
``lag_id`` (``-1``: none) identify the pair.

The longitudinal coordinate is ``x`` or ``y`` on straight sections (highD, NGSIM), or any
position column with its velocity column (``"s"`` with ``"v_s"``, ``"merge_s"`` with
``"merge_v_s"``: the last ``_`` part prefixed by ``v_``), as written by
:meth:`trajflow.context.RoadCoordinates.annotate`. On curved roads (exiD) :func:`lanelet_merge`
codes the lanes from the provider's lanelet ids and measures ``s`` along the target lane's
centre line of a :class:`trajflow.maps.LaneDrop`; :func:`lanelet_merge_gaps` runs all steps with
the merge start of the map (the start of the crossable marking), and
:func:`neighbour_agreement` compares the pairs with the provider's neighbour columns.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.behavior.gap_acceptance.gaps import GapObservations

__all__ = ["adjacent_gaps", "lanelet_merge", "lanelet_merge_gaps", "merge_subjects",
           "neighbour_agreement"]


def _long(traj: Any, axis: str, sign: int | None, rows: NDArray[np.bool_]
          ) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:  # fmt: skip
    if axis in ("x", "y"):
        pos = np.asarray(getattr(traj, axis), float)
        vel = np.asarray(traj.vx if axis == "x" else traj.vy, float)
    else:
        vname = _velocity_column(axis)
        if axis not in traj.columns or vname not in traj.columns:
            raise ValueError(f"axis must be 'x', 'y' or a position column with {vname!r}")
        pos = np.asarray(traj.columns[axis], float)
        vel = np.asarray(traj.columns[vname], float)
    if sign is None:
        med = float(np.median(vel[rows])) if rows.any() else 0.0
        if med == 0.0:
            raise ValueError("cannot infer the direction of travel; give sign")
        sign = 1 if med > 0 else -1
    return sign * pos, sign * vel, int(sign)


def _velocity_column(axis: str) -> str:
    head, _, tail = axis.rpartition("_")
    return f"{head}_v_{tail}" if head else f"v_{tail}"


def merge_subjects(
    traj: Any,
    ramp_lane: int,
    target_lane: int,
    lane_column: str = "lane_id",
    axis: str = "y",
    sign: int | None = None,
    merge_start: float | str = "first_observed",
) -> dict[str, Any]:
    """Subjects of a ramp merge with arrival and departure times (definitions in the module
    docstring).

    Returns:
        ``{"subject", "arrival", "departure", "end", "status_hint", "settings"}`` (arrays per
        subject; ``arrival`` ``NaN`` when it was first seen past ``merge_start``).
    """  # noqa: D205
    lane = np.asarray(traj.columns[lane_column])
    t, uid = np.asarray(traj.t, float), np.asarray(traj.uid)
    s, _, sg = _long(traj, axis, sign, lane == target_lane)
    o = np.lexsort((t, uid))
    t, uid, lane, s = t[o], uid[o], lane[o], s[o]
    us, first = np.unique(uid, return_index=True)
    last = np.r_[first[1:], uid.size]
    on = [(u, a, b) for u, a, b in zip(us.tolist(), first, last, strict=True)
          if np.any(lane[a:b] == ramp_lane)]  # fmt: skip
    dep, dep_s = [], []
    for _, a, b in on:
        r = np.flatnonzero(lane[a:b] == ramp_lane)
        nxt = np.flatnonzero((lane[a:b] == target_lane) & (np.arange(b - a) > r[0]))
        k = nxt[0] if nxt.size else -1
        dep.append(t[a + k] if k >= 0 else np.nan)
        dep_s.append(s[a + k] if k >= 0 else np.nan)
    ds = np.asarray(dep_s, float)
    if merge_start == "first_observed":
        if not np.isfinite(ds).any():
            raise ValueError("no subject was observed to enter the target lane")
        s0, how = float(np.nanmin(ds)), "smallest s at which a subject entered the target lane"
    else:
        s0, how = float(merge_start), "given"
    arr, end = [], []
    for (_, a, b), d in zip(on, dep, strict=True):
        r = a + np.flatnonzero(lane[a:b] == ramp_lane)
        end.append(float(t[b - 1]))
        if s[r[0]] > s0:  # first seen in the ramp lane past the start: arrival not observed
            arr.append(np.nan)
            continue
        k = r[(s[r] >= s0)]
        if k.size == 0:  # never reached the start in the ramp lane
            arr.append(np.nan if np.isnan(d) else float(t[r[-1]]))
            continue
        j = k[0]
        arr.append(float(np.interp(s0, [s[j - 1], s[j]], [t[j - 1], t[j]]))
                   if j > r[0] else float(t[j]))  # fmt: skip
    return {
        "subject": np.asarray([u for u, _, _ in on]),
        "arrival": np.asarray(arr, float), "departure": np.asarray(dep, float),
        "end": np.asarray(end, float),
        "settings": {"ramp_lane": ramp_lane, "target_lane": target_lane,
                     "lane_column": lane_column, "axis": axis, "sign": sg,
                     "merge_start": s0, "merge_start_rule": how},
    }  # fmt: skip


def adjacent_gaps(
    traj: Any,
    subjects: Mapping[str, Any],
    target_lane: int | None = None,
    lane_column: str | None = None,
    axis: str | None = None,
    sign: int | None = None,
    section: tuple[float, float] | None = None,
    min_lag_speed: float = 0.5,
    tick: float | None = None,
) -> GapObservations:
    """Offered adjacent gaps of merging subjects (definitions in the module docstring).

    Args:
        traj: :class:`.Trajectories` with the lane column.
        subjects: Output of :func:`merge_subjects` (or the same keys: ``subject``,
            ``arrival``, ``departure``, ``end`` and ``settings`` with ``target_lane``,
            ``lane_column``, ``axis``, ``sign``).
        target_lane: Overrides ``subjects["settings"]["target_lane"]``.
        lane_column: Overrides the lane column of the settings.
        axis: Overrides the longitudinal axis of the settings.
        sign: Overrides the direction of travel of the settings.
        section: Observed ``(s_min, s_max)`` of the target lane (default: its range in
            ``traj``).
        min_lag_speed: At a lag speed below this (m/s; a queue) the size is ``space_gap`` divided
            by ``min_lag_speed`` and only a lower bound (``size_censored``).
        tick: Time step used to match time stamps (default: the median step of ``traj``).

    Returns:
        :class:`.GapObservations` (kind ``"gap"``; covariates ``space_gap``, ``lead_gap``,
        ``lag_gap``, ``dv_lead``, ``dv_lag``, ``speed``, ``lead_missing``, ``lag_missing``,
        ``lead_id``, ``lag_id``).
    """
    st = dict(subjects.get("settings", {}))
    tl = st.get("target_lane") if target_lane is None else target_lane
    lc = st.get("lane_column", "lane_id") if lane_column is None else lane_column
    ax = st.get("axis", "y") if axis is None else axis
    sg = st.get("sign") if sign is None else sign
    lane = np.asarray(traj.columns[lc])
    t, uid = np.asarray(traj.t, float), np.asarray(traj.uid)
    tgt = lane == tl
    s, v, sg = _long(traj, ax, sg, tgt)
    half = 0.5 * np.asarray(traj.length, float)
    dt = float(np.median(np.diff(np.unique(t)))) if tick is None else float(tick)
    k_all = np.rint(t / dt).astype(np.int64)
    s_min, s_max = ((float(s[tgt].min()), float(s[tgt].max())) if section is None
                    else (float(section[0]), float(section[1])))  # fmt: skip
    ti = np.flatnonzero(tgt)
    ti = ti[np.lexsort((s[ti], k_all[ti]))]
    tk = k_all[ti]
    by_uid: dict[Any, NDArray[np.intp]] = {}
    o = np.lexsort((t, uid))
    us, first = np.unique(uid[o], return_index=True)
    for u, a, b in zip(us.tolist(), first, np.r_[first[1:], o.size], strict=True):
        by_uid[u] = o[a:b]
    cols = ("subject", "order", "size", "accepted", "start", "end", "size_censored", "wait",
            "space_gap", "lead_gap", "lag_gap", "dv_lead", "dv_lag", "speed", "lead_missing",
            "lag_missing", "lead_id", "lag_id")  # fmt: skip
    rows: dict[str, list[Any]] = {c: [] for c in cols}
    status = []
    overlap = 0
    for u, a, d, e in zip(np.asarray(subjects["subject"]).tolist(), subjects["arrival"],
                          subjects["departure"], subjects["end"], strict=True):  # fmt: skip
        if not np.isfinite(a):
            status.append("left_censored")
            continue
        if np.isfinite(d) and d < a:
            status.append("invalid")
            continue
        r = by_uid.get(u, np.empty(0, np.intp))
        stop = d if np.isfinite(d) else e
        r = r[(t[r] >= a - 1e-9) & (t[r] < stop - 1e-9)]
        pairs, info = [], []
        for i in r:
            lo, hi = np.searchsorted(tk, k_all[i]), np.searchsorted(tk, k_all[i], "right")
            cand = ti[lo:hi]
            cand = cand[uid[cand] != u]
            j = np.searchsorted(s[cand], s[i], "right")
            lag = cand[j - 1] if j > 0 else -1
            lead = cand[j] if j < cand.size else -1
            pairs.append((uid[lag] if lag >= 0 else None, uid[lead] if lead >= 0 else None))
            info.append((i, lag, lead))
        runs: list[tuple[int, int]] = []
        for n, p in enumerate(pairs):
            if not runs or pairs[runs[-1][0]] != p:
                runs.append((n, n))
            else:
                runs[-1] = (runs[-1][0], n)
        departed = bool(np.isfinite(d))
        mine: dict[str, list[Any]] = {c: [] for c in cols}
        for q, (n0, n1) in enumerate(runs):
            last_run = q == len(runs) - 1
            if last_run and not departed:
                break  # still open at the end of observation: not a row
            i, lag, lead = info[n0]
            front_lag = s[lag] + half[lag] if lag >= 0 else s_min
            rear_lead = s[lead] - half[lead] if lead >= 0 else s_max
            space = rear_lead - front_lag
            vl = v[lag] if lag >= 0 else v[i]
            for c, val in (
                ("subject", u),
                ("order", q),
                ("size", space / max(vl, min_lag_speed)),
                ("accepted", last_run),
                ("start", t[i]),
                ("end", d if last_run else t[info[n1 + 1][0]] if n1 + 1 < len(info) else stop),
                ("size_censored", lag < 0 or lead < 0 or vl < min_lag_speed),
                ("wait", t[i] - a),
                ("space_gap", space),
                ("lead_gap", rear_lead - (s[i] + half[i])),
                ("lag_gap", (s[i] - half[i]) - front_lag),
                ("dv_lead", v[lead] - v[i] if lead >= 0 else math.nan),
                ("dv_lag", v[lag] - v[i] if lag >= 0 else math.nan),
                ("speed", v[i]),
                ("lead_missing", lead < 0),
                ("lag_missing", lag < 0),
                ("lead_id", int(uid[lead]) if lead >= 0 else -1),
                ("lag_id", int(uid[lag]) if lag >= 0 else -1),
            ):
                mine[c].append(val)  # fmt: skip
        if any(g < 0 for g in mine["space_gap"]):  # lead and lag overlap: a data error
            status.append("invalid")
            overlap += 1
            continue
        for c in cols:
            rows[c].extend(mine[c])
        if departed and runs:
            status.append("accepted_gap")
        elif departed:
            status.append("invalid")  # departed at the arrival sample: no offer observed
        else:
            status.append("right_censored")
    n = len(rows["subject"])
    f = {c: np.asarray(rows[c], float) for c in ("size", "start", "end", "wait", "space_gap",
                                                  "lead_gap", "lag_gap", "dv_lead", "dv_lag",
                                                  "speed")}  # fmt: skip
    order = np.asarray(rows["order"], np.int64)
    settings = {**st, "target_lane": tl, "lane_column": lc, "axis": ax, "sign": sg,
                "section": [s_min, s_max], "min_lag_speed": min_lag_speed, "tick": dt,
                "gap": "adjacent: (lag, lead) pair in the target lane, sized when first offered",
                "size": "space gap / lag speed (s)",
                "invalid_overlap": overlap}  # fmt: skip
    return GapObservations(
        np.asarray(rows["subject"]), np.full(n, "gap"), order, f["size"],
        np.asarray(rows["accepted"], bool), f["start"], f["end"],
        np.asarray(rows["size_censored"], bool), f["wait"], order.copy(), None,
        {k: f[k] for k in ("space_gap", "lead_gap", "lag_gap", "dv_lead", "dv_lag", "speed")}
        | {"lead_missing": np.asarray(rows["lead_missing"], bool),
           "lag_missing": np.asarray(rows["lag_missing"], bool),
           "lead_id": np.asarray(rows["lead_id"], np.int64),
           "lag_id": np.asarray(rows["lag_id"], np.int64)},
        {"subject": np.asarray(subjects["subject"]), "arrival": np.asarray(subjects["arrival"]),
         "departure": np.asarray(subjects["departure"]),
         "status": np.asarray(status, dtype=object)},
        settings,
    )  # fmt: skip


def lanelet_merge(
    traj: Any,
    lmap: Any,
    drop: Any,
    lanelet_column: str = "lanelet_id",
    prefix: str = "merge_",
    ramp_code: int = 1,
    target_code: int = 2,
) -> Any:
    """The rows of a lane drop's ending and target lanes, coded and with road coordinates.

    Rows whose lanelet (``lanelet_column``, the provider's lanelet id: exiD ``laneletId``) is in
    ``drop.lane`` get ``ramp_code``, those in ``drop.target`` ``target_code`` in the column
    ``{prefix}lane``; other rows are dropped. Positions and velocities along and across the
    target lane's centre line are added as ``{prefix}s``, ``{prefix}d``, ``{prefix}v_s``,
    ``{prefix}v_d`` (:meth:`trajflow.context.RoadCoordinates.annotate`). ``meta["merge"]`` has the
    drop, the codes and the columns.

    Args:
        traj: :class:`.Trajectories` with the lanelet column.
        lmap: The :class:`trajflow.maps.LaneletMap` of the recording.
        drop: A :class:`trajflow.maps.LaneDrop` of ``lmap``.
        lanelet_column: Lanelet id column.
        prefix: Prefix of the new columns.
        ramp_code: Code of the ending lane.
        target_code: Code of the target lane.
    """
    from trajflow.context.coordinates import RoadCoordinates

    ll = np.asarray(traj.columns[lanelet_column]).astype(np.int64)
    code = np.where(np.isin(ll, list(drop.target)), target_code, 0)
    code = np.where(np.isin(ll, list(drop.lane)), ramp_code, code)
    sub = traj.select(code > 0)
    cols = dict(sub.columns)
    cols[f"{prefix}lane"] = code[code > 0].astype(np.int64)
    sub = type(sub)(**{f: getattr(sub, f) for f in ("t", "uid", "x", "y", "heading", "vx",
                                                     "vy", "length", "width", "kind")},
                    source=sub.source, meta=dict(sub.meta), columns=cols)  # fmt: skip
    out = RoadCoordinates.from_lanelets(lmap, drop.target).annotate(sub, prefix)
    out.meta["merge"] = {**drop.describe(), "lanelet_column": lanelet_column,
                         "lane_column": f"{prefix}lane", "axis": f"{prefix}s",
                         "ramp_code": ramp_code, "target_code": target_code}  # fmt: skip
    return out


def lanelet_merge_gaps(
    traj: Any,
    lmap: Any,
    drop: Any,
    lanelet_column: str = "lanelet_id",
    merge_start: float | str = "map",
    **kwargs: Any,
) -> GapObservations:
    """Offered adjacent gaps at a lane drop: :func:`lanelet_merge`, then :func:`merge_subjects`
    and :func:`adjacent_gaps` along the target lane's centre line.

    Args:
        traj: :class:`.Trajectories` with the lanelet column.
        lmap: The map.
        drop: A :class:`trajflow.maps.LaneDrop`.
        lanelet_column: Lanelet id column.
        merge_start: ``"map"`` (default): ``drop.merge_start``, where the crossable marking
            starts; ``"first_observed"`` or a number as in :func:`merge_subjects`.
        **kwargs: Passed to :func:`adjacent_gaps` (``min_lag_speed``, ``tick``, ``section``;
            default section: the target lane's centre line, ``(0, drop.target_length)``).
    """  # noqa: D205
    fr = lanelet_merge(traj, lmap, drop, lanelet_column)
    m = fr.meta["merge"]
    start = drop.merge_start if merge_start == "map" else merge_start
    subj = merge_subjects(fr, m["ramp_code"], m["target_code"], m["lane_column"], m["axis"], 1,
                          start)  # fmt: skip
    subj["settings"]["merge_start_rule"] = (
        "start of the crossable marking (map)" if merge_start == "map"
        else subj["settings"]["merge_start_rule"])  # fmt: skip
    subj["settings"]["drop"] = drop.describe()
    kwargs.setdefault("section", (0.0, drop.target_length))
    return adjacent_gaps(fr, subj, **kwargs)


def neighbour_agreement(
    gaps: GapObservations,
    traj: Any,
    lead_column: str = "leftLeadId",
    lag_column: str = "leftRearId",
    tick: float | None = None,
) -> dict[str, Any]:
    """Compare the offered pairs with the provider's neighbour columns.

    For each row of ``gaps`` the subject's sample at the row's ``start`` (when the pair was
    first offered) is looked up in ``traj``, and the pair's ``lead_id``/``lag_id`` are compared
    with ``lead_column``/``lag_column`` (exiD ``leftLeadId``/``leftRearId`` for a target lane on
    the left; ``-1`` = none). The provider's definitions differ (for instance, a vehicle
    alongside is in neither of its columns but is the lead or the lag here), so disagreement is
    a count to inspect, not an error.

    Returns:
        Per ``"lead"`` and ``"lag"``: counts ``agree`` (same id), ``both_none``, ``ours_only``,
        ``provider_only``, ``different`` and the share ``agree / (n - both_none)``; ``n`` rows,
        ``not_found`` rows without a sample, and the columns used.
    """
    t, uid = np.asarray(traj.t, float), np.asarray(traj.uid)
    dt = float(np.median(np.diff(np.unique(t)))) if tick is None else float(tick)
    key = {(int(u), int(k)): i for i, (u, k) in
           enumerate(zip(uid.tolist(), np.rint(t / dt).astype(np.int64).tolist(), strict=True))}
    out: dict[str, Any] = {"n": len(gaps), "not_found": 0, "columns": [lead_column, lag_column]}
    found = []
    for u, s0 in zip(np.asarray(gaps.subject).tolist(), gaps.start, strict=True):
        i = key.get((int(u), int(np.rint(s0 / dt))), -1)
        found.append(i)
    idx = np.asarray(found, np.int64)
    out["not_found"] = int((idx < 0).sum())
    ok = idx >= 0
    for name, col, ours in (("lead", lead_column, "lead_id"), ("lag", lag_column, "lag_id")):
        prov = np.asarray(traj.columns[col]).astype(np.int64)[idx[ok]]
        prov = np.where(prov < 0, -1, prov)
        mine = np.asarray(gaps.covariates[ours], np.int64)[ok]
        both = (mine < 0) & (prov < 0)
        c = {"agree": int(((mine == prov) & ~both).sum()), "both_none": int(both.sum()),
             "ours_only": int(((mine >= 0) & (prov < 0)).sum()),
             "provider_only": int(((mine < 0) & (prov >= 0)).sum()),
             "different": int(((mine >= 0) & (prov >= 0) & (mine != prov)).sum())}  # fmt: skip
        rest = int(ok.sum()) - c["both_none"]
        out[name] = {**c, "share": c["agree"] / rest if rest else float("nan")}
    return out
