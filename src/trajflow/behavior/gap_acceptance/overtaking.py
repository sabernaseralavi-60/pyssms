r"""Gap acceptance at overtaking on two-lane two-way roads (Hoogendoorn, ch. 12).

Definitions (one longitudinal road axis; positions increase in the overtaker's direction):

* **Passive vehicle**: the vehicle to be overtaken; the **overtaker** follows it.
* **Oncomers**: road users travelling the other way (by default every road user whose median
  velocity along the axis has the opposite sign to the passive vehicle's).
* **Meeting**: the time at which an oncomer and a vehicle are at the same position
  (interpolated sign change of their position difference; at most one per pair).
* **Gap in time**: the interval between two successive meetings of the *passive vehicle* with
  oncomers; it equals the oncoming headway divided by ``1 + v_p / v_opp`` (:func:`relative_gap`).
  The **lag** runs from the overtaker's arrival (when it starts to follow and could overtake;
  given by the caller) to the first meeting. A subject is followed until the overtaker or the
  passive vehicle leaves the data. Offered lags and gaps, acceptance and censoring are
  exactly those of :func:`.offered_gaps` with the passive vehicle's meetings as the
  conflicting stream and the overtaking start as the departure, so every estimator of
  :data:`.GAP_ESTIMATORS` applies.
* **Gap in distance** (row covariates): ``passive_distance``, the distance the passive vehicle
  travels during the lag or gap (the book's remark 60), and ``oncomer_distance`` /
  ``oncomer_speed``, the distance from the overtaker to the oncomer that closes the lag or gap
  and that oncomer's speed, both when it opens (for drivers who judge distance, not time).
* **Maneuver** (:func:`overtaking_maneuvers`, for accepted gaps): ``used_time`` and
  ``used_distance`` from start to end of the overtaking; ``net_gap = t3 - t4``, from the
  meeting of the opening oncomer with the overtaker (``t4``) to the meeting of the closing
  oncomer with the passive vehicle (``t3``); ``margin``: from the end of the overtaking to the
  meeting of the closing oncomer with the overtaker (negative: not back in time).

The critical-gap distribution with a share of drivers who never overtake (the book's
Fig. 12.1) is :class:`.MaximumLikelihood` with ``never=True``.

Limitations: one road axis (a straight two-lane road or a road coordinate given as ``axis``);
flying and aborted overtakings are not separated; sight distance is assumed sufficient.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.gap_acceptance.gaps import GapObservations, offered_gaps

__all__ = ["meeting_times", "overtaking_gaps", "overtaking_maneuvers", "relative_gap"]


def relative_gap(headway: ArrayLike, v_passive: ArrayLike, v_oncoming: ArrayLike) -> Any:
    """Gap in time seen from the passive vehicle: ``|headway| / (1 + v_p / v_opp)`` (s)."""
    h, vp, vo = (np.asarray(a, float) for a in (headway, v_passive, v_oncoming))
    return np.abs(h) / (1.0 + vp / vo)


class _Tracks:
    """Tracks of every road user along ``axis``, indexed once."""

    def __init__(self, traj: Any, axis: str) -> None:
        x = np.asarray(getattr(traj, axis), float) if axis in ("x", "y") else np.asarray(
            traj.column(axis), float)  # fmt: skip
        o = np.lexsort((traj.t, traj.uid))
        self.u, self.t, self.x = np.asarray(traj.uid)[o], np.asarray(traj.t, float)[o], x[o]
        cut = np.r_[0, np.flatnonzero(self.u[1:] != self.u[:-1]) + 1, self.u.size]
        self.ids = self.u[cut[:-1]]
        self.span = {k.item(): (int(a), int(b)) for k, a, b in
                     zip(self.ids, cut[:-1], cut[1:], strict=True)}  # fmt: skip
        self.t0, self.t1 = self.t[cut[:-1]], self.t[cut[1:] - 1]
        self.sign = np.array([np.sign(_velocity(self.x[a:b], self.t[a:b]))
                              for a, b in zip(cut[:-1], cut[1:], strict=True)])  # fmt: skip

    def __call__(self, u: Any) -> tuple[Any, Any]:
        a, b = self.span[u.item() if hasattr(u, "item") else u]
        return self.t[a:b], self.x[a:b]

    def oncoming(self, ref: Any) -> list[Any]:
        i = int(np.searchsorted(self.ids, ref))
        tr = self(ref)
        m = (self.sign == -self.sign[i]) & (self.sign != 0) & (self.t0 < tr[0][-1]) & (
            self.t1 > tr[0][0])  # fmt: skip
        return list(self.ids[m].tolist())


def _meet(ta: Any, xa: Any, tb: Any, xb: Any) -> float:
    """First time the tracks ``a`` and ``b`` are at the same position (NaN if never)."""
    lo, hi = max(ta[0], tb[0]), min(ta[-1], tb[-1])
    if not lo < hi:
        return float("nan")
    tt = np.union1d(ta[(ta >= lo) & (ta <= hi)], tb[(tb >= lo) & (tb <= hi)])
    d = np.interp(tt, ta, xa) - np.interp(tt, tb, xb)
    k = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1]))
    if d[0] == 0:
        return float(tt[0])
    if not k.size:
        return float("nan")
    i = int(k[0])
    return float(tt[i] + (tt[i + 1] - tt[i]) * d[i] / (d[i] - d[i + 1]))


def _velocity(x: Any, t: Any) -> float:
    return float(np.median(np.diff(x) / np.diff(t))) if t.size > 1 else 0.0


def meeting_times(traj: Any, uid: Any, others: Sequence[Any] | None = None,
                  axis: str = "x") -> dict[str, NDArray[Any]]:  # fmt: skip
    """Meetings of road user ``uid`` with ``others`` (default: its oncomers), sorted by time.

    Default oncomers are the road users whose median velocity along ``axis`` has the opposite
    sign and whose track overlaps ``uid``'s in time.

    Returns:
        ``uid`` (the other road user) and ``t`` (meeting time, s), only pairs that meet.
    """
    tracks = traj if isinstance(traj, _Tracks) else _Tracks(traj, axis)
    ta, xa = tracks(uid)
    us = tracks.oncoming(uid) if others is None else list(others)
    tm = np.array([_meet(ta, xa, *tracks(u)) for u in us], float)
    ok = np.isfinite(tm)
    o = np.argsort(tm[ok], kind="stable")
    return {"uid": np.asarray(us)[ok][o] if ok.any() else np.asarray([], dtype=np.int64),
            "t": tm[ok][o]}  # fmt: skip


def overtaking_gaps(
    traj: Any,
    overtaker: ArrayLike,
    passive: ArrayLike,
    arrival: ArrayLike,
    departure: ArrayLike,
    observed: tuple[float, float],
    oncoming: Sequence[Any] | Mapping[Any, Sequence[Any]] | None = None,
    axis: str = "x",
    group: ArrayLike | None = None,
    covariates: Mapping[str, ArrayLike] | None = None,
) -> GapObservations:
    """Lags and gaps offered to overtakers by the oncoming stream (see the module docstring).

    Args:
        traj: Trajectories of overtakers, passive vehicles and oncomers.
        overtaker: Overtaker id per subject.
        passive: Passive vehicle per subject.
        arrival: Time each overtaker could start to overtake (s).
        departure: Start of the overtaking (s; NaN when it did not overtake while observed).
        observed: ``(t0, t1)`` over which the oncoming stream is completely observed.
        oncoming: Oncomers (one list for all, or per passive vehicle); default by direction.
        axis: ``"x"``, ``"y"`` or a column with the position along the road.
        group: Group per subject.
        covariates: Further values per subject.

    Returns:
        :class:`.GapObservations` with ``passive_distance``, ``oncomer_distance`` and
        ``oncomer_speed`` added to the row covariates (NaN for a size-censored row).
    """
    ov, pa = np.asarray(overtaker), np.asarray(passive)
    tr = _Tracks(traj, axis)
    meets: dict[Any, dict[str, Any]] = {}
    for p in np.unique(pa).tolist():
        oth = oncoming.get(p) if isinstance(oncoming, Mapping) else oncoming
        meets[p] = meeting_times(tr, p, None if oth is None else list(oth), axis)
    end = [min(tr(o)[0][-1], tr(p)[0][-1])
           for o, p in zip(ov.tolist(), pa.tolist(), strict=True)]  # fmt: skip
    obs = offered_gaps(ov, arrival, departure, {o: meets[p]["t"] for o, p in
                                                zip(ov.tolist(), pa.tolist(), strict=True)},
                       observed, end=end, group=group, covariates=covariates)  # fmt: skip
    by_sub = dict(zip(ov.tolist(), pa.tolist(), strict=True))
    n = len(obs)
    pdist, odist, ospeed = (np.full(n, np.nan) for _ in range(3))
    for i in range(n):
        s, a, b = obs.subject[i], float(obs.start[i]), float(obs.end[i])
        if not np.isfinite(b):
            continue
        p = by_sub[s.item() if hasattr(s, "item") else s]
        tp, xp = tr(p)
        pdist[i] = abs(float(np.interp(b, tp, xp) - np.interp(a, tp, xp)))
        m = meets[p]
        j = int(np.argmin(np.abs(m["t"] - b)))
        to, xo = tr(m["uid"][j])
        tv, xv = tr(s.item() if hasattr(s, "item") else s)
        if to[0] <= a <= to[-1] and tv[0] <= a <= tv[-1]:
            odist[i] = abs(float(np.interp(a, to, xo) - np.interp(a, tv, xv)))
            k = int(np.clip(np.searchsorted(to, a), 1, to.size - 1))
            ospeed[i] = abs(float((xo[k] - xo[k - 1]) / (to[k] - to[k - 1])))
    cov = dict(obs.covariates)
    cov.update(passive_distance=pdist, oncomer_distance=odist, oncomer_speed=ospeed)
    st = {**obs.settings, "conflicting_stream": "meetings of the passive vehicle with oncomers",
          "axis": axis}  # fmt: skip
    return GapObservations(obs.subject, obs.kind, obs.order, obs.size, obs.accepted, obs.start,
                           obs.end, obs.size_censored, obs.wait, obs.n_rejected_before,
                           obs.group, cov, obs.subjects, st)  # fmt: skip


def overtaking_maneuvers(
    traj: Any,
    overtaker: ArrayLike,
    passive: ArrayLike,
    t_start: ArrayLike,
    t_end: ArrayLike,
    oncoming: Sequence[Any] | Mapping[Any, Sequence[Any]] | None = None,
    axis: str = "x",
) -> dict[str, NDArray[np.float64]]:
    """Used time and distance, net gap and margin of completed overtakings (module docstring).

    Args:
        traj: Trajectories.
        overtaker: Overtaker per maneuver.
        passive: Passive vehicle per maneuver.
        t_start: Start of the overtaking (s), for instance the lane change's ``t_start``.
        t_end: End: back in the own lane (s), for instance the return change's ``t_end``.
        oncoming: As in :func:`overtaking_gaps`.
        axis: As in :func:`overtaking_gaps`.

    Returns:
        ``used_time``, ``used_distance``, ``gross_gap`` (``t3 - t2``), ``net_gap``
        (``t3 - t4``) and ``margin`` per maneuver (s or m; NaN where a meeting is missing).
    """
    ov, pa = np.asarray(overtaker), np.asarray(passive)
    ts, te = np.asarray(t_start, float), np.asarray(t_end, float)
    n = ov.size
    out: dict[str, NDArray[np.float64]] = {
        k: np.full(n, np.nan) for k in ("used_time", "used_distance", "gross_gap", "net_gap",
                                        "margin")}  # fmt: skip
    tr = _Tracks(traj, axis)
    for i in range(n):
        o, p = ov[i].item(), pa[i].item()
        oth = oncoming.get(p) if isinstance(oncoming, Mapping) else oncoming
        mp = meeting_times(tr, p, None if oth is None else list(oth), axis)
        tv, xv = tr(o)
        out["used_time"][i] = te[i] - ts[i]
        if tv[0] <= ts[i] and te[i] <= tv[-1]:
            out["used_distance"][i] = abs(float(np.interp(te[i], tv, xv)
                                                - np.interp(ts[i], tv, xv)))  # fmt: skip
        before = np.flatnonzero(mp["t"] <= ts[i])
        after = np.flatnonzero(mp["t"] > ts[i])
        if not after.size:
            continue
        t3 = float(mp["t"][after[0]])
        closing = mp["uid"][after[0]]
        t_mo = _meet(tv, xv, *tr(closing))
        out["margin"][i] = t_mo - te[i]
        if before.size:
            t2 = float(mp["t"][before[-1]])
            out["gross_gap"][i] = t3 - t2
            t4 = _meet(tv, xv, *tr(mp["uid"][before[-1]]))
            out["net_gap"][i] = t3 - t4
    return out
