r"""Offered gaps from passage times: lags, gaps, acceptance, censoring (Master Prompt 9.4).

Operational definitions (all times in s; the caller chooses the lines, nothing is assumed):

* **Subject**: a road user of the minor stream (entering a roundabout, crossing or turning at a
  priority junction, merging from a ramp, a pedestrian at a kerb).
* **Arrival** ``a``: the subject reaches the decision point (for instance crosses a decision
  line upstream of the yield line); the start of its decision interval.
* **Departure** ``d``: the subject enters the conflict area (crosses the yield or entry line);
  the end of the decision interval. ``NaN``: not observed to depart.
* **Conflicting stream**: passage times ``c_1 < c_2 < ...`` of the priority road users at the
  conflict point (crossing of a conflict line), with the same reference point of the bodies as
  the subject's times (centres by default in :class:`.Trajectories`).
* **Lag**: from the arrival to the first passage after it, ``c_k - a``. **Gap**: between two
  consecutive passages, ``c_{m+1} - c_m``. The subject is offered the lag and then every gap
  that opens before it departs.
* **Accepted**: the lag or gap during which the subject departs (``c_m <= d < c_{m+1}``);
  **rejected**: every one that closed before the departure.
* **Observation window** ``observed = (t0, t1)``: the interval over which the conflicting
  stream is completely observed. Censoring is never hidden:

  - arrival before ``t0``: passages before ``t0`` are unknown, the subject is
    ``left_censored`` (no rows);
  - no departure by ``min(end, t1)``: the subject is ``right_censored``; its completed lag and
    gaps are rejected rows, the gap still open is not a row (neither accepted nor rejected);
  - an accepted lag or gap whose closing passage is after ``t1``: its size is only a lower
    bound (``size_censored``);
  - departure before arrival: ``invalid``; no passage after the arrival before ``t1``:
    the lag is open at ``t1``.

Each row also carries ``wait = start - arrival`` (0 for the lag), the order (0 = lag) and the
number of gaps the subject had rejected before it.

:func:`crossing_times` gives the passage times of trajectories through a line segment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["STATUSES", "GapObservations", "crossing_times", "offered_gaps", "segment_crossings"]

#: Subject status after extraction.
STATUSES = ("accepted_lag", "accepted_gap", "right_censored", "left_censored", "invalid")


def crossing_times(traj: Any, a: ArrayLike, b: ArrayLike, direction: int = 0,
                   uids: ArrayLike | None = None) -> dict[str, NDArray[Any]]:  # fmt: skip
    """Times at which trajectories cross the line segment from ``a`` to ``b``.

    The crossing time is interpolated linearly between the two samples around it. A sample
    exactly on the line counts once (segments are half-open). Gaps in a track (missing samples)
    are bridged by the straight segment between the samples around them.

    Args:
        traj: :class:`.Trajectories` (or any object with ``t``, ``uid``, ``x``, ``y``).
        a: First end of the segment ``(x, y)``.
        b: Second end.
        direction: ``+1``: only crossings for which ``b - a`` points to the right of the
            motion (drawn in a right-handed frame; e.g. a line from the left to the right
            bound of a lane, crossed in the direction of travel); ``-1``: the reverse; ``0``:
            both.
        uids: Only these road users (default all).

    Returns:
        ``{"uid", "t", "sign"}`` arrays sorted by time (``sign`` as ``direction``).
    """
    c = segment_crossings(traj, a, b, direction, uids)
    return {"uid": c["uid"], "t": c["t"], "sign": c["sign"]}


def segment_crossings(traj: Any, a: ArrayLike, b: ArrayLike, direction: int = 0,
                      uids: ArrayLike | None = None) -> dict[str, NDArray[Any]]:  # fmt: skip
    """:func:`crossing_times` with the rows around each crossing.

    Returns:
        ``{"uid", "t", "sign", "row0", "row1", "frac"}`` sorted by time: ``row0``/``row1`` are
        the row indices of ``traj`` before and after the crossing and ``frac`` its fraction
        between them in time (for interpolating other columns).
    """
    t = np.asarray(traj.t, float)
    uid = np.asarray(traj.uid)
    x, y = np.asarray(traj.x, float), np.asarray(traj.y, float)
    rows: NDArray[Any] = np.arange(t.size)
    if uids is not None:
        keep = np.isin(uid, np.asarray(uids))
        t, uid, x, y, rows = t[keep], uid[keep], x[keep], y[keep], rows[keep]
    o = np.lexsort((t, uid))
    t, uid, x, y, rows = t[o], uid[o], x[o], y[o], rows[o]
    same = uid[1:] == uid[:-1]
    A, B = np.asarray(a, float), np.asarray(b, float)
    e = B - A
    # side of each sample (a sample on the line counts on the non-negative side), so that
    # every crossing is found once even when a sample lies on the line to rounding
    c = e[0] * (y - A[1]) - e[1] * (x - A[0])
    side = c >= 0
    change = same & (side[1:] != side[:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = c[:-1] / (c[:-1] - c[1:])  # fraction along the motion
        qx = x[:-1] + s * np.diff(x)
        qy = y[:-1] + s * np.diff(y)
        u = ((qx - A[0]) * e[0] + (qy - A[1]) * e[1]) / float(e @ e)  # fraction along the line
    hit = change & (u >= 0) & (u <= 1)
    sign = np.where(side[1:], 1, -1)  # +1: b - a points to the right of the motion
    if direction:
        hit &= sign == int(np.sign(direction))
    tc = t[:-1][hit] + s[hit] * np.diff(t)[hit]
    order = np.argsort(tc, kind="stable")
    return {"uid": uid[:-1][hit][order], "t": tc[order], "sign": sign[hit][order],
            "row0": rows[:-1][hit][order], "row1": rows[1:][hit][order],
            "frac": s[hit][order]}  # fmt: skip


@dataclass(frozen=True, eq=False)
class GapObservations:
    """Offered lags and gaps, one row each (see the module docstring for the definitions).

    Attributes:
        subject: Subject id per row.
        kind: ``"lag"`` or ``"gap"``.
        order: 0 for the lag, then 1, 2, ... for the gaps.
        size: Duration (s); a lower bound where ``size_censored``.
        accepted: Whether the subject departed in it.
        start: Time it opened (arrival for the lag).
        end: Closing passage (``NaN`` when after the window).
        size_censored: The closing passage was not observed.
        wait: ``start`` minus the subject's arrival (s).
        n_rejected_before: Rejected lags and gaps of the subject before this one.
        group: Group per row (site, recording, ...), or ``None``.
        covariates: Further per-row columns (from per-subject values given to
            :func:`offered_gaps`).
        subjects: Per subject: ``subject``, ``arrival``, ``departure``, ``status``.
        settings: The observation window and other settings of the extraction.
    """

    subject: Any
    kind: Any
    order: Any
    size: Any
    accepted: Any
    start: Any
    end: Any
    size_censored: Any
    wait: Any
    n_rejected_before: Any
    group: Any = None
    covariates: dict[str, Any] = field(default_factory=dict)
    subjects: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of rows."""
        return int(np.size(self.size))

    def subset(self, mask: ArrayLike) -> GapObservations:
        """Rows selected by a boolean mask (subjects table kept)."""
        m = np.asarray(mask, bool)
        rows = {k: np.asarray(getattr(self, k))[m] for k in (
            "subject", "kind", "order", "size", "accepted", "start", "end", "size_censored",
            "wait", "n_rejected_before")}  # fmt: skip
        return GapObservations(
            **rows,
            group=None if self.group is None else np.asarray(self.group)[m],
            covariates={k: np.asarray(v)[m] for k, v in self.covariates.items()},
            subjects=self.subjects,
            settings=self.settings,
        )

    def column(self, name: str) -> NDArray[Any]:
        """A row attribute or covariate by name (``size``, ``wait``, ``lag`` (1 for a lag),
        ``order``, ``n_rejected_before`` or a covariate).
        """  # noqa: D205
        out: NDArray[Any]
        if name == "lag":
            out = (np.asarray(self.kind) == "lag").astype(float)
        elif name in self.covariates:
            out = np.asarray(self.covariates[name])
        elif name in ("size", "wait", "order", "n_rejected_before", "start", "end"):
            out = np.asarray(getattr(self, name), float)
        else:
            raise KeyError(f"no column {name!r}")
        return out

    def per_subject(self, kinds: Sequence[str] = ("lag", "gap")) -> dict[str, NDArray[Any]]:
        """One row per subject with rows of ``kinds``: largest rejected size (0 if none),
        accepted size (``NaN`` if none), whether the accepted size is censored, number
        rejected, and the status; the input of interval-censored critical-gap estimators.
        """  # noqa: D205
        k = np.isin(np.asarray(self.kind), list(kinds))
        subj = np.asarray(self.subject)[k]
        u, inv = np.unique(subj, return_inverse=True)
        size, acc = np.asarray(self.size, float)[k], np.asarray(self.accepted, bool)[k]
        cens = np.asarray(self.size_censored, bool)[k]
        rmax = np.zeros(u.size)
        np.maximum.at(rmax, inv[~acc], size[~acc])
        a = np.full(u.size, np.nan)
        a[inv[acc]] = size[acc]
        ac = np.zeros(u.size, bool)
        ac[inv[acc]] = cens[acc]
        st = dict(zip(self.subjects.get("subject", []), self.subjects.get("status", []),
                      strict=True))  # fmt: skip
        return {"subject": u, "max_rejected": rmax, "accepted": a, "accepted_censored": ac,
                "n_rejected": np.bincount(inv, weights=~acc, minlength=u.size).astype(int),
                "status": np.array([st.get(s, "") for s in u.tolist()], dtype=object)}  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Counts of subjects by status and of rows by kind and decision (aggregates only)."""
        st = np.asarray(self.subjects.get("status", []), dtype=object)
        kind, acc = np.asarray(self.kind), np.asarray(self.accepted, bool)
        cen = np.asarray(self.size_censored, bool)
        return {
            "n_subjects": int(st.size),
            "status": {s: int((st == s).sum()) for s in STATUSES},
            "rows": {kd: {"accepted": int(((kind == kd) & acc).sum()),
                          "rejected": int(((kind == kd) & ~acc).sum()),
                          "size_censored": int(((kind == kd) & cen).sum())}
                     for kd in ("lag", "gap")},
            "settings": self.settings,
        }  # fmt: skip


def offered_gaps(
    subject: ArrayLike,
    arrival: ArrayLike,
    departure: ArrayLike,
    conflicts: ArrayLike | Mapping[Any, ArrayLike],
    observed: tuple[float, float],
    end: ArrayLike | None = None,
    group: ArrayLike | None = None,
    covariates: Mapping[str, ArrayLike] | None = None,
) -> GapObservations:
    """Lags and gaps offered to each subject, with acceptance and censoring.

    Args:
        subject: Subject ids (one per subject).
        arrival: Arrival times at the decision point.
        departure: Departure times (``NaN``: not observed).
        conflicts: Passage times of the conflicting stream: one array for all subjects, or a
            mapping ``subject -> times`` (each subject its own stream, for instance per lane).
        observed: ``(t0, t1)``: the conflicting stream is completely observed in this interval.
        end: Last time each subject is observed (default ``t1``); a subject without departure
            is followed until ``min(end, t1)``.
        group: Group per subject (site, recording), copied to its rows.
        covariates: Further values per subject (vehicle class code, speed at arrival, ...),
            copied to its rows.

    Returns:
        :class:`GapObservations`.
    """
    sub = np.asarray(subject)
    arr, dep = np.asarray(arrival, float), np.asarray(departure, float)
    n = sub.size
    if arr.size != n or dep.size != n:
        raise ValueError("subject, arrival and departure need one value per subject")
    t0, t1 = map(float, observed)
    if not t0 < t1:
        raise ValueError("observed must be (t0, t1) with t0 < t1")
    stop = np.full(n, t1) if end is None else np.minimum(np.asarray(end, float), t1)
    cov = {k: np.asarray(v) for k, v in (covariates or {}).items()}
    for k, v in cov.items():
        if v.size != n:
            raise ValueError(f"covariate {k!r} needs one value per subject")
    grp = None if group is None else np.asarray(group)
    if isinstance(conflicts, Mapping):
        streams = [np.asarray(conflicts.get(s, []), float) for s in sub.tolist()]
    else:
        streams = [np.asarray(conflicts, float).ravel()] * n
    rows: dict[str, list[Any]] = {k: [] for k in (
        "subject", "kind", "order", "size", "accepted", "start", "end", "size_censored", "wait",
        "n_rejected_before", "i")}  # fmt: skip
    status: list[str] = []

    def add(i: int, kind: str, order: int, start: float, stop_: float, accepted: bool,
            cens: bool) -> None:  # fmt: skip
        for k, v in (
            ("subject", sub[i]),
            ("kind", kind),
            ("order", order),
            ("size", stop_ - start),
            ("accepted", accepted),
            ("start", start),
            ("end", np.nan if cens else stop_),
            ("size_censored", cens),
            ("wait", start - arr[i]),
            ("n_rejected_before", order),
            ("i", i),
        ):
            rows[k].append(v)  # fmt: skip

    for i in range(n):
        a, d = arr[i], dep[i]
        if not np.isfinite(a) or (np.isfinite(d) and d < a):
            status.append("invalid")
            continue
        if a < t0:
            status.append("left_censored")
            continue
        c = np.sort(streams[i][(streams[i] > a) & (streams[i] <= t1)])
        horizon = d if np.isfinite(d) and d <= t1 else stop[i]
        departed = bool(np.isfinite(d) and d <= t1 and d <= stop[i])
        prev, order = a, 0
        for cj in c:
            if departed and d < cj:  # accepted the lag or the gap that closes at cj
                add(i, "lag" if order == 0 else "gap", order, prev, cj, True, False)
                break
            if cj > horizon:  # still open at the end of observation: not a row
                break
            add(i, "lag" if order == 0 else "gap", order, prev, cj, False, False)
            prev, order = cj, order + 1
        else:
            if departed:  # closing passage after t1: size is a lower bound
                add(i, "lag" if order == 0 else "gap", order, prev, t1, True, True)
        if departed:
            status.append("accepted_lag" if order == 0 else "accepted_gap")
        else:
            status.append("right_censored")
    idx = np.asarray(rows.pop("i"), dtype=np.intp)
    out = {k: np.asarray(v) for k, v in rows.items()}
    if not idx.size:
        out = {k: np.asarray([], dtype=float) for k in rows}
        out["kind"] = np.asarray([], dtype=str)
        out["accepted"] = out["size_censored"] = np.asarray([], dtype=bool)
    return GapObservations(
        out["subject"], out["kind"].astype(str), out["order"].astype(np.int64),
        out["size"].astype(float), out["accepted"].astype(bool), out["start"].astype(float),
        out["end"].astype(float), out["size_censored"].astype(bool), out["wait"].astype(float),
        out["n_rejected_before"].astype(np.int64), None if grp is None else grp[idx],
        {k: v[idx] for k, v in cov.items()},
        {"subject": sub, "arrival": arr, "departure": dep,
         "status": np.asarray(status, dtype=object)},
        {"observed": [t0, t1], "lag": "first passage after the arrival",
         "gap": "consecutive passages of the conflicting stream"},
    )  # fmt: skip
