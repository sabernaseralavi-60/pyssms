r"""Data-quality reports for trajectories: they describe problems and never change the data.

:func:`check` runs a fixed list of checks on a :class:`~trajflow.trajectories.Trajectories` and
returns a :class:`QualityReport` of aggregate counts. Nothing is removed, filled or smoothed;
the data are read only, and the report holds no rows, ids or coordinates (so a report on
licensed data can be kept and shared as an aggregate).

=======================  ========  =========================================================
code                     severity  what is counted (rows unless stated otherwise)
=======================  ========  =========================================================
``nonfinite``            error     NaN or infinite values in a core field or a float column
``duplicate_rows``       error     a second row of the same road user at the same time stamp
``irregular_sampling``   warning   steps of a track whose length is not a multiple of the
                                   nominal interval (relative tolerance ``dt_rel_tol``)
``track_gaps``           warning   steps of a track longer than one nominal interval (missing
                                   frames); ``tracks`` = road users with at least one gap
``invalid_size``         error     length or width ``<= 0`` (unknown) or above the maximum
``size_varies``          info      road users whose length or width changes over the track
``speed_implausible``    warning   speed above the maximum for the road-user kind
``accel_implausible``    warning   acceleration magnitude above ``max_accel``: the source's
                                   own columns (``observed``) and, separately, finite
                                   differences of the velocity (``derived``)
``speed_position``       warning   steps where the stated speed and the speed implied by the
                                   positions differ by more than ``speed_tol``
``short_tracks``         info      road users with fewer than ``min_track_rows`` rows
``dangling_neighbour``   warning   rows whose ``leader_id``/``follower_id`` names a road user
                                   that has no row at that time stamp
=======================  ========  =========================================================

The thresholds (:class:`Thresholds`) are screening limits chosen to flag values that are
physically implausible for road traffic, not calibrated error bounds; change them for your use.
A flagged value is not necessarily wrong, and an unflagged one is not necessarily right.

:func:`internal_consistency` (one track) and :func:`consistency` (all tracks, aggregates only)
measure how well positions, speeds and accelerations agree with each other (Punzo,
Borzacchiello and Ciuffo, 2011), for instance before and after
:func:`trajflow.preprocessing.smooth_trajectories`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from trajflow.geometry import FloatArray, StrArray
from trajflow.summary import Describable
from trajflow.trajectories import Trajectories

__all__ = [
    "Issue", "QualityReport", "Thresholds", "check", "check_many", "consistency",
    "internal_consistency",
]

_CORE = ("t", "x", "y", "heading", "vx", "vy", "length", "width")


@dataclass(frozen=True)
class Thresholds(Describable):
    """Screening limits of :func:`check` (SI units).

    Attributes:
        max_speed: Maximum speed (m/s) by lower-case road-user kind; ``"*"`` for all others.
        max_accel: Maximum acceleration magnitude (m/s^2); about 1.5 g, above what tyres allow.
        max_length: Maximum body length (m).
        max_width: Maximum body width (m).
        speed_tol: Allowed difference between stated and position-implied speed (m/s).
        dt_rel_tol: Relative tolerance for a time step to count as a multiple of the interval.
        min_track_rows: Tracks with fewer rows are reported as short.
    """

    max_speed: Mapping[str, float] = field(
        default_factory=lambda: {"pedestrian": 10.0, "bicycle": 25.0, "*": 70.0}
    )
    max_accel: float = 15.0
    max_length: float = 30.0
    max_width: float = 5.0
    speed_tol: float = 2.0
    dt_rel_tol: float = 0.05
    min_track_rows: int = 3


@dataclass(frozen=True)
class Issue(Describable):
    """One check's result.

    Attributes:
        code: Check name (see the module docstring).
        severity: ``"error"``, ``"warning"`` or ``"info"``.
        count: Number of affected rows (or steps, or tracks; see ``unit``).
        unit: ``"rows"``, ``"steps"`` or ``"tracks"``.
        total: Number of rows, steps or tracks checked.
        tracks: Number of road users affected (``-1`` where not counted).
        detail: Aggregate numbers (per-field counts, quantiles, thresholds).
    """

    code: str
    severity: str
    count: int
    unit: str
    total: int
    tracks: int = -1
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def fraction(self) -> float:
        """``count / total`` (0 for an empty total)."""
        return self.count / self.total if self.total else 0.0


@dataclass(frozen=True)
class QualityReport(Describable):
    """Aggregate result of :func:`check`.

    Attributes:
        source: ``Trajectories.source``.
        n_rows: Rows checked.
        n_tracks: Road users checked.
        dt: Nominal sampling interval used (s).
        dt_from: ``"frame_rate"`` (from the reader's metadata) or ``"median"`` (of the steps).
        issues: One :class:`Issue` per check that found something (``count > 0``).
        thresholds: The thresholds used.
    """

    source: str
    n_rows: int
    n_tracks: int
    dt: float
    dt_from: str
    issues: tuple[Issue, ...]
    thresholds: Thresholds

    @property
    def ok(self) -> bool:
        """No issue of severity ``"error"``."""
        return not any(i.severity == "error" for i in self.issues)

    def issue(self, code: str) -> Issue | None:
        """The issue with ``code``, or ``None`` if that check found nothing."""
        return next((i for i in self.issues if i.code == code), None)

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary (for JSON run records)."""
        d = asdict(self)
        d["thresholds"]["max_speed"] = dict(self.thresholds.max_speed)
        d["issues"] = [{**asdict(i), "fraction": i.fraction} for i in self.issues]
        d["ok"] = self.ok
        return d

    def table(self) -> str:
        """Fixed-width text table of the issues."""
        head = f"{self.source}: {self.n_rows} rows, {self.n_tracks} tracks, dt = {self.dt:g} s"
        rows = [f"{'code':<20} {'severity':<8} {'count':>10} {'unit':<6} {'fraction':>9}"]
        rows += [f"{i.code:<20} {i.severity:<8} {i.count:>10} {i.unit:<6} {i.fraction:>9.2e}"
                 for i in self.issues]  # fmt: skip
        return "\n".join([head, *rows]) if self.issues else head + "\nno issues"


def _max_speed(kind: StrArray, th: Thresholds) -> FloatArray:
    low = np.char.lower(kind.astype(str))
    out = np.full(low.shape, th.max_speed.get("*", np.inf), dtype=float)
    for k, v in th.max_speed.items():
        if k != "*":
            out[low == k] = v
    return out


def _q(a: FloatArray) -> dict[str, float]:
    if a.size == 0:
        return {}
    p50, p95, p99 = np.quantile(a, [0.5, 0.95, 0.99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}


def check(traj: Trajectories, thresholds: Thresholds | None = None) -> QualityReport:
    """Run every check on ``traj`` (read only) and return the aggregate report."""
    th = thresholds if thresholds is not None else Thresholds()
    n = len(traj)
    issues: list[Issue] = []

    def add(code: str, sev: str, count: int, unit: str, total: int, tracks: int = -1, /,
            **detail: Any) -> None:  # fmt: skip
        if count > 0:
            issues.append(Issue(code, sev, int(count), unit, int(total), int(tracks), detail))

    # non-finite values
    bad: dict[str, int] = {}
    for f in _CORE:
        k = int(np.count_nonzero(~np.isfinite(getattr(traj, f))))
        if k:
            bad[f] = k
    for name, col in traj.columns.items():
        if np.issubdtype(np.asarray(col).dtype, np.floating):
            k = int(np.count_nonzero(~np.isfinite(col)))
            if k:
                bad[name] = k
    any_bad = np.zeros(n, dtype=bool)
    for f in _CORE:
        any_bad |= ~np.isfinite(getattr(traj, f))
    add("nonfinite", "error", int(any_bad.sum()), "rows", n, per_field=bad)

    o = np.lexsort((traj.t, traj.uid))
    uid, t = traj.uid[o], traj.t[o]
    same = uid[1:] == uid[:-1] if n > 1 else np.zeros(0, dtype=bool)
    step = np.diff(t)[same] if n > 1 else np.zeros(0)
    ids = np.unique(uid)
    add("duplicate_rows", "error", int(np.count_nonzero(step == 0)), "rows", n,
        len(np.unique(uid[1:][same][step == 0])))  # fmt: skip

    fr = traj.meta.get("frame_rate")
    if isinstance(fr, (int, float)) and fr > 0:
        dt, dt_from = 1.0 / float(fr), "frame_rate"
    else:
        pos = step[step > 0]
        dt, dt_from = (float(np.median(pos)) if pos.size else float("nan")), "median"
    ok_step = step > 0
    if np.isfinite(dt) and ok_step.any():
        ratio = step[ok_step] / dt
        irregular = np.abs(ratio - np.round(ratio)) > th.dt_rel_tol
        add("irregular_sampling", "warning", int(irregular.sum()), "steps", int(ok_step.sum()),
            **_q(step[ok_step][irregular]))  # fmt: skip
        gap = ratio > 1.0 + th.dt_rel_tol
        gap_uid = uid[1:][same][ok_step][gap]
        add("track_gaps", "warning", int(gap.sum()), "steps", int(ok_step.sum()),
            len(np.unique(gap_uid)), longest_s=float(step[ok_step][gap].max()) if gap.any()
            else 0.0)  # fmt: skip

    # body size
    lw_bad = ((traj.length <= 0) | (traj.width <= 0) | (traj.length > th.max_length)
              | (traj.width > th.max_width))  # fmt: skip
    add("invalid_size", "error", int(lw_bad.sum()), "rows", n, len(np.unique(traj.uid[lw_bad])),
        max_length=th.max_length, max_width=th.max_width)  # fmt: skip
    if n > 1:
        ln, wd = traj.length[o], traj.width[o]
        ch = same & ((ln[1:] != ln[:-1]) | (wd[1:] != wd[:-1]))
        k = len(np.unique(uid[1:][ch]))
        add("size_varies", "info", k, "tracks", len(ids), k)

    # speed
    sp = np.hypot(traj.vx, traj.vy)
    vmax = _max_speed(traj.kind, th)
    fast = sp > vmax
    add("speed_implausible", "warning", int(fast.sum()), "rows", n,
        len(np.unique(traj.uid[fast])), max_speed=dict(th.max_speed),
        max_observed=float(np.nanmax(sp)) if n else 0.0)  # fmt: skip

    # acceleration: observed columns and derived finite differences, reported separately
    obs = None
    if "ax" in traj.columns and "ay" in traj.columns:
        obs = np.hypot(traj.column("ax"), traj.column("ay"))
    elif "a_lon" in traj.columns:
        obs = np.abs(np.asarray(traj.column("a_lon"), dtype=float))
    counts: dict[str, int] = {}
    if obs is not None:
        counts["observed"] = int(np.count_nonzero(obs > th.max_accel))
    if n > 1 and step.size:
        dv = np.hypot(np.diff(traj.vx[o]), np.diff(traj.vy[o]))[same]
        with np.errstate(divide="ignore", invalid="ignore"):
            a_der = np.where(step > 0, dv / step, np.nan)
        counts["derived"] = int(np.count_nonzero(a_der > th.max_accel))
    add("accel_implausible", "warning", max(counts.values(), default=0), "rows", n,
        max_accel=th.max_accel, **counts)  # fmt: skip

    # stated speed vs. position-implied speed
    if n > 1 and ok_step.any():
        dx = np.hypot(np.diff(traj.x[o]), np.diff(traj.y[o]))[same][ok_step]
        implied = dx / step[ok_step]
        stated = (0.5 * (sp[o][1:] + sp[o][:-1]))[same][ok_step]
        diff = np.abs(implied - stated)
        mism = diff > th.speed_tol
        add("speed_position", "warning", int(mism.sum()), "steps", int(ok_step.sum()),
            len(np.unique(uid[1:][same][ok_step][mism])), speed_tol=th.speed_tol,
            **_q(diff))  # fmt: skip

    _, cnt = np.unique(traj.uid, return_counts=True)
    k = int(np.count_nonzero(cnt < th.min_track_rows))
    add("short_tracks", "info", k, "tracks", len(ids), k, min_track_rows=th.min_track_rows)

    # neighbour ids that name nobody present at that time stamp
    nb = [c for c in ("leader_id", "follower_id") if c in traj.columns]
    if nb and np.isfinite(dt):
        frame = np.round(traj.t / dt).astype(np.int64)
        span = int(frame.max() - frame.min() + 1) if n else 1
        key = np.sort(traj.uid.astype(np.int64) * span + (frame - frame.min()))
        per: dict[str, int] = {}
        total = 0
        for c in nb:
            ref = np.asarray(traj.column(c), dtype=np.int64)
            has = ref >= 0
            total += int(has.sum())
            q = ref[has] * span + (frame[has] - frame.min())
            pos = np.searchsorted(key, q)
            found = (pos < key.size) & (key[np.minimum(pos, key.size - 1)] == q)
            per[c] = int(np.count_nonzero(~found))
        add("dangling_neighbour", "warning", sum(per.values()), "rows", total, **per)

    return QualityReport(traj.source, n, len(ids), dt, dt_from, tuple(issues), th)


def check_many(
    items: Iterable[tuple[Mapping[str, Any], Trajectories]], thresholds: Thresholds | None = None
) -> list[dict[str, Any]]:
    """Check several data sets or recordings and return one long table of issues.

    Args:
        items: ``(labels, trajectories)`` pairs; the labels (for example ``{"dataset": "highD",
            "recording": "01"}``) are copied into every row. With the catalogue:
            ``(({"recording": r.recording_id}, tr) for r, tr in
            catalog.iter_trajectories("highD"))``.
        thresholds: Passed to :func:`check`.

    Returns:
        One dictionary per issue (plus one row with ``code = "none"`` for a clean input), with
        the labels, ``n_rows``, ``n_tracks``, ``code``, ``severity``, ``count``, ``unit``,
        ``total`` and ``fraction``. Aggregates only.
    """
    out = []
    for labels, tr in items:
        rep = check(tr, thresholds)
        base = {**labels, "n_rows": rep.n_rows, "n_tracks": rep.n_tracks, "dt": rep.dt}
        if not rep.issues:
            out.append({**base, "code": "none", "severity": "", "count": 0, "unit": "",
                        "total": rep.n_rows, "fraction": 0.0})  # fmt: skip
        for i in rep.issues:
            out.append({**base, "code": i.code, "severity": i.severity, "count": i.count,
                        "unit": i.unit, "total": i.total, "fraction": i.fraction})  # fmt: skip
    return out


def internal_consistency(t: FloatArray, position: FloatArray, speed: FloatArray,
                         acceleration: FloatArray | None = None) -> dict[str, float]:  # fmt: skip
    r"""Agreement of position, speed and acceleration of one track (read only).

    In the spirit of the internal-consistency analysis of Punzo, Borzacchiello and Ciuffo
    (2011): each quantity is compared with what the next-lower derivative implies.

    * ``speed_rmse`` / ``speed_max``: stated speed against the central difference of the
      positions (m/s);
    * ``position_drift_max`` / ``position_drift_final``: ``|x - x_0 - \int v\,dt|`` with the
      trapezoidal rule (m): the error a simulation driven by the stated speeds accumulates;
    * ``accel_rmse`` / ``speed_drift_max`` (only with ``acceleration``): stated acceleration
      against the central difference of the speeds (m/s^2), and ``|v - v_0 - \int a\,dt|``
      (m/s);
    * ``jerk_p99``: 99th percentile of ``|da/dt|`` (m/s^3) of the stated acceleration, or of the
      speed's second difference without one.

    Samples with a non-finite value are dropped first; fewer than 3 left gives NaN values.
    """
    t, x, v = (np.asarray(a, dtype=float) for a in (t, position, speed))
    a_in = None if acceleration is None else np.asarray(acceleration, dtype=float)
    ok = np.isfinite(t) & np.isfinite(x) & np.isfinite(v)
    if a_in is not None:
        ok &= np.isfinite(a_in)
    keys = ["speed_rmse", "speed_max", "position_drift_max", "position_drift_final", "jerk_p99"]
    if a_in is not None:
        keys += ["accel_rmse", "speed_drift_max"]
    if ok.sum() < 3:
        return dict.fromkeys(keys, float("nan"))
    t, x, v = t[ok], x[ok], v[ok]
    dv = v - np.gradient(x, t, edge_order=2)
    steps = np.diff(t)
    drift = np.abs(x - x[0] - np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * steps)])
    out = {"speed_rmse": float(np.sqrt(np.mean(dv * dv))), "speed_max": float(np.abs(dv).max()),
           "position_drift_max": float(drift.max()), "position_drift_final": float(drift[-1])}
    if a_in is not None:
        a = a_in[ok]
        da = a - np.gradient(v, t, edge_order=2)
        sd = np.abs(v - v[0] - np.r_[0.0, np.cumsum(0.5 * (a[1:] + a[:-1]) * steps)])
        out["accel_rmse"] = float(np.sqrt(np.mean(da * da)))
        out["speed_drift_max"] = float(sd.max())
        jerk = np.gradient(a, t, edge_order=2)
    else:
        jerk = np.gradient(np.gradient(v, t, edge_order=2), t, edge_order=2)
    out["jerk_p99"] = float(np.percentile(np.abs(jerk), 99))
    return {k: out[k] for k in keys}


def consistency(traj: Trajectories, min_rows: int = 10) -> dict[str, Any]:
    """:func:`internal_consistency` of every track, as aggregates only (no ids, no rows).

    Position along the path is the cumulative planar distance of ``(x, y)``; speed is
    ``hypot(vx, vy)``; acceleration is the ``a_lon`` column if present, else the projection of
    ``(ax, ay)`` on the velocity, else none. Tracks with fewer than ``min_rows`` rows are left
    out. Returns, for each metric, the quantiles ``p50``, ``p90``, ``p99`` and ``max`` over
    tracks, plus ``n_tracks`` and ``acceleration_from``.
    """
    o = np.lexsort((traj.t, traj.uid))
    uid = traj.uid[o]
    starts = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]]) if len(traj) else np.zeros(0, int)
    stops = np.r_[starts[1:], len(traj)]
    a_from = ("a_lon" if "a_lon" in traj.columns else
              "ax_ay" if "ax" in traj.columns and "ay" in traj.columns else "none")  # fmt: skip
    rows: list[dict[str, float]] = []
    for s0, s1 in zip(starts, stops, strict=True):
        idx = o[s0:s1]
        if idx.size < min_rows:
            continue
        x, y, vx, vy = traj.x[idx], traj.y[idx], traj.vx[idx], traj.vy[idx]
        path = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        sp = np.hypot(vx, vy)
        acc = None
        if a_from == "a_lon":
            acc = np.asarray(traj.columns["a_lon"], float)[idx]
        elif a_from == "ax_ay":
            ax, ay = traj.column("ax")[idx], traj.column("ay")[idx]
            with np.errstate(invalid="ignore", divide="ignore"):
                acc = np.where(sp > 0, (ax * vx + ay * vy) / sp, 0.0)
        rows.append(internal_consistency(traj.t[idx], path, sp, acc))
    out: dict[str, Any] = {"source": traj.source, "n_tracks": len(rows),
                           "acceleration_from": a_from, "min_rows": min_rows}  # fmt: skip
    for k in rows[0] if rows else []:
        vals = np.array([r[k] for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = ({q: float(np.percentile(vals, p)) for q, p in
                   (("p50", 50), ("p90", 90), ("p99", 99))} | {"max": float(vals.max())}
                  if vals.size else {})  # fmt: skip
    return out
