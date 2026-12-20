r"""Road coordinates: arc length ``s`` and signed offset ``d`` along a reference line.

A :class:`RoadCoordinates` is a polyline (a lane centre line, a carriageway axis, a Lanelet2
path) with the direction of travel from its first to its last point. A position ``p`` is
projected onto the nearest point of the polyline (the *foot*); then

* ``s`` = arc length of the foot from the first point, plus ``s0`` (m);
* ``d`` = signed distance from the foot, positive to the **driver's left** (m). In a
  right-handed frame (x east, y north) the left is the counter-clockwise side; in a
  left-handed frame (highD: y down) it is the clockwise side, so ``d`` keeps its meaning for
  the driver (``handedness``);
* ``v_s``, ``v_d``: the velocity components along and across the segment of the foot. On a
  polyline each segment is straight, so ``v_s = ds/dt`` exactly inside a segment (a curved road
  is represented by its polyline; the error is that of the polyline, not of the projection).

The first and last segments are extended beyond the ends, so positions just upstream or
downstream get ``s < s0`` or ``s > s0 + length`` (``inside`` says which rows project onto the
line itself). Rows farther than ``max_offset`` from the line get ``NaN``. Projection is per row
onto the nearest segment: a reference line that comes back close to itself (a loop) is ambiguous
where its parts are closer than the offsets of the vehicles, and should be split.

For a straight frame (highD, NGSIM local coordinates) :meth:`RoadCoordinates.from_axis` gives
``s = p . u`` and ``d`` the left offset from the axis through the origin, the same values as
:class:`trajflow.behavior.lane_change.LaneTopology` uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["RoadCoordinates"]

FloatArray = NDArray[np.float64]
_CHUNK = 20000


def _hand(handedness: str) -> float:
    if handedness not in ("right", "left"):
        raise ValueError(f"handedness must be 'right' or 'left', got {handedness!r}")
    return 1.0 if handedness == "right" else -1.0


@dataclass(frozen=True, eq=False)
class RoadCoordinates:
    """Reference polyline with travel from the first to the last point (module docstring).

    Attributes:
        points: Vertices ``(k, 2)`` in the trajectory frame (m), ``k >= 2``, no repeated
            consecutive points.
        s0: Arc length assigned to the first point (m).
        handedness: ``"right"`` or ``"left"``: handedness of the frame.
        source: Where the line comes from.
    """

    points: FloatArray
    s0: float = 0.0
    handedness: str = "right"
    source: str = ""
    _cum: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the polyline and store the cumulative arc length."""
        p = np.asarray(self.points, float)
        if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 2:
            raise ValueError(f"points must have shape (k >= 2, 2), got {p.shape}")
        seg = np.hypot(*np.diff(p, axis=0).T)
        if not np.all(seg > 0):
            raise ValueError("repeated consecutive points in the reference line")
        _hand(self.handedness)
        object.__setattr__(self, "points", p)
        object.__setattr__(self, "_cum", np.concatenate([[0.0], np.cumsum(seg)]))

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_polyline(cls, points: ArrayLike, s0: float = 0.0, handedness: str = "right",
                      source: str = "polyline") -> RoadCoordinates:  # fmt: skip
        """Reference line through ``points`` (consecutive duplicates are dropped)."""
        p = np.asarray(points, float)
        if p.ndim == 2 and p.shape[0] > 1:
            keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 0]
            p = p[keep]
        return cls(p, float(s0), handedness, source)

    @classmethod
    def from_axis(cls, direction: Sequence[float], origin: Sequence[float] = (0.0, 0.0),
                  extent: tuple[float, float] = (0.0, 1.0), handedness: str = "right",
                  source: str = "straight axis") -> RoadCoordinates:  # fmt: skip
        """Straight line through ``origin`` along ``direction``.

        ``s`` is measured from the foot of the frame origin, so with ``origin = (0, 0)``
        ``s = p . u``; ``extent`` only sets the drawn part (projection extends beyond it).
        """
        u = np.asarray(direction, float)
        u = u / np.hypot(*u)
        o = np.asarray(origin, float)
        base = o - float(o @ u) * u  # foot of the frame origin
        lo, hi = float(extent[0]), float(extent[1])
        if not hi > lo:
            raise ValueError("extent must be increasing")
        return cls(np.vstack([base + lo * u, base + hi * u]), lo, handedness, source)

    @classmethod
    def from_lanelets(cls, lmap: Any, ids: Sequence[int], n: int = 50, s0: float = 0.0,
                      handedness: str = "right",
                      check: bool = True) -> RoadCoordinates:  # fmt: skip
        """Centre line of a sequence of lanelets of a :class:`trajflow.maps.LaneletMap`.

        Args:
            lmap: The map.
            ids: Lanelet ids in the direction of travel.
            n: Points per lanelet centre line.
            s0: Arc length of the start.
            handedness: Of the map frame (LevelX maps: ``"right"``).
            check: Require each lanelet to be a successor of the previous one.

        Raises:
            ValueError: An unknown lanelet or (``check``) a break in the topology.
        """
        ids = [int(i) for i in ids]
        for i in ids:
            if i not in lmap.lanelets:
                raise ValueError(f"lanelet {i} is not in the map")
        if check:
            for a, b in zip(ids[:-1], ids[1:], strict=True):
                if b not in lmap.successors(a):
                    raise ValueError(f"lanelet {b} does not follow {a} in the map topology")
        parts = [lmap.lanelets[i].centerline(n) for i in ids]
        p = np.vstack([parts[0]] + [q[1:] for q in parts[1:]])
        return cls.from_polyline(p, s0, handedness, f"lanelets {ids}")

    # ------------------------------------------------------------------ properties
    @property
    def length(self) -> float:
        """Arc length of the polyline (m)."""
        return float(self._cum[-1])

    def describe(self) -> dict[str, Any]:
        """Settings as JSON-serialisable values."""
        return {"n_points": int(self.points.shape[0]), "length": self.length, "s0": self.s0,
                "handedness": self.handedness, "source": self.source}  # fmt: skip

    # ------------------------------------------------------------------ geometry
    def _seg(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        p = self.points
        e = np.diff(p, axis=0)
        ln = np.hypot(*e.T)
        return p[:-1], e / ln[:, None], ln

    def project(self, x: ArrayLike, y: ArrayLike,
                max_offset: float | None = None) -> dict[str, NDArray[Any]]:  # fmt: skip
        """Road coordinates of positions.

        Returns:
            ``{"s", "d", "segment", "inside"}``: arc length (m), left offset (m), segment index
            of the foot, and whether the foot lies on the polyline itself (not on an extension).
            Rows farther than ``max_offset`` get ``NaN``, segment ``-1``, inside ``False``.
        """
        px, py = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        p0, tu, ln = self._seg()
        m = ln.size
        hand = _hand(self.handedness)
        n = px.size
        s_out = np.full(n, np.nan)
        d_out = np.full(n, np.nan)
        seg_out = np.full(n, -1, np.int64)
        ins = np.zeros(n, bool)
        lo = np.zeros(m)
        hi = ln.copy()
        lo[0], hi[-1] = -np.inf, np.inf
        for a in range(0, n, _CHUNK):
            bx, by = px[a : a + _CHUNK, None], py[a : a + _CHUNK, None]
            wx, wy = bx - p0[None, :, 0], by - p0[None, :, 1]
            along = wx * tu[None, :, 0] + wy * tu[None, :, 1]
            c = np.clip(along, lo[None, :], hi[None, :])
            fx = wx - c * tu[None, :, 0]
            fy = wy - c * tu[None, :, 1]
            dist = np.hypot(fx, fy)
            with np.errstate(invalid="ignore"):
                j = np.argmin(np.where(np.isnan(dist), np.inf, dist), axis=1)
            r = np.arange(j.size)
            cj = c[r, j]
            cross = tu[j, 0] * wy[r, j] - tu[j, 1] * wx[r, j]
            s_out[a : a + j.size] = self.s0 + self._cum[j] + cj
            d_out[a : a + j.size] = hand * cross
            seg_out[a : a + j.size] = j
            ins[a : a + j.size] = (cj >= 0) & (cj <= ln[j])
        bad = ~np.isfinite(px) | ~np.isfinite(py)
        if max_offset is not None:
            bad |= ~(np.abs(d_out) <= max_offset)
        s_out[bad], d_out[bad], seg_out[bad], ins[bad] = np.nan, np.nan, -1, False
        return {"s": s_out, "d": d_out, "segment": seg_out, "inside": ins}

    def to_xy(self, s: ArrayLike, d: ArrayLike = 0.0) -> FloatArray:
        """Positions ``(n, 2)`` of road coordinates (extensions beyond the ends included)."""
        sa = np.atleast_1d(np.asarray(s, float)) - self.s0
        da = np.broadcast_to(np.asarray(d, float), sa.shape)
        p0, tu, _ = self._seg()
        j = np.clip(np.searchsorted(self._cum, sa, side="right") - 1, 0, tu.shape[0] - 1)
        c = sa - self._cum[j]
        hand = _hand(self.handedness)
        nx, ny = -tu[j, 1] * hand, tu[j, 0] * hand
        return np.column_stack([p0[j, 0] + c * tu[j, 0] + da * nx,
                                p0[j, 1] + c * tu[j, 1] + da * ny])  # fmt: skip

    def tangent(self, s: ArrayLike) -> FloatArray:
        """Unit travel direction ``(n, 2)`` of the segment at arc length ``s``."""
        sa = np.atleast_1d(np.asarray(s, float)) - self.s0
        _, tu, _ = self._seg()
        j = np.clip(np.searchsorted(self._cum, sa, side="right") - 1, 0, tu.shape[0] - 1)
        out: FloatArray = tu[j]
        return out

    def annotate(self, traj: Any, prefix: str = "", max_offset: float | None = None) -> Any:
        """Copy of ``traj`` with extra columns ``s``, ``d``, ``v_s``, ``v_d`` (with ``prefix``).

        ``v_s``/``v_d`` are the velocity components along and to the left across the segment of
        each row's foot. The columns are recorded in ``meta["columns"]`` as derived.
        """
        from trajflow.trajectories import Trajectories

        pr = self.project(traj.x, traj.y, max_offset)
        _, tu, _ = self._seg()
        j = np.where(pr["segment"] >= 0, pr["segment"], 0)
        hand = _hand(self.handedness)
        vs = traj.vx * tu[j, 0] + traj.vy * tu[j, 1]
        vd = hand * (tu[j, 0] * traj.vy - tu[j, 1] * traj.vx)
        miss = pr["segment"] < 0
        vs[miss], vd[miss] = np.nan, np.nan
        cols = dict(traj.columns)
        new = {f"{prefix}s": pr["s"], f"{prefix}d": pr["d"], f"{prefix}v_s": vs,
               f"{prefix}v_d": vd}  # fmt: skip
        cols.update(new)
        meta = dict(traj.meta)
        old = meta.get("columns")
        desc: dict[str, Any] = dict(old) if isinstance(old, dict) else {}
        what = {"s": "arc length along", "d": "left offset from", "v_s": "velocity along",
                "v_d": "velocity left across"}  # fmt: skip
        for k in new:
            desc[k] = f"derived: {what[k[len(prefix):]]} {self.source} (trajflow.context)"
        meta["columns"] = desc
        rc = meta.get("road_coordinates")
        meta["road_coordinates"] = {**(rc if isinstance(rc, dict) else {}),
                                    prefix or "_": self.describe()}  # fmt: skip
        fields = {f: getattr(traj, f) for f in ("t", "uid", "x", "y", "heading", "vx", "vy",
                                                 "length", "width", "kind")}  # fmt: skip
        return Trajectories(**fields, source=traj.source, meta=meta, columns=cols)
