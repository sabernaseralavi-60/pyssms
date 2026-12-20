r"""Lane sets: one interface over coded lanes (highD, NGSIM) and Lanelet2 lanes.

A :class:`LaneSet` holds, per lane, a centre line as :class:`.RoadCoordinates`, the lanes of
each direction from the driver's left to right, a kind per lane and where along its centre line
the lane exists. It is built from

* a :class:`trajflow.behavior.lane_change.LaneTopology` (straight sections: each lane's centre is
  the travel axis of its direction shifted to the lane's lateral position; ``s`` is the same as
  the topology's), or
* sequences of Lanelet2 lanelets per lane (curved roads; the order of the lanes across the road
  is given by the caller, since Lanelet2 maps do not always carry left/right neighbours).

:meth:`LaneSet.assign` gives each row the lane whose centre line is nearest, among the lanes
the row travels along (non-negative ``v_s`` or standing still) and that exist at its ``s``; rows
farther than ``max_offset`` from every centre get ``-1``. The rule is recorded with the result.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.context.coordinates import RoadCoordinates

__all__ = ["LaneSet"]


@dataclass(frozen=True, eq=False)
class LaneSet:
    """Lanes with centre lines, order, kinds and extents (see the module docstring).

    Attributes:
        centre: Centre line per lane id.
        order: Lane ids per direction, from the driver's left to right.
        kind: ``"main"``, ``"auxiliary"``, ... per lane.
        extent: ``(s_lo, s_hi)`` per lane, in its own centre-line ``s``.
        source: Where the lanes come from.
        excluded: Lanes known but left out, with the reason.
    """

    centre: dict[int, RoadCoordinates]
    order: dict[int, tuple[int, ...]]
    kind: dict[int, str] = field(default_factory=dict)
    extent: dict[int, tuple[float, float]] = field(default_factory=dict)
    source: str = ""
    excluded: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that every ordered lane has a centre line."""
        for d, lanes in self.order.items():
            for k in lanes:
                if k not in self.centre:
                    raise ValueError(f"direction {d}: lane {k} has no centre line")

    @property
    def lanes(self) -> tuple[int, ...]:
        """All lane ids, by direction and from left to right."""
        return tuple(k for d in sorted(self.order) for k in self.order[d])

    def direction(self, lane: int) -> int | None:
        """Direction of ``lane`` (``None`` if unknown)."""
        for d, lanes in self.order.items():
            if lane in lanes:
                return d
        return None

    def adjacent(self, lane: int, side: str) -> int | None:
        """Lane next to ``lane`` on the driver's ``side`` (``"left"`` or ``"right"``)."""
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        d = self.direction(lane)
        if d is None:
            return None
        lanes = self.order[d]
        i = lanes.index(lane) + (-1 if side == "left" else 1)
        return lanes[i] if 0 <= i < len(lanes) else None

    def exists(self, lane: int, s: Any) -> Any:
        """Whether ``lane`` exists at its centre-line arc length(s) ``s``."""
        lo, hi = self.extent.get(lane, (-math.inf, math.inf))
        sa = np.asarray(s, float)
        return (sa >= lo) & (sa <= hi)

    def describe(self) -> dict[str, Any]:
        """Everything as JSON-serialisable values."""
        return {
            "order": {str(d): list(v) for d, v in self.order.items()},
            "kind": {str(k): v for k, v in self.kind.items()},
            "extent": {str(k): list(v) for k, v in self.extent.items()},
            "centre": {str(k): c.describe() for k, c in self.centre.items()},
            "excluded": {str(k): v for k, v in self.excluded.items()},
            "source": self.source,
        }

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_topology(cls, topology: Any) -> LaneSet:
        """Lanes of a :class:`trajflow.behavior.lane_change.LaneTopology` (straight sections).

        Raises:
            ValueError: The topology has no lane centres (made before ``centre`` existed).
        """
        hand = 1.0 if topology.handedness == "right" else -1.0
        centre: dict[int, RoadCoordinates] = {}
        for d, lanes in topology.order.items():
            ux, uy = topology.axis[d]
            nx, ny = -uy * hand, ux * hand  # driver's left in frame coordinates
            lo, hi = topology.section[d]
            for k in lanes:
                if k not in topology.centre:
                    raise ValueError(f"lane {k}: the topology has no lane centre")
                c = topology.centre[k]
                label = f"lane {k} centre ({topology.source})"
                centre[k] = RoadCoordinates.from_axis((ux, uy), (c * nx, c * ny), (lo, hi),
                                                      topology.handedness, label)  # fmt: skip
        return cls(centre, dict(topology.order), dict(topology.kind), dict(topology.extent),
                   topology.source, dict(topology.excluded))  # fmt: skip

    @classmethod
    def from_lanelets(cls, lmap: Any, lanes: Mapping[int, Sequence[int]],
                      order: Mapping[int, Sequence[int]], kinds: Mapping[int, str] | None = None,
                      n: int = 50, handedness: str = "right", check: bool = True,
                      source: str = "Lanelet2 map") -> LaneSet:  # fmt: skip
        """Lanes from lanelet sequences of a :class:`trajflow.maps.LaneletMap`.

        Args:
            lmap: The map.
            lanes: Lanelet ids in the direction of travel, per lane id.
            order: Lane ids per direction, from the driver's left to right.
            kinds: Lane kinds other than ``"main"``.
            n: Centre-line points per lanelet.
            handedness: Of the map frame.
            check: Require consecutive lanelets to be successors in the map topology.
            source: Provenance.
        """
        centre = {int(k): RoadCoordinates.from_lanelets(lmap, ids, n, 0.0, handedness, check)
                  for k, ids in lanes.items()}  # fmt: skip
        kind = {k: (kinds or {}).get(k, "main") for k in centre}
        extent = {k: (0.0, c.length) for k, c in centre.items()}
        return cls(centre, {int(d): tuple(int(k) for k in v) for d, v in order.items()}, kind,
                   extent, source)  # fmt: skip

    # ------------------------------------------------------------------ assignment
    def assign(self, traj: Any, max_offset: float | None = None,
               min_speed: float = 0.5) -> dict[str, NDArray[Any]]:  # fmt: skip
        """Lane of each row (nearest centre line; see the module docstring).

        Args:
            traj: Trajectories.
            max_offset: Largest distance to a centre line (m); ``None``: no limit.
            min_speed: Below this speed (m/s) a row counts as standing (any direction).

        Returns:
            ``{"lane", "s", "d"}``: lane id (``-1``: none), and the row's ``s`` and ``d`` on that
            lane's centre line.
        """
        n = len(traj)
        best = np.full(n, np.inf)
        lane = np.full(n, -1, np.int64)
        s_out = np.full(n, np.nan)
        d_out = np.full(n, np.nan)
        speed = np.hypot(traj.vx, traj.vy)
        for k in self.lanes:
            c = self.centre[k]
            pr = c.project(traj.x, traj.y, max_offset)
            seg = np.where(pr["segment"] >= 0, pr["segment"], 0)
            tu = c.tangent(c.s0 + c._cum[seg])
            vs = traj.vx * tu[:, 0] + traj.vy * tu[:, 1]
            along = (vs >= 0) | (speed < min_speed)
            ok = np.isfinite(pr["d"]) & self.exists(k, pr["s"]) & along
            dist = np.where(ok, np.abs(pr["d"]), np.inf)
            better = dist < best
            best[better] = dist[better]
            lane[better] = k
            s_out[better], d_out[better] = pr["s"][better], pr["d"][better]
        return {"lane": lane, "s": s_out, "d": d_out}
