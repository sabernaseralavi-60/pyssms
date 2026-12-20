r"""Lanelet2 road maps in the local coordinates of a recording (Master Prompt 9.4).

LevelX data sets ship Lanelet2 maps (OSM XML, nodes in WGS84 latitude/longitude). This module
reads them without the Lanelet2 library and puts them in the local frame of the trajectories:
UTM (WGS84, northern hemisphere) minus the recording's ``xUtmOrigin``/``yUtmOrigin``.

* :func:`utm_from_latlon`: transverse Mercator by the Krueger series to order ``n**6``
  (Karney, 2011), accurate to well below a millimetre inside a zone;
* :func:`read_lanelet2` gives a :class:`LaneletMap`: nodes, ways, :class:`Lanelet` objects
  (left and right bounds oriented in the direction of travel, centre line), regulatory
  elements, and the topology (successor: the end nodes of both bounds are the start nodes of
  the other lanelet, by id or within ``tol`` m) and the neighbours (:meth:`LaneletMap.neighbours`:
  same-direction lanelets that share a bound, with the bound's markings);
* :func:`lane_drops` finds lanes that end (acceleration lanes of on-ramps, lane drops) with the
  section where their markings allow a change into the neighbouring target lane
  (:class:`LaneDrop`);
* :func:`levelx_map_path` finds the map of a LevelX recording's location;
* :func:`register` checks the map against the trajectories and estimates a translation.

Registration: :func:`register` checks the projected map against the trajectories and estimates
a translation from the data (direction-aware trimmed iterative closest point of moving
vehicles to the centre lines of road lanelets); it records the offset with the distances before
and after, and nothing is shifted silently. On rounD and inD the offsets found are below
0.6 m (median distance to the matched centre line 0.4 to 0.7 m). A purely positional match
is misleading: parked vehicles and the lane of the opposite direction pull it metres off.

Orientation of a lanelet (recorded in ``Lanelet.reversed``): the right bound is aligned with
the left one (reversed when its far end is closer to the left bound's start), and both are
reversed when the right bound lies to the left of the left bound, so that travel runs from the
first to the last point with the left bound on the left.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.summary import Describable

__all__ = [
    "LaneDrop",
    "Lanelet",
    "LaneletMap",
    "crossable",
    "cross_section",
    "lane_drops",
    "levelx_map_path",
    "read_lanelet2",
    "recording_map",
    "register",
    "repair_topology",
    "utm_from_latlon",
    "utm_zone",
]

_A, _F, _K0 = 6378137.0, 1 / 298.257223563, 0.9996


def utm_zone(lon: float) -> int:
    """UTM zone number of a longitude (standard 6 degree zones, no Norway/Svalbard rules)."""
    return int(math.floor((float(lon) + 180.0) / 6.0)) % 60 + 1


def utm_from_latlon(lat: ArrayLike, lon: ArrayLike, zone: int | None = None
                    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:  # fmt: skip
    """WGS84 latitude/longitude (degrees) to UTM easting/northing (m), northern hemisphere.

    Args:
        lat: Latitudes.
        lon: Longitudes.
        zone: UTM zone (default: the zone of the first longitude).

    Returns:
        ``(easting, northing)``.
    """
    la, lo = np.radians(np.asarray(lat, float)), np.asarray(lon, float)
    z = utm_zone(float(np.ravel(lo)[0])) if zone is None else int(zone)
    dl = np.radians(lo - (6.0 * z - 183.0))
    n = _F / (2 - _F)
    big_a = _A / (1 + n) * (1 + n**2 / 4 + n**4 / 64 + n**6 / 256)
    al = (
        n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16 + 41 * n**4 / 180 - 127 * n**5 / 288
        + 7891 * n**6 / 37800,
        13 * n**2 / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440 + 281 * n**5 / 630
        - 1983433 * n**6 / 1935360,
        61 * n**3 / 240 - 103 * n**4 / 140 + 15061 * n**5 / 26880 + 167603 * n**6 / 181440,
        49561 * n**4 / 161280 - 179 * n**5 / 168 + 6601661 * n**6 / 7257600,
        34729 * n**5 / 80640 - 3418889 * n**6 / 1995840,
        212378941 * n**6 / 319334400,
    )  # fmt: skip
    c = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(la)) - c * np.arctanh(c * np.sin(la)))
    xi = np.arctan2(t, np.cos(dl))
    eta = np.arctanh(np.sin(dl) / np.sqrt(1 + t**2))
    e, nn = eta.copy(), xi.copy()
    for j, a in enumerate(al, start=1):
        e += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        nn += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    return 500000.0 + _K0 * big_a * e, _K0 * big_a * nn


def _arclength(p: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def _at_fraction(p: NDArray[np.float64], f: ArrayLike) -> NDArray[np.float64]:
    s = _arclength(p)
    q = np.asarray(f, float) * s[-1]
    return np.column_stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])])


@dataclass(frozen=True, eq=False)
class Lanelet(Describable):
    """One lanelet, oriented in the direction of travel.

    Attributes:
        id: Relation id.
        left: Left bound ``(k, 2)`` (local m).
        right: Right bound ``(m, 2)``.
        left_nodes: Node ids of the left bound (in the orientation used).
        right_nodes: Node ids of the right bound.
        tags: OSM tags (``subtype``, ``one_way``, ...).
        reversed: Whether the bounds were reversed with respect to the file.
    """

    id: int
    left: NDArray[np.float64]
    right: NDArray[np.float64]
    left_nodes: tuple[int, ...]
    right_nodes: tuple[int, ...]
    tags: dict[str, str] = field(default_factory=dict)
    reversed: bool = False

    @property
    def subtype(self) -> str:
        """``subtype`` tag (``road``, ``walkway``, ...)."""
        return self.tags.get("subtype", "")

    def centerline(self, n: int = 50) -> NDArray[np.float64]:
        """``n`` points midway between the bounds at equal arc-length fractions."""
        f = np.linspace(0.0, 1.0, n)
        return 0.5 * (_at_fraction(self.left, f) + _at_fraction(self.right, f))

    @property
    def length(self) -> float:
        """Length of the centre line (m)."""
        return float(_arclength(self.centerline())[-1])

    def polygon(self) -> NDArray[np.float64]:
        """Closed outline: left bound, then the right bound backwards."""
        return np.vstack([self.left, self.right[::-1]])

    def contains(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
        """Whether points lie inside the outline (even-odd rule)."""
        px, py = np.asarray(x, float), np.asarray(y, float)
        poly = self.polygon()
        inside = np.zeros(px.shape, bool)
        for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            cond = (y0 > py) != (y1 > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            inside ^= cond & (px < xc)
        return inside


def cross_section(ll: Lanelet, s: float) -> NDArray[np.float64]:
    """Segment ``[[left], [right]]`` across a lanelet at arc length ``s`` (m) of its centre line
    (clipped to the lanelet; negative ``s`` counts from the end). Travel along the lanelet
    crosses it with ``direction=+1`` (``right - left`` points to the right of the motion) in
    :func:`trajflow.behavior.gap_acceptance.crossing_times`).
    """  # noqa: D205
    length = ll.length
    s = length + s if s < 0 else s
    f = min(max(s / length if length > 0 else 0.0, 0.0), 1.0)
    return np.vstack([_at_fraction(ll.left, [f])[0], _at_fraction(ll.right, [f])[0]])


@dataclass(frozen=True, eq=False)
class LaneletMap:
    """A Lanelet2 map in local coordinates.

    Attributes:
        nodes: ``{id: (x, y)}``.
        ways: ``{id: {"nodes": [...], "tags": {...}}}``.
        lanelets: ``{id: Lanelet}``.
        regulatory: Regulatory elements: ``{"id", "tags", "members": {role: [ref, ...]}}``.
        settings: File, origin, zone, topology tolerance.
    """

    nodes: dict[int, tuple[float, float]]
    ways: dict[int, dict[str, Any]]
    lanelets: dict[int, Lanelet]
    regulatory: list[dict[str, Any]]
    settings: dict[str, Any] = field(default_factory=dict)

    def way_xy(self, way: int) -> NDArray[np.float64]:
        """Points of a way ``(k, 2)``."""
        return np.array([self.nodes[n] for n in self.ways[way]["nodes"]], float)

    def successors(self, lid: int) -> list[int]:
        """Lanelets that continue ``lid`` (start where it ends)."""
        return self._topology()[0].get(lid, [])

    def predecessors(self, lid: int) -> list[int]:
        """Lanelets that ``lid`` continues."""
        return self._topology()[1].get(lid, [])

    def _topology(self) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        cache = self.settings.setdefault("_topology", {})
        if "succ" not in cache:
            tol = float(self.settings.get("tol", 0.05))
            ids = list(self.lanelets)
            start = np.array([[*self.lanelets[i].left[0], *self.lanelets[i].right[0]]
                              for i in ids])  # fmt: skip
            stop = np.array([[*self.lanelets[i].left[-1], *self.lanelets[i].right[-1]]
                             for i in ids])  # fmt: skip
            succ: dict[int, list[int]] = {}
            pred: dict[int, list[int]] = {}
            for a, i in enumerate(ids):
                d = np.maximum(np.hypot(*(start[:, :2] - stop[a, :2]).T),
                               np.hypot(*(start[:, 2:] - stop[a, 2:]).T))  # fmt: skip
                for b in np.flatnonzero(d <= tol):
                    j = ids[b]
                    if j != i:
                        succ.setdefault(i, []).append(j)
                        pred.setdefault(j, []).append(i)
            for i, j in self.settings.get("extra_links", []):
                if i in self.lanelets and j in self.lanelets and j not in succ.get(i, []):
                    succ.setdefault(i, []).append(j)
                    pred.setdefault(j, []).append(i)
            cache["succ"], cache["pred"] = succ, pred
        return cache["succ"], cache["pred"]

    def neighbours(self, lid: int, side: str) -> list[int]:
        """Same-direction lanelets on the ``side`` (``"left"`` or ``"right"``) of ``lid``: their
        opposite bound coincides with this side's bound at two or more points (within ``tol``),
        in the same order. Lanelets of the opposite direction (sharing the same side's bound)
        are not neighbours.
        """  # noqa: D205
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        out: list[int] = self._adjacency()[side].get(lid, [])
        return out

    def bound_tags(self, lid: int, side: str) -> dict[str, str]:
        """Tags of the way that forms the ``side`` bound of ``lid`` (``{}`` when the map has no
        such way, as in maps built in code).
        """  # noqa: D205
        ll = self.lanelets[lid]
        nodes = ll.left_nodes if side == "left" else ll.right_nodes
        w = self._adjacency()["ways"].get(nodes)
        return dict(self.ways[w]["tags"]) if w is not None else {}

    def _adjacency(self) -> dict[str, Any]:
        cache = self.settings.setdefault("_topology", {})
        if "adjacency" not in cache:
            from scipy.spatial import cKDTree

            tol = float(self.settings.get("tol", 0.05))
            ids = list(self.lanelets)
            pts: list[NDArray[np.float64]] = []
            own: list[int] = []
            idx: list[int] = []
            for i in ids:
                r = self.lanelets[i].right
                pts.append(r)
                own.extend([i] * len(r))
                idx.extend(range(len(r)))
            tree = cKDTree(np.vstack(pts) if pts else np.zeros((1, 2)))
            own_a, idx_a = np.asarray(own), np.asarray(idx)
            left: dict[int, list[int]] = {}
            right: dict[int, list[int]] = {}
            for i in ids:
                hits: dict[int, list[tuple[int, int]]] = {}
                for k, q in enumerate(tree.query_ball_point(self.lanelets[i].left, tol)):
                    for h in q:
                        j = int(own_a[h])
                        if j != i:
                            hits.setdefault(j, []).append((k, int(idx_a[h])))
                for j, m in sorted(hits.items()):
                    m.sort()
                    a = np.array([b for _, b in m])
                    if len({k for k, _ in m}) >= 2 and np.all(np.diff(a) >= 0) and a[-1] > a[0]:
                        left.setdefault(i, []).append(j)
                        right.setdefault(j, []).append(i)
            ways: dict[tuple[int, ...], int] = {}
            for w, d in self.ways.items():
                nd = tuple(d.get("nodes", ()))
                ways.setdefault(nd, w)
                ways.setdefault(nd[::-1], w)
            cache["adjacency"] = {"left": left, "right": right, "ways": ways}
        out: dict[str, Any] = cache["adjacency"]
        return out

    def reachable(self, start: Sequence[int], forward: bool = True,
                  max_length: float = math.inf) -> dict[int, float]:  # fmt: skip
        """Lanelets reachable from ``start`` by successors (or predecessors), with the length
        travelled before entering each (0 for the start lanelets), up to ``max_length`` m.
        """  # noqa: D205
        nxt = self.successors if forward else self.predecessors
        best = {int(s): 0.0 for s in start}
        todo = list(best)
        while todo:
            i = todo.pop()
            d = best[i] + self.lanelets[i].length
            if d > max_length:
                continue
            for j in nxt(i):
                if d < best.get(j, math.inf):
                    best[j] = d
                    todo.append(j)
        return best

    def translated(self, dx: float, dy: float) -> LaneletMap:
        """The map moved by ``(dx, dy)`` m (recorded in ``settings["translation"]``)."""
        sh = np.array([dx, dy], float)
        nodes = {k: (v[0] + dx, v[1] + dy) for k, v in self.nodes.items()}
        lls = {k: Lanelet(v.id, v.left + sh, v.right + sh, v.left_nodes, v.right_nodes, v.tags,
                          v.reversed) for k, v in self.lanelets.items()}  # fmt: skip
        st = {k: v for k, v in self.settings.items() if not k.startswith("_")}
        t0 = st.get("translation", [0.0, 0.0])
        st["translation"] = [float(t0[0] + dx), float(t0[1] + dy)]
        return LaneletMap(nodes, self.ways, lls, self.regulatory, st)

    def describe(self) -> dict[str, Any]:
        """Counts of lanelets by subtype and of regulatory elements by subtype."""
        sub: dict[str, int] = {}
        for ll in self.lanelets.values():
            sub[ll.subtype] = sub.get(ll.subtype, 0) + 1
        reg: dict[str, int] = {}
        for r in self.regulatory:
            k = r["tags"].get("subtype", "")
            reg[k] = reg.get(k, 0) + 1
        return {
            "n_nodes": len(self.nodes),
            "lanelets": sub,
            "regulatory": reg,
            "settings": {k: v for k, v in self.settings.items() if not k.startswith("_")},
        }


def _orient(left: NDArray[np.float64], right: NDArray[np.float64], ln: list[int],
            rn: list[int]) -> tuple[Any, Any, list[int], list[int], bool]:  # fmt: skip
    if np.hypot(*(right[-1] - left[0])) < np.hypot(*(right[0] - left[0])):
        right, rn = right[::-1], rn[::-1]
    d = left[-1] - left[0] + right[-1] - right[0]
    m = right.mean(axis=0) - left.mean(axis=0)
    if d[0] * m[1] - d[1] * m[0] > 0:  # right bound on the left: travel the other way
        return left[::-1], right[::-1], ln[::-1], rn[::-1], True
    return left, right, ln, rn, False


def read_lanelet2(path: str | Path, origin: tuple[float, float] = (0.0, 0.0),
                  zone: int | None = None, tol: float = 0.05) -> LaneletMap:  # fmt: skip
    """Read a Lanelet2 OSM file into local coordinates.

    Args:
        path: The ``.osm`` file.
        origin: UTM ``(x, y)`` subtracted from the projected nodes (a LevelX recording's
            ``xUtmOrigin``, ``yUtmOrigin``).
        zone: UTM zone (default: from the first node).
        tol: Distance (m) within which bound ends count as connected when they are not the
            same node.

    Returns:
        :class:`LaneletMap`.
    """
    root = ET.parse(path).getroot()
    ids, lat, lon = [], [], []
    for nd in root.iter("node"):
        ids.append(int(nd.get("id", "0")))
        lat.append(float(nd.get("lat", "nan")))
        lon.append(float(nd.get("lon", "nan")))
    z = utm_zone(lon[0]) if zone is None else zone
    e, n = utm_from_latlon(lat, lon, z)
    nodes = {i: (float(a - origin[0]), float(b - origin[1]))
             for i, a, b in zip(ids, e, n, strict=True)}  # fmt: skip

    def tags(el: ET.Element) -> dict[str, str]:
        return {t.get("k", ""): t.get("v", "") for t in el.findall("tag")}

    ways: dict[int, dict[str, Any]] = {}
    for w in root.iter("way"):
        ways[int(w.get("id", "0"))] = {
            "nodes": [int(r.get("ref", "0")) for r in w.findall("nd")],
            "tags": tags(w),
        }
    lanelets: dict[int, Lanelet] = {}
    regulatory: list[dict[str, Any]] = []
    for rel in root.iter("relation"):
        tg, rid = tags(rel), int(rel.get("id", "0"))
        mem: dict[str, list[int]] = {}
        for m in rel.findall("member"):
            mem.setdefault(m.get("role", ""), []).append(int(m.get("ref", "0")))
        if tg.get("type") == "lanelet" and mem.get("left") and mem.get("right"):
            ln: list[int] = list(ways[mem["left"][0]]["nodes"])
            rn: list[int] = list(ways[mem["right"][0]]["nodes"])
            L = np.array([nodes[k] for k in ln], dtype=np.float64)
            R = np.array([nodes[k] for k in rn], dtype=np.float64)
            L, R, ln, rn, rev = _orient(L, R, ln, rn)
            lanelets[rid] = Lanelet(rid, L, R, tuple(ln), tuple(rn), tg, rev)
        elif tg.get("type") == "regulatory_element":
            regulatory.append({"id": rid, "tags": tg, "members": mem})
    return LaneletMap(
        nodes,
        ways,
        lanelets,
        regulatory,
        {
            "file": Path(path).name,
            "origin": [float(origin[0]), float(origin[1])],
            "utm_zone": z,
            "tol": tol,
            "projection": "UTM WGS84 north (Krueger n^6)",
        },
    )


def levelx_map_path(recording: Any) -> Path:
    """The Lanelet2 file of a LevelX recording's location (``maps/lanelet*/<loc>_*/*.osm``).

    Raises:
        FileNotFoundError: No map for the location.
        ValueError: Several maps (for instance inD location 1, with and without construction);
            give the path to :func:`read_lanelet2` yourself.
    """
    folder = Path(recording.tracks).parent.parent / "maps"
    loc = int(float(recording.location))
    found = sorted(p for p in folder.glob("lanelet*/*/*.osm")
                   if p.parent.name.split("_", 1)[0].isdigit()
                   and int(p.parent.name.split("_", 1)[0]) == loc)  # fmt: skip
    if not found:
        raise FileNotFoundError(f"no Lanelet2 map for location {loc} under {folder}")
    if len(found) > 1:
        raise ValueError(f"several maps for location {loc}: {[p.name for p in found]}")
    return found[0]


def recording_map(recording: Any, path: str | Path | None = None, **kwargs: Any) -> LaneletMap:
    """The Lanelet2 map of a LevelX recording in its local frame (origin and zone from its
    metadata: ``xUtmOrigin``, ``yUtmOrigin``, ``lonLocation``).
    """  # noqa: D205
    meta = recording.meta()
    origin = (float(meta["xUtmOrigin"]), float(meta["yUtmOrigin"]))
    zone = utm_zone(float(meta["lonLocation"]))
    m = read_lanelet2(path or levelx_map_path(recording), origin, zone, **kwargs)
    m.settings["recording"] = f"{recording.dataset}/{recording.recording_id}"
    return m


#: Lanelet subtypes used for registration and as roads by default.
ROAD_SUBTYPES = ("road", "highway", "bus_lane")
#: Motor-vehicle classes of the LevelX and NGSIM readers.
MOTOR_CLASSES = ("car", "van", "truck", "truck_bus", "bus", "motorcycle", "trailer")


def register(lmap: LaneletMap, traj: Any, classes: Sequence[str] = MOTOR_CLASSES,
             subtypes: Sequence[str] = ROAD_SUBTYPES, min_speed: float = 2.0,
             direction_weight: float = 5.0, step: int = 10, trim: float = 0.8,
             iterations: int = 50) -> tuple[LaneletMap, dict[str, Any]]:  # fmt: skip
    """Estimate and apply the translation that puts the map on the trajectories.

    Every ``step``-th position of moving road users of ``classes`` (speed above ``min_speed``)
    is matched to the nearest point of the centre lines of lanelets of ``subtypes`` in the
    space ``(x, y, w * direction of travel)``, so that a vehicle is not matched to the lane of
    the opposite direction; the shift is updated by the median residual of the ``trim`` share
    of closest matches until it settles (trimmed iterative closest point, translation only).
    Parked vehicles are excluded by the speed threshold. Along a straight road the shift along
    the road is weakly identified; junctions and roundabouts fix both components.

    Returns:
        ``(translated map, report)``; the report (also in ``settings["registration"]``) has the
        offset, the median and 90 % distances to the matched centre line before and after, the
        share of matches whose direction agrees (cosine above 0.7) and the number of positions.
    """
    from scipy.spatial import cKDTree

    kind = np.asarray(traj.kind)
    vx, vy = np.asarray(traj.vx, float), np.asarray(traj.vy, float)
    sp = np.hypot(vx, vy)
    idx = np.flatnonzero(np.isin(kind, list(classes)) & (sp > min_speed))[:: max(int(step), 1)]
    if idx.size < 10:
        raise ValueError("fewer than 10 positions of moving road users of the given classes")
    p = np.column_stack([np.asarray(traj.x, float)[idx], np.asarray(traj.y, float)[idx]])
    v = np.column_stack([vx[idx], vy[idx]]) / sp[idx, None]
    pts, tan = [], []
    for ll in lmap.lanelets.values():
        if ll.subtype in subtypes:
            c = ll.centerline(max(int(ll.length / 0.5), 2))
            g = np.gradient(c, axis=0)
            pts.append(c)
            tan.append(g / np.maximum(np.hypot(*g.T), 1e-12)[:, None])
    if not pts:
        raise ValueError(f"no lanelets of subtypes {tuple(subtypes)}")
    c_all, t_all = np.vstack(pts), np.vstack(tan)
    w = float(direction_weight)
    tree = cKDTree(np.hstack([c_all, w * t_all]))

    def match(shift: NDArray[np.float64]) -> tuple[Any, Any]:
        _, j = tree.query(np.hstack([p - shift, w * v]))
        return j, np.hypot(*(p - shift - c_all[j]).T)

    sh = np.zeros(2)
    for _ in range(int(iterations)):
        j, d = match(sh)
        k = d <= np.quantile(d, trim)
        step_ = np.median((p - sh - c_all[j])[k], axis=0)
        sh = sh + step_
        if np.hypot(*step_) < 1e-3:
            break
    j0, d0 = match(np.zeros(2))
    j1, d1 = match(sh)
    rep = {"offset": [float(sh[0]), float(sh[1])], "n_positions": int(idx.size),
           "median_before": float(np.median(d0)), "p90_before": float(np.quantile(d0, 0.9)),
           "median_after": float(np.median(d1)), "p90_after": float(np.quantile(d1, 0.9)),
           "direction_agrees": float(np.mean((v * t_all[j1]).sum(axis=1) > 0.7)),
           "method": f"trimmed ICP (x, y, {w} x direction) to centre lines of "
                     f"{tuple(subtypes)}, speed > {min_speed} m/s, trim {trim}"}  # fmt: skip
    out = lmap.translated(float(sh[0]), float(sh[1]))
    out.settings["registration"] = rep
    return out, rep


def _ends(ll: Lanelet) -> tuple[Any, Any, Any, Any]:
    c = ll.centerline(20)
    d0, d1 = c[1] - c[0], c[-1] - c[-2]
    return c[0], c[-1], math.atan2(d0[1], d0[0]), math.atan2(d1[1], d1[0])


def _offset(ends: Any, a: int, b: int) -> tuple[float, float, float]:
    """Gap from the end of ``a`` to the start of ``b`` along and across ``a``'s end heading, and
    the heading difference (degrees).
    """  # noqa: D205
    ea, eb = ends[a], ends[b]
    dv, h = eb[0] - ea[1], ea[3]
    lon = float(dv[0] * math.cos(h) + dv[1] * math.sin(h))
    lat = float(-dv[0] * math.sin(h) + dv[1] * math.cos(h))
    dh = abs((eb[2] - ea[3] + math.pi) % (2 * math.pi) - math.pi)
    return lon, lat, math.degrees(dh)


def repair_topology(
    lmap: LaneletMap,
    method: str = "observed",
    tol: float = 3.0,
    heading_tol: float = 30.0,
    lateral_tol: float = 1.0,
    traj: Any = None,
    min_count: int = 3,
    max_jump: float = 5.0,
    classes: Sequence[str] = MOTOR_CLASSES,
) -> LaneletMap:
    """A copy of ``lmap`` with successor links added where its bounds do not share end points.

    The topology of :meth:`LaneletMap.successors` needs coinciding bound ends (D68); some maps
    (for instance rounD location 0) have lanelets that meet without shared nodes. Links are
    only added, never removed, and recorded in ``settings["extra_links"]`` and
    ``settings["topology_repair"]`` (method, settings, number added):

    The offset from the end of the centre line of ``i`` to the start of the centre line of
    ``j`` is split along and across the heading at the end of ``i``; ``j`` can follow ``i`` only
    when the part across is at most ``lateral_tol`` m (a neighbouring lane is not a successor).

    * ``"observed"`` (default; data-backed): from trajectories ``traj`` (road users of
      ``classes``): a sample is assigned to a lanelet only when exactly one lanelet contains
      it; ``j`` follows ``i`` when at least ``min_count`` road users move directly from ``i``
      to ``j`` (consecutive assigned samples) and the part along is within ``max_jump`` m;
    * ``"geometric"``: ``j`` follows ``i`` when the offset is at most ``tol`` m and the
      headings differ by at most ``heading_tol`` degrees. Without data it can link lanelets
      that only meet (for instance at diverges and merges): check the result.

    Args:
        lmap: The map (registered to the trajectories for ``"observed"``).
        method: ``"observed"`` or ``"geometric"``.
        tol: Largest end-to-start distance for ``"geometric"`` (m).
        heading_tol: Largest heading difference for ``"geometric"`` (degrees).
        lateral_tol: Largest offset across the heading (m).
        traj: Trajectories for ``"observed"``.
        min_count: Fewest road users for an ``"observed"`` link.
        max_jump: Largest end-to-start distance for ``"observed"`` (m).
        classes: Road-user classes (``traj.kind``) used for ``"observed"``.
    """
    if method not in ("geometric", "observed"):
        raise ValueError("method must be 'geometric' or 'observed'")
    ids = list(lmap.lanelets)
    ends = {i: _ends(lmap.lanelets[i]) for i in ids}
    have = {(i, j) for i in ids for j in lmap.successors(i)}
    added: list[list[int]] = []
    counts: dict[tuple[int, int], int] = {}
    if method == "geometric":
        for i in ids:
            for j in ids:
                if i == j or (i, j) in have:
                    continue
                lon, lat, dh = _offset(ends, i, j)
                if math.hypot(lon, lat) <= tol and abs(lat) <= lateral_tol and dh <= heading_tol:
                    added.append([int(i), int(j)])
        cfg: dict[str, Any] = {"tol": tol, "heading_tol": heading_tol, "lateral_tol": lateral_tol}
    else:
        if traj is None:
            raise ValueError("method 'observed' needs traj")
        keep = np.isin(np.asarray(traj.kind).astype(str), list(classes))
        x, y = np.asarray(traj.x, float), np.asarray(traj.y, float)
        hit = np.zeros(len(traj), np.int64)
        lab = np.full(len(traj), -1, np.int64)
        for i in ids:
            ll = lmap.lanelets[i]
            poly = ll.polygon()
            box = keep & (x >= poly[:, 0].min()) & (x <= poly[:, 0].max()) & (
                y >= poly[:, 1].min()) & (y <= poly[:, 1].max())  # fmt: skip
            r = np.flatnonzero(box)
            inside = r[ll.contains(x[r], y[r])]
            hit[inside] += 1
            lab[inside] = i
        lab[hit != 1] = -1
        o = np.lexsort((traj.t, traj.uid))
        u, lb = np.asarray(traj.uid)[o], lab[o]
        ok = lb >= 0
        u, lb = u[ok], lb[ok]
        ch = np.flatnonzero((u[1:] == u[:-1]) & (lb[1:] != lb[:-1]))
        pairs = {(int(u[k]), int(lb[k]), int(lb[k + 1])) for k in ch}
        for _, a, b in pairs:
            counts[(a, b)] = counts.get((a, b), 0) + 1
        for (a, b), c in sorted(counts.items()):
            if c < min_count or (a, b) in have:
                continue
            lon, lat, _ = _offset(ends, a, b)
            if abs(lon) <= max_jump and abs(lat) <= lateral_tol:
                added.append([a, b])
        cfg = {"min_count": min_count, "max_jump": max_jump, "lateral_tol": lateral_tol,
               "classes": list(classes)}
    st = {k: v for k, v in lmap.settings.items() if not k.startswith("_")}
    st["extra_links"] = [list(p) for p in st.get("extra_links", [])] + added
    st["topology_repair"] = list(st.get("topology_repair", [])) + [
        {"method": method, **cfg, "n_added": len(added)}]  # fmt: skip
    return LaneletMap(lmap.nodes, lmap.ways, lmap.lanelets, lmap.regulatory, st)


#: Line ``type``/``subtype`` values that a lane change may cross (:func:`crossable`).
CROSSABLE_LINES = {"type": ("virtual",), "subtype": ("dashed",)}


def crossable(tags: dict[str, str]) -> bool | None:
    """Whether a bound with these way tags may be crossed by a lane change.

    ``True`` for a ``dashed`` line or a ``virtual`` one, ``False`` for any other line (solid,
    road border, curb, mixed ``solid_dashed``/``dashed_solid``: their side convention is not
    used), ``None`` when there are no tags (a map built in code).
    """
    if not tags:
        return None
    return (tags.get("type") in CROSSABLE_LINES["type"]
            or tags.get("subtype") in CROSSABLE_LINES["subtype"])  # fmt: skip


@dataclass(frozen=True)
class LaneDrop:
    """A lane that ends, and the neighbouring lane its users move into.

    Attributes:
        ending: The last lanelet of the ending lane (no successor, width at its end at most
            ``end_width``).
        lane: Lanelets of the ending lane in the direction of travel (back along unique
            predecessors).
        section: The lanelets of ``lane`` at its end whose bound on ``side`` may be crossed
            (contiguous; the merge section).
        target: Lanelets of the target lane in the direction of travel (neighbours of the
            section, extended upstream and downstream along unique links).
        side: Side of the target lane (``"left"`` for an on-ramp in right-hand traffic).
        merge_start: Arc length on the target lane's centre line where the section starts (m).
        merge_end: Arc length where the ending lane ends (m).
        target_length: Length of the target lane's centre line (m).
        settings: Rule and options, and the ``onramp``/``offramp`` tags of ``ending``.
    """

    ending: int
    lane: tuple[int, ...]
    section: tuple[int, ...]
    target: tuple[int, ...]
    side: str
    merge_start: float
    merge_end: float
    target_length: float
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {"ending": self.ending, "lane": list(self.lane), "section": list(self.section),
                "target": list(self.target), "side": self.side,
                "merge_start": self.merge_start, "merge_end": self.merge_end,
                "target_length": self.target_length, "settings": dict(self.settings)}  # fmt: skip


def _end_width(ll: Lanelet) -> float:
    return float(np.hypot(*(ll.left[-1] - ll.right[-1])))


def _walk(lmap: LaneletMap, start: int, forward: bool, length: float,
          prefer: set[int]) -> list[int]:  # fmt: skip
    """Lanelets after (or before) ``start`` along links, ``length`` m beyond the preferred ones;
    at a branch the preferred lanelet is taken, else the walk stops.
    """  # noqa: D205
    nxt = lmap.successors if forward else lmap.predecessors
    out: list[int] = []
    cur, beyond, seen = start, 0.0, {start}
    while True:
        cand = [j for j in nxt(cur) if j not in seen]
        pick = [j for j in cand if j in prefer]
        j = pick[0] if pick else cand[0] if len(cand) == 1 else None
        if j is None or (not pick and beyond >= length):
            return out
        if not pick:
            beyond += lmap.lanelets[j].length
        out.append(j)
        seen.add(j)
        cur = j


def lane_drops(
    lmap: LaneletMap,
    side: str = "left",
    end_width: float = 0.5,
    subtypes: Sequence[str] = ROAD_SUBTYPES,
    extend: float = 100.0,
    markings: str = "map",
) -> tuple[list[LaneDrop], list[dict[str, Any]]]:
    """Lanes that end, with their merge section and target lane (Lanelet2 maps).

    A lanelet of ``subtypes`` without successor whose width at its end is at most
    ``end_width`` m ends a lane (a taper: the acceleration lane of an on-ramp, a lane drop). Its
    lane goes back along unique predecessors. The merge section is the run of lanelets at the
    end of that lane whose bound on ``side`` is shared with a neighbour
    (:meth:`LaneletMap.neighbours`) and may be crossed (:func:`crossable`; ``markings="all"``
    counts every shared bound). The target lane is the chain of the section's neighbours,
    joined along links and extended by ``extend`` m upstream and downstream (unique links only).

    Returns:
        ``(drops, skipped)``: :class:`LaneDrop` per ending lane, and ``{"ending", "reason"}``
        for ending lanes without a merge section or with a target that is not one chain.
    """
    from trajflow.context.coordinates import RoadCoordinates

    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    if markings not in ("map", "all"):
        raise ValueError("markings must be 'map' or 'all'")
    drops: list[LaneDrop] = []
    skipped: list[dict[str, Any]] = []
    for e, ll in lmap.lanelets.items():
        if ll.subtype not in subtypes or lmap.successors(e) or _end_width(ll) > end_width:
            continue
        lane = [e]
        while True:
            p = [j for j in lmap.predecessors(lane[0]) if j not in lane]
            if len(p) != 1 or lmap.lanelets[p[0]].subtype not in subtypes:
                break
            lane.insert(0, p[0])
        section: list[int] = []
        for i in reversed(lane):
            nb = lmap.neighbours(i, side)
            ok = bool(nb) and (markings == "all" or crossable(lmap.bound_tags(i, side)) is True)
            if not ok:
                break
            section.insert(0, i)
        if not section:
            skipped.append({"ending": int(e), "reason": "no crossable shared bound at the end"})
            continue
        nbs = [lmap.neighbours(i, side)[0] for i in section]
        prefer = set(nbs)
        target = [nbs[0]] + _walk(lmap, nbs[0], True, extend, prefer)
        if not prefer.issubset(target):
            skipped.append({"ending": int(e), "reason": "target lanelets are not one chain"})
            continue
        target = _walk(lmap, nbs[0], False, extend, set())[::-1] + target
        rc = RoadCoordinates.from_lanelets(lmap, target)
        c0 = lmap.lanelets[section[0]].centerline(2)[0]
        c1 = ll.centerline(2)[-1]
        pr = rc.project([c0[0], c1[0]], [c0[1], c1[1]])
        drops.append(LaneDrop(
            int(e), tuple(lane), tuple(section), tuple(int(i) for i in target), side,
            float(pr["s"][0]), float(pr["s"][1]), rc.length,
            {"end_width": end_width, "subtypes": list(subtypes), "extend": extend,
             "markings": markings,
             "rule": "lanelet without successor narrowing to at most end_width; section = "
                     "crossable shared bounds at its end",
             **{k: ll.tags[k] for k in ("onramp", "offramp") if k in ll.tags}}))  # fmt: skip
    return drops, skipped
