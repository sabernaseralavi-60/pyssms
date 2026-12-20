"""Road coordinates (s, d) and lane sets: straight frames, arcs, Lanelet2 paths, assignment."""

import json
import math

import numpy as np
import pytest

from trajflow.behavior.lane_change import LaneTopology
from trajflow.context import LaneSet, RoadCoordinates
from trajflow.maps import Lanelet, LaneletMap
from trajflow.testing import synthetic_stream


def test_straight_axis_matches_dot_product_and_left_offset():
    u = (math.cos(0.7), math.sin(0.7))
    rc = RoadCoordinates.from_axis(u, extent=(0.0, 100.0))
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-50, 150, 200), rng.uniform(-50, 150, 200)
    p = rc.project(x, y)
    assert np.allclose(p["s"], x * u[0] + y * u[1])
    assert np.allclose(p["d"], u[0] * y - u[1] * x)  # counter-clockwise = left (right-handed)
    assert np.allclose(rc.to_xy(p["s"], p["d"]), np.c_[x, y])
    left = RoadCoordinates.from_axis(u, extent=(0.0, 100.0), handedness="left")
    assert np.allclose(left.project(x, y)["d"], -p["d"])
    assert np.allclose(left.to_xy(p["s"], -p["d"]), np.c_[x, y])
    beyond = rc.project([u[0] * 150], [u[1] * 150])
    assert beyond["s"][0] == pytest.approx(150) and not beyond["inside"][0]


def test_arc_known_s_and_d():
    r, th = 100.0, np.linspace(0, np.pi / 2, 2001)
    rc = RoadCoordinates.from_polyline(np.c_[r * np.cos(th), r * np.sin(th)], s0=10.0)
    ang, d = np.array([0.2, 0.8, 1.4]), np.array([2.0, -3.0, 0.5])
    x, y = (r - d) * np.cos(ang), (r - d) * np.sin(ang)  # counter-clockwise travel: left = inward
    p = rc.project(x, y)
    step = np.pi / 2 / 2000
    assert np.allclose(p["s"], 10 + r * ang, atol=3 * step * 3)
    assert np.allclose(p["d"], d, atol=1e-5)
    assert rc.length == pytest.approx(r * np.pi / 2, rel=1e-6)
    far = rc.project([0.0], [0.0], max_offset=5.0)
    assert np.isnan(far["s"][0]) and far["segment"][0] == -1


def test_annotate_adds_documented_columns():
    tr = synthetic_stream(np.arange(0, 20, 2.0), 20.0, angle=0.4)
    rc = RoadCoordinates.from_axis((math.cos(0.4), math.sin(0.4)), extent=(0, 500))
    out = rc.annotate(tr, prefix="r_")
    assert np.allclose(out.columns["r_s"], tr.columns["s"])
    assert np.allclose(out.columns["r_v_s"], 20.0) and np.allclose(out.columns["r_v_d"], 0.0)
    assert "derived" in out.meta["columns"]["r_s"]
    json.dumps(out.meta["road_coordinates"])
    with pytest.raises(ValueError):
        RoadCoordinates(np.array([[0.0, 0.0], [0.0, 0.0]]))


def _lanelet(i, y0, x0, x1, nodes):
    left = np.array([[x0, y0 + 1.75], [x1, y0 + 1.75]])
    right = np.array([[x0, y0 - 1.75], [x1, y0 - 1.75]])
    return Lanelet(i, left, right, nodes[:2], nodes[2:], {"subtype": "road"})


def _map():
    ll = {1: _lanelet(1, 0.0, 0, 50, (1, 2, 3, 4)), 2: _lanelet(2, 0.0, 50, 120, (2, 5, 4, 6)),
          3: _lanelet(3, 3.5, 0, 50, (7, 8, 1, 2)), 4: _lanelet(4, 3.5, 50, 120, (8, 9, 2, 5))}
    return LaneletMap({}, {}, ll, [], {"tol": 0.05})


def test_lanelet_path_and_topology_check():
    lm = _map()
    rc = RoadCoordinates.from_lanelets(lm, [1, 2])
    assert rc.length == pytest.approx(120)
    p = rc.project([10.0, 80.0], [1.0, -1.0])
    assert np.allclose(p["s"], [10, 80]) and np.allclose(p["d"], [1, -1])
    with pytest.raises(ValueError, match="does not follow"):
        RoadCoordinates.from_lanelets(lm, [2, 1])
    with pytest.raises(ValueError, match="not in the map"):
        RoadCoordinates.from_lanelets(lm, [1, 99])


def test_lane_set_from_lanelets_assigns_lanes():
    ls = LaneSet.from_lanelets(_map(), {1: [1, 2], 2: [3, 4]}, order={1: (2, 1)})
    tr = synthetic_stream(np.arange(0, 20, 2.0), 15.0, lanes=[1, 2] * 5, s_range=(0, 110))
    got = ls.assign(tr, max_offset=1.75)
    assert np.array_equal(got["lane"], tr.columns["lane_id"])
    assert ls.adjacent(1, "left") == 2 and ls.adjacent(2, "left") is None
    json.dumps(ls.describe())


def test_lane_set_from_topology_matches_coding():
    tr = synthetic_stream(np.arange(0, 40, 2.0), 25.0, lanes=[1, 2] * 10)
    top = LaneTopology.from_lanes(tr, {1: [1, 2]})
    assert top.order[1] == (2, 1) and top.centre[1] == pytest.approx(0, abs=1e-9)
    ls = LaneSet.from_topology(top)
    got = ls.assign(tr)
    assert np.array_equal(got["lane"], tr.columns["lane_id"])
    assert np.allclose(got["d"], 0, atol=1e-9)
    rc = RoadCoordinates.from_axis(top.axis[1])
    assert np.allclose(got["s"], rc.project(tr.x, tr.y)["s"])
    assert not ls.exists(1, 1e6)
    # vehicles travelling against the lane are not assigned to it
    back = synthetic_stream([0.0], 20.0, angle=math.pi, s_range=(-400, 0))
    assert np.all(ls.assign(back)["lane"] == -1)
