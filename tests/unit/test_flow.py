"""Virtual detectors and Edie's generalised definitions on exact synthetic streams."""

import json
import math

import numpy as np
import pytest

from trajflow.context import RoadCoordinates
from trajflow.flow import (
    Region,
    VirtualDetector,
    edie,
    edie_area,
    edie_grid,
    moving_observer,
    passages,
    snapshot,
)
from trajflow.testing import synthetic_stream

H, V, L = 2.5, 20.0, 5.0  # headway (s), speed (m/s), length (m): q = 0.4, k = 0.02
ANG = 0.7


def platoon(**kw):
    return synthetic_stream(np.arange(-200, 400 + H / 2, H), V, angle=ANG, length=L, **kw)


def test_edie_rectangle_exact_on_platoon():
    # region corners on the grid of vehicle shifts: Edie is exact for the periodic stream
    r = edie(platoon(), Region.rectangle(50, 150, 100, 400))
    assert r.flow == pytest.approx(1 / H, rel=1e-9)
    assert r.density == pytest.approx(1 / (V * H), rel=1e-9)
    assert r.speed == pytest.approx(V, rel=1e-12)
    rc = RoadCoordinates.from_axis((math.cos(ANG), math.sin(ANG)))
    r2 = edie(platoon(), Region.rectangle(50, 150, 100, 400), road=rc)
    assert r2.total_distance == pytest.approx(r.total_distance, rel=1e-9)
    json.dumps(r.describe())


def test_region_independence_in_stationary_flow():
    tr = platoon(s_range=(-1000, 4000))
    for v_obs in (-10.0, 10.0, 35.0):
        r = edie(tr, Region.moving(50, 150, 100, 300, v_obs))
        assert r.flow == pytest.approx(1 / H, rel=0.02)
        assert r.density == pytest.approx(1 / (V * H), rel=0.02)
    tri = Region(np.array([[50, 100], [150, 100], [100, 400]]))
    assert edie(tr, tri).speed == pytest.approx(V)
    with pytest.raises(ValueError, match="convex"):
        Region(np.array([[0, 0], [10, 0], [5, 1], [10, 10], [0, 10]]))


def test_moving_observer_relation():
    tr = platoon(s_range=(-1000, 4000))
    for v_obs in (0.0, 10.0, 30.0):
        m = moving_observer(tr, 100.0, v_obs, 50.0, 150.0)
        expect = (1 / H - v_obs / (V * H)) * 100
        assert abs(m.net - expect) <= 1
    m = moving_observer(tr, 100.0, 30.0, 50.0, 150.0)
    assert m.passing == 0 and m.overtaken > 0


def test_grid_is_additive_and_per_lane():
    tr = synthetic_stream(np.r_[np.arange(-200, 400, H), np.arange(-200, 400, H) + H / 2],
                          V, lanes=np.r_[np.ones(240), 2 * np.ones(240)], angle=ANG)
    g = edie_grid(tr, np.arange(50, 151, 25.0), [100, 170, 300, 400])
    whole = edie(tr, Region.rectangle(50, 150, 100, 400))
    assert g.total_distance.sum() == pytest.approx(whole.total_distance, rel=1e-9)
    assert g.total_time.sum() == pytest.approx(whole.total_time, rel=1e-9)
    assert np.allclose(g.speed, V)
    one = edie(tr, Region.rectangle(50, 150, 100, 400), lane_column="lane_id", lanes=[2])
    assert one.flow == pytest.approx(1 / H, rel=1e-9)
    assert whole.flow == pytest.approx(2 / H, rel=1e-9)
    with pytest.raises(ValueError, match="lane_column"):
        edie(tr, Region.rectangle(50, 150, 100, 400), lanes=[1])
    plain = synthetic_stream([0.0], V)
    plain.columns.pop("s")
    with pytest.raises(KeyError, match="road coordinate"):
        edie(plain, Region.rectangle(0, 1, 0, 1))


def test_area_quantities_two_lanes():
    tr = synthetic_stream(np.r_[np.arange(-200, 400, H), np.arange(-200, 400, H) + H / 2],
                          V, lanes=np.r_[np.ones(240), 2 * np.ones(240)], length=L)
    a = edie_area(tr, [[100, -2], [400, -2], [400, 5.5], [100, 5.5]], 50, 150)
    assert a.density == pytest.approx(2 / (V * H) / 7.5, rel=1e-9)
    assert a.flow[0] == pytest.approx(2 / H / 7.5, rel=1e-9) and a.flow[1] == pytest.approx(0)
    assert a.velocity[0] == pytest.approx(V) and a.intensity == pytest.approx(a.flow[0])


def test_detector_single_vehicle_data_and_aggregates():
    tr = platoon()
    rc = RoadCoordinates.from_axis((math.cos(ANG), math.sin(ANG)))
    det = VirtualDetector.across(rc, 200.0, 5.0)
    sv = passages(tr, det, lane_column="lane_id")
    assert np.allclose(sv.speed, V) and np.allclose(sv.headway[1:], H)
    assert np.allclose(sv.time_gap[1:], H - L / V) and np.allclose(sv.spacing_estimate[1:], V * H)
    agg = sv.aggregate(25.0, start=48.75, end=148.75)
    assert len(agg) == 4 and np.all(agg.count == 10)
    assert np.allclose(agg.flow, 1 / H) and np.allclose(agg.harmonic_mean_speed, V)
    assert np.allclose(agg.occupancy, 10 * L / V / 25)
    assert np.allclose(agg.density_harmonic, 1 / (V * H))
    assert np.allclose(agg.density_occupancy, 1 / (V * H))
    assert np.all((agg.flow_lo < agg.flow) & (agg.flow < agg.flow_hi))
    assert agg.describe()["dispersion_index"]["1"] == 0.0
    json.dumps(agg.describe()) and json.dumps(sv.describe())
    rev = passages(tr, VirtualDetector(det.b, det.a, "reverse", 1))
    assert len(rev) == 0  # travel crosses the reversed line the other way
    assert len(passages(tr, VirtualDetector(det.b, det.a, "both", 0))) == len(sv)


def test_micro_macro_equivalence_and_leutzbach_on_poisson_stream():
    rng = np.random.default_rng(7)
    arr = np.cumsum(rng.exponential(2.0, 3000))
    v = rng.uniform(15, 35, arr.size)
    tr = synthetic_stream(arr, v, s_range=(0, 500), dt=0.1)
    sv = passages(tr, VirtualDetector((250, 5), (250, -5)))
    # every vehicle crosses the whole section inside the region: Edie v = harmonic mean, exactly
    whole = edie(tr, Region.rectangle(-100, arr[-1] + 100, 100, 400))
    assert whole.speed == pytest.approx(len(sv) / np.sum(1 / sv.speed), rel=1e-9)
    agg = sv.aggregate(4000.0, start=1000.0, end=5000.0)
    mid = edie(tr, Region.rectangle(1000, 5000, 0, 500))
    assert mid.flow == pytest.approx(agg.flow[0], rel=0.03)
    assert mid.speed == pytest.approx(agg.harmonic_mean_speed[0], rel=0.02)
    assert agg.time_mean_speed[0] > agg.harmonic_mean_speed[0]
    snaps = [snapshot(tr, t, 0, 500) for t in np.arange(1000, 5000, 9.0)]
    pooled = np.concatenate([s["speed"] for s in snaps])
    assert pooled.mean() == pytest.approx(agg.harmonic_mean_speed[0], rel=0.02)
    assert pooled.var() == pytest.approx(agg.space_speed_variance[0], rel=0.08)
    assert np.mean([s["density"] for s in snaps]) == pytest.approx(mid.density, rel=0.02)


def test_sample_on_the_line_is_one_crossing():
    from trajflow.behavior.gap_acceptance import crossing_times
    from trajflow.trajectories import from_arrays

    tr = from_arrays([0.0, 1.0, 2.0], [1, 1, 1], [0.0, 1.0, 2.0], [0.0, 0.0, 0.0])
    c = crossing_times(tr, (1.0, 1.0), (1.0, -1.0), direction=1)
    assert c["t"].tolist() == [1.0]
    assert crossing_times(tr, (1.0, -1.0), (1.0, 1.0), direction=1)["t"].size == 0
