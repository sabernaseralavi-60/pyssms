"""Cumulative counts, trip times and conservation on exact synthetic streams."""

import json

import numpy as np
import pytest

from trajflow.flow import conservation, cumulative_counts
from trajflow.testing import synthetic_stream
from trajflow.trajectories import from_arrays

H, V = 2.0, 20.0


def platoon():
    return synthetic_stream(np.arange(-100, 400, H), V, s_range=(-50, 600))


def overtaking(seed=1):
    rng = np.random.default_rng(seed)
    a = np.sort(rng.uniform(0, 300, 120))
    return synthetic_stream(a, rng.uniform(12, 32, 120), s_range=(-50, 600))


def test_platoon_rates_trip_times_and_oblique():
    c = cumulative_counts(platoon(), [0, 200, 400], t0=50.0)
    assert (c.count(300.0) - c.count(100.0)) / 200 == pytest.approx(1 / H)
    assert c.rate(0) < 1 / H  # mean over t0..t_end includes the empty end
    tt = np.linspace(55, 300, 200)
    assert np.all(np.abs(c.oblique(tt, 0, rate=1 / H)) <= 1.0 + 1e-9)
    for by_user in (False, True):
        tr = c.trip_times(0, 2, by_user=by_user, free_speed=V)
        assert tr["trip"].size > 100
        assert np.allclose(tr["trip"], 400 / V)
        assert np.allclose(tr["delay"], 0, atol=1e-9)
    lv = c.count_trajectories([1, 2, 3])
    assert np.allclose(np.diff(lv, axis=1), 200 / V)
    assert np.allclose(np.diff(lv[:, 0]), H)
    json.dumps(c.describe())


def test_offsets_make_accumulation_the_users_between_stations():
    tr = platoon()
    c = cumulative_counts(tr, [0, 200, 400], t0=50.0)
    assert c.offset.tolist() == [0, 5, 10]  # 200 m at 40 m spacing
    tt = np.linspace(50.01, 290, 97)
    for d in (1, 2):
        r = conservation(tr, c, tt, downstream=d)
        assert r["max_abs_difference"] == 0
    assert c.accumulation(60.0, 0, 2) == pytest.approx(10)


def test_totals_agree_with_overtaking():
    tr = overtaking()
    c = cumulative_counts(tr, [0, 200, 400])
    by_user, curves = c.trip_times(0, 2, by_user=True), c.trip_times(0, 2)
    assert by_user["trip"].size == curves["trip"].size == 120
    assert not np.allclose(np.sort(by_user["trip"]), np.sort(curves["trip"]))
    assert by_user["trip"].sum() == pytest.approx(curves["trip"].sum(), rel=1e-12)
    assert c.total_time(upstream=0, downstream=2) == pytest.approx(by_user["trip"].sum(), rel=1e-9)
    r = conservation(tr, c, np.linspace(1, 320, 64), downstream=2)
    assert r["max_abs_difference"] == 0


def test_backward_passage_is_subtracted():
    t = np.arange(0, 10.0, 1.0)
    s = np.array([-3, -1, 1, 0.5, -0.5, 1.5, 3, 5, 7, 9], float)
    tr = from_arrays(t, np.ones(t.size, int), s, np.zeros(t.size), columns={"s": s})
    c = cumulative_counts(tr, [0.0, 4.0])
    d = c.describe()
    assert d["passages"][0] == 3 and d["backward_passages"][0] == 1
    assert c.count(9.0, 0) == 1 and c.count(3.0, 0) == 1 and c.count(4.2, 0) == 0
    assert c.level_times([1], 0)[0] == pytest.approx(1.5)


def test_entry_between_stations_breaks_conservation():
    tr = platoon()
    t = np.arange(100, 110, 0.04)
    s_new = 250 + V * (t - 100)
    sc = np.asarray(tr.column("s"), float)
    both = from_arrays(np.concatenate([tr.t, t]),
                       np.concatenate([tr.uid, np.full(t.size, 9999)]),
                       np.concatenate([sc, s_new]), np.zeros(len(tr) + t.size),
                       columns={"s": np.concatenate([sc, s_new])})  # fmt: skip
    c = cumulative_counts(both, [0, 400], t0=50.0)
    r = conservation(both, c, [99.0, 105.0])
    assert r["difference"] == [0.0, -1.0]  # one more user observed than counted


def test_errors():
    tr = platoon()
    with pytest.raises(ValueError):
        cumulative_counts(tr, [0, 0])
    with pytest.raises(KeyError):
        cumulative_counts(from_arrays(tr.t, tr.uid, tr.x, tr.y), [0, 1])
    c = cumulative_counts(tr, [0, 100])
    with pytest.raises(ValueError):
        c.trip_times(1, 0)
    with pytest.raises(IndexError):
        c.count(1.0, 5)
