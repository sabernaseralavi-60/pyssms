"""Data-quality reports: each check fires on a planted problem and the data are not changed."""

import json

import numpy as np

from trajflow import datasets, quality
from trajflow.trajectories import from_arrays


def _clean(n_tracks=3, n=50, dt=0.04, v=20.0):
    t = np.tile(np.arange(n) * dt, n_tracks)
    uid = np.repeat(np.arange(n_tracks), n)
    x = v * t + 50.0 * uid
    cols = {
        "leader_id": np.where(uid > 0, uid - 1, -1),
        "ax": np.zeros(t.size),
        "ay": np.zeros(t.size),
    }
    return from_arrays(
        t=t,
        uid=uid,
        x=x,
        y=np.zeros_like(t),
        vx=np.full_like(t, v),
        vy=np.zeros_like(t),
        heading=np.zeros_like(t),
        length=np.full_like(t, 4.5),
        width=np.full_like(t, 1.8),
        kind=np.full(t.size, "car"),
        meta={"frame_rate": 1 / dt},
        columns=cols,
    )


def _copy(tr):
    return {
        f: getattr(tr, f).copy()
        for f in ("t", "uid", "x", "y", "heading", "vx", "vy", "length", "width")
    }


def test_clean_data_has_no_issue_and_report_is_json():
    rep = quality.check(_clean())
    assert rep.ok and rep.issues == () and rep.dt_from == "frame_rate"
    assert abs(rep.dt - 0.04) < 1e-12 and rep.n_tracks == 3
    json.dumps(rep.to_dict())
    assert "no issues" in rep.table()


def test_each_planted_problem_is_found_and_data_unchanged():
    tr = _clean()
    tr.x[5] = np.nan  # nonfinite
    tr.vx[60] = 90.0  # implausible speed (and accel, and speed/position)
    tr.length[100:150] = 0.0  # invalid size, size varies? no: whole track 2
    tr.width[10] = 2.5  # size varies on track 0
    tr.column("leader_id")[120] = 7  # dangling neighbour
    before = _copy(tr)
    rep = quality.check(tr)
    after = _copy(tr)
    for k in before:
        np.testing.assert_array_equal(before[k], after[k])  # report only
    assert not rep.ok
    assert rep.issue("nonfinite").count == 1 and rep.issue("nonfinite").detail["per_field"] == {
        "x": 1
    }
    assert rep.issue("speed_implausible").count == 1
    assert rep.issue("invalid_size").tracks == 1 and rep.issue("invalid_size").count == 50
    assert rep.issue("size_varies").count == 1
    assert rep.issue("dangling_neighbour").detail["leader_id"] == 1
    assert rep.issue("accel_implausible").detail["derived"] >= 1
    assert rep.issue("speed_position").count >= 1
    assert "nonfinite" in rep.table()


def test_sampling_gaps_duplicates_and_short_tracks():
    base = _clean(n_tracks=2, n=20)
    keep = np.ones(len(base), dtype=bool)
    keep[5:8] = False  # three missing frames in track 0
    tr = base.select(keep)
    t = np.r_[tr.t, tr.t[:1], 10.0, 10.03]  # one duplicate row; a 2-row track with an odd step

    def ext(a, extra):
        return np.r_[a, extra]

    tr2 = from_arrays(
        t=t,
        uid=ext(tr.uid, [0, 9, 9]),
        x=ext(tr.x, [tr.x[0], 0, 0.6]),
        y=np.zeros(t.size),
        vx=np.full(t.size, 20.0),
        vy=np.zeros(t.size),
        heading=np.zeros(t.size),
        length=np.full(t.size, 4.5),
        width=np.full(t.size, 1.8),
        kind=np.full(t.size, "car"),
        meta={"frame_rate": 25.0},
    )
    rep = quality.check(tr2)
    assert rep.issue("duplicate_rows").count == 1
    g = rep.issue("track_gaps")
    assert g.count == 1 and g.tracks == 1 and abs(g.detail["longest_s"] - 0.16) < 1e-9
    assert rep.issue("irregular_sampling").count == 1  # 0.03 s is not a multiple of 0.04 s
    assert rep.issue("short_tracks").count == 1


def test_median_interval_kinds_and_thresholds():
    tr = datasets.make("pedestrian", n_pairs=2)
    rep = quality.check(tr)
    assert rep.dt_from == "median" and abs(rep.dt - datasets.DT) < 1e-9
    assert rep.issue("speed_implausible") is None
    strict = quality.Thresholds(max_speed={"pedestrian": 1.0, "*": 70.0})
    s = quality.check(tr, strict).issue("speed_implausible")
    assert s is not None and s.tracks == 2


def test_check_many_long_table():
    rows = quality.check_many(
        [
            ({"recording": "a"}, _clean()),
            ({"recording": "b"}, datasets.make("following", n_pairs=1)),
        ]
    )
    assert rows[0]["recording"] == "a" and rows[0]["code"] == "none"
    assert {r["recording"] for r in rows} == {"a", "b"}
    assert all(set(r) >= {"code", "count", "fraction", "n_rows"} for r in rows)
