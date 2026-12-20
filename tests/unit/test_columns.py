"""Extra per-row columns of Trajectories and the readers that fill them (Phase 1, slice 1.2)."""

import json

import numpy as np
import pytest

from trajflow import io
from trajflow.preprocessing import smooth_trajectories
from trajflow.trajectories import from_arrays


def _tr(**kw):
    t = np.array([0.0, 0.1, 0.2, 0.0, 0.1])
    uid = np.array([1, 1, 1, 2, 2])
    return from_arrays(t, uid, x=t * 10, y=np.zeros(5), length=4.0, width=2.0, **kw)


def test_default_is_empty_and_old_behaviour_unchanged():
    tr = _tr()
    assert tr.columns == {}
    assert len(tr.select(tr.uid == 1)) == 3


def test_columns_follow_select_and_track():
    lane = np.array([3, 3, 4, 1, 1])
    tr = _tr(columns={"lane_id": lane})
    sub = tr.select(tr.uid == 2)
    assert sub.column("lane_id").tolist() == [1, 1]
    shuffled = tr.select(np.ones(5, bool))
    one = shuffled.track(1)
    assert one.column("lane_id").tolist() == [3, 3, 4]


def test_wrong_length_and_missing_name():
    with pytest.raises(ValueError, match="lane_id"):
        _tr(columns={"lane_id": np.arange(4)})
    with pytest.raises(KeyError, match="available"):
        _tr().column("leader_id")


def test_smoothing_keeps_columns():
    tr = _tr(columns={"leader_id": np.array([-1, -1, -1, 1, 1])})
    out = smooth_trajectories(tr, window=2)
    assert out.column("leader_id").tolist() == [-1, -1, -1, 1, 1]


HIGHD = (
    "frame,id,x,y,width,height,xVelocity,yVelocity,xAcceleration,yAcceleration,dhw,"
    "precedingId,laneId"
)


def _highd(path):
    rows = [
        "1,1,10.0,5.0,4.0,2.0,20.0,0.0,0.5,0.0,0.0,0,2",
        "2,1,10.8,5.0,4.0,2.0,20.0,0.0,0.5,0.0,0.0,0,2",
        "1,2,0.0,5.0,4.0,2.0,22.0,0.0,-1.0,0.1,6.0,1,2",
        "2,2,0.88,5.0,4.0,2.0,22.0,0.0,-1.0,0.1,5.92,1,2",
    ]
    path.write_text(HIGHD + "\n" + "\n".join(rows) + "\n")
    return path


def test_levelx_highd_extras(tmp_path):
    f = _highd(tmp_path / "01_tracks.csv")
    plain = io.read_levelx(f)
    tr = io.read_levelx(f, extra_columns=("frame", "precedingId", "laneId", "xAcceleration", "dhw"))
    for name in ("t", "uid", "x", "y", "heading", "vx", "vy", "length", "width"):
        np.testing.assert_array_equal(getattr(tr, name), getattr(plain, name))
    assert plain.columns == {}
    assert tr.column("leader_id").tolist() == [-1, -1, 1, 1]  # highD 0 = none -> -1
    assert tr.column("leader_id").dtype == np.int64
    assert tr.column("lane_id").tolist() == [2, 2, 2, 2]
    assert tr.column("frame").tolist() == [1, 2, 1, 2]
    np.testing.assert_allclose(tr.column("ax"), [0.5, 0.5, -1.0, -1.0])
    np.testing.assert_allclose(tr.column("dhw"), [0.0, 0.0, 6.0, 5.92])  # unknown name kept
    prov = tr.meta["columns"]
    assert "observed" in prov["leader_id"] and "recoded" in prov["leader_id"]
    assert "both driving directions" in prov["lane_id"]


EXID = (
    "recordingId,trackId,frame,xCenter,yCenter,heading,width,length,xVelocity,yVelocity,"
    "leadId,laneletId,note"
)


def test_levelx_xcenter_ids_and_errors(tmp_path):
    f = tmp_path / "00_tracks.csv"
    f.write_text(
        EXID + "\n0,0,1,0,0,0,2,4,10,0,-1,7,a\n0,1,1,-20,0,0,2,4,12,0,0,7,b\n"
    )  # track 0 is a real vehicle: leadId 0 must stay 0
    tr = io.read_levelx(f, extra_columns=("leadId", "laneletId"))
    assert tr.column("leader_id").tolist() == [-1, 0]
    assert tr.column("lanelet_id").tolist() == [7, 7]
    with pytest.raises(ValueError, match="not numeric"):
        io.read_levelx(f, extra_columns=("note",))
    with pytest.raises(KeyError, match="missing"):
        io.read_levelx(f, extra_columns=("laneId",))


def test_levelx_cache_keeps_extras_and_old_fingerprint(tmp_path):
    f = _highd(tmp_path / "01_tracks.csv")
    cache = tmp_path / "cache"
    plain = io.load_levelx_fast(f, cache_dir=cache)
    with np.load(cache / "01_tracks.npz") as z:
        assert "extra" not in json.loads(str(z["fingerprint"]))  # 0.1.0 caches stay valid
    assert plain.columns == {}
    tr = io.load_levelx_fast(f, cache_dir=cache, extra_columns=("precedingId", "laneId"))
    assert tr.column("leader_id").tolist() == [-1, -1, 1, 1]
    again = io.load_levelx_fast(f, cache_dir=cache, extra_columns=("precedingId", "laneId"))
    assert again.meta["cache"] is True
    np.testing.assert_array_equal(again.column("lane_id"), tr.column("lane_id"))


def _ngsim(path, ncol):
    # vehicle 1 ahead of vehicle 2 in lane 3; feet
    rows = []
    for fr in (10, 11):
        for vid, y, prec in ((1, 100.0 + fr, 0), (2, 60.0 + fr, 1)):
            base = [vid, fr, 2, 1_118_000_000_000 + fr * 100, 6.0, y, 1000.0, 2000.0 + y,
                    15.0, 6.0, 2, 30.0, 3.28084, 3]  # fmt: skip
            if ncol == 18:
                tail = [prec, 0, 40.0 if prec else 0.0, 1.3 if prec else 9999.99]
            else:
                tail = [101, 202, 1, 2, 2, 1, prec, 0, 40.0 if prec else 0.0, 1.3]
            rows.append(" ".join(str(v) for v in base + tail))
    path.write_text("\n".join(rows) + "\n")
    return path


def test_ngsim_extras_freeway_and_arterial(tmp_path):
    for ncol in (18, 24):
        f = _ngsim(tmp_path / f"t{ncol}.txt", ncol)
        plain = io.read_ngsim(f, coordinates="local")
        tr = io.read_ngsim(
            f, coordinates="local", extra_columns=("leader_id", "lane_id", "spacing", "a_lon")
        )
        np.testing.assert_array_equal(tr.x, plain.x)
        assert plain.columns == {}
        assert tr.column("leader_id").tolist() == [-1, 1, -1, 1]
        assert tr.column("lane_id").tolist() == [3, 3, 3, 3]
        np.testing.assert_allclose(tr.column("spacing")[1], 40.0 * 0.3048)
        np.testing.assert_allclose(tr.column("a_lon"), 1.0, rtol=1e-5)
        assert "feet" in tr.meta["columns"]["spacing"]
    art = io.read_ngsim(tmp_path / "t24.txt", extra_columns=("movement", "direction"))
    assert art.column("direction").tolist() == [2, 2, 2, 2]
    with pytest.raises(KeyError, match="available"):
        io.read_ngsim(tmp_path / "t18.txt", extra_columns=("movement",))
