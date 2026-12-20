"""The local data catalogue, on a synthetic data home (no licensed data needed)."""

import numpy as np
import pytest

from trajflow import catalog

HIGHD = (
    "frame,id,x,y,width,height,xVelocity,yVelocity,xAcceleration,yAcceleration,precedingId,laneId",
    "1,1,10.0,5.0,4.0,2.0,20.0,0.0,0.5,0.0,0,2",
    "2,1,10.8,5.0,4.0,2.0,20.0,0.0,0.5,0.0,0,2",
    "1,2,0.0,5.0,4.0,2.0,22.0,0.0,-1.0,0.1,1,2",
    "2,2,0.88,5.0,4.0,2.0,22.0,0.0,-1.0,0.1,1,2",
)
HIGHD_META = ("id,frameRate,locationId,speedLimit", "1,25,2,-1.00")
HIGHD_TMETA = ("id,width,height,class", "1,4.0,2.0,Car", "2,4.0,2.0,Truck")
XC = (
    "recordingId,trackId,frame,xCenter,yCenter,heading,width,length,xVelocity,yVelocity",
    "0,0,0,1.0,2.0,90.0,1.8,4.5,0.0,10.0",
    "0,0,1,1.0,2.4,90.0,1.8,4.5,0.0,10.0",
)
XC_META = ("recordingId,locationId,frameRate,weekday", "0,4,25.0,monday")
NGSIM_ROW = "{v} {f} 2 {e} 6.0 {y} 1000.0 {gy} 15.0 6.0 2 30.0 3.28 3 0 0 40.0 1.3"


def _w(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def home(tmp_path):
    d = tmp_path / "data home"
    h = d / "highD-dataset-v1.0" / "data"
    _w(h / "01_tracks.csv", HIGHD)
    _w(h / "01_recordingMeta.csv", HIGHD_META)
    _w(h / "01_tracksMeta.csv", HIGHD_TMETA)
    _w(h / "02_tracks.csv", HIGHD)  # no meta files: nominal frame rate
    for v in ("1.0", "1.1"):
        r = d / f"round-dataset-v{v}" / "data"
        _w(r / "00_tracks.csv", XC)
        _w(r / "00_recordingMeta.csv", XC_META)
    rows = [
        NGSIM_ROW.format(
            v=v, f=f, e=1118846980200 + 100 * f, y=10.0 * f + 5 * v, gy=2000.0 + 10.0 * f + 5 * v
        )
        for v in (1, 2)
        for f in (1, 2)
    ]
    _w(
        d
        / "ngsim"
        / "US-101"
        / "vehicle-trajectory-data"
        / "0750am-0805am"
        / "trajectories-0750am-0805am.txt",
        rows,
    )
    (d / "unrelated").mkdir()
    return d


def test_data_home_argument_env_and_errors(home, monkeypatch, tmp_path):
    monkeypatch.delenv(catalog.ENV_VAR, raising=False)
    monkeypatch.delenv(catalog.LEGACY_ENV_VAR, raising=False)
    with pytest.raises(FileNotFoundError, match="PYSSMS_DATA_HOME"):
        catalog.data_home()
    with pytest.raises(FileNotFoundError, match="does not exist"):
        catalog.data_home(tmp_path / "missing")
    assert catalog.data_home(home) == home
    monkeypatch.setenv(catalog.ENV_VAR, str(home))
    assert catalog.data_home() == home
    assert set(catalog.available()) == {"highD", "rounD", "NGSIM"}


def test_levelx_recordings_meta_and_version(home):
    recs = catalog.recordings("highd", home)  # case-insensitive name
    assert [r.recording_id for r in recs] == ["01", "02"]
    r1, r2 = recs
    assert r1.version == "1.0" and r1.location == "2" and r1.frame_rate == 25.0
    assert r1.meta()["speedLimit"] == -1.0
    assert r2.recording_meta is None and r2.meta() == {} and r2.frame_rate == 25.0
    rd = catalog.recording("rounD", 0, home)
    assert rd.version == "1.1"  # highest version is chosen
    assert rd.location == "4" and rd.meta()["weekday"] == "monday"
    assert catalog.dataset_folder("exiD", home) is None


def test_read_dispatch_and_catalog_meta(home):
    r = catalog.recording("highD", "1", home)
    tr = r.read(extra_columns=("precedingId",))
    assert len(tr) == 4 and tr.meta["catalog"] == {
        "dataset": "highD",
        "version": "1.0",
        "recording": "01",
    }
    assert set(tr.kind) == {"Car", "Truck"}
    np.testing.assert_array_equal(np.sort(tr.column("leader_id")), [-1, -1, 1, 1])
    ng = catalog.recordings("NGSIM", home)
    assert [x.recording_id for x in ng] == ["US-101/0750am-0805am"]
    assert ng[0].location == "US-101" and ng[0].frame_rate == 10.0 and ng[0].meta() == {}
    tn = ng[0].read(extra_columns=("lane_id",))
    assert len(tn) == 4 and tn.meta["catalog"]["dataset"] == "NGSIM"
    with pytest.raises(ValueError, match="LevelX"):
        ng[0].read(cache=True)


def test_cache_goes_where_asked(home, tmp_path):
    r = catalog.recording("highD", "01", home)
    a = r.read(cache=True, cache_dir=tmp_path / "cache")
    b = r.read()
    np.testing.assert_array_equal(a.x, b.x)
    assert (tmp_path / "cache" / "01_tracks.npz").exists()
    assert not (home / "highD-dataset-v1.0" / "data" / "_pyssms_cache").exists()


def test_iter_and_errors(home):
    got = [(r.recording_id, len(tr)) for r, tr in catalog.iter_trajectories("highD", home)]
    assert got == [("01", 4), ("02", 4)]
    assert [r.recording_id for r, _ in catalog.iter_trajectories("highD", home, ids=[2])] == ["02"]
    with pytest.raises(KeyError, match="unknown data set"):
        catalog.recordings("nope", home)
    with pytest.raises(FileNotFoundError, match="access_guide"):
        catalog.recordings("inD", home)
    with pytest.raises(KeyError, match="no recording"):
        catalog.recording("highD", "09", home)
    rec = catalog.recordings("rounD", folder=home / "round-dataset-v1.0")
    assert rec[0].version == "1.0"


def test_describe_and_access_guide(home):
    d = catalog.describe("exiD")
    assert d["reader"] == "trajflow.io.read_levelx" and "leadId" in d["neighbour_columns"]
    assert d["access_url"] == "https://www.levelxdata.com/exid-dataset"
    full = catalog.recording("highD", 1, home).describe()
    assert full["location"] == "2" and full["files"][0] == "01_tracks.csv"
    g = catalog.access_guide()
    for name in catalog.DATASETS:
        assert name in g
    assert "data.transportation.gov" in catalog.access_guide("ngsim")
    assert all(i.access_url.startswith("https://") for i in catalog.DATASETS.values())
