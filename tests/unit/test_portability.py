"""Platform-sensitive behaviour of the readers, the cache and the writers (Windows checks).

Files are written as bytes, so each test controls its own line endings and does not depend on the
platform's newline translation. The same tests run on Linux and Windows (CI matrix), and
``tools/platform_check.py`` runs the whole suite natively on a local machine.
"""

import os

import numpy as np
import pytest

from trajflow import datasets, io
from trajflow.provenance import run_record, write_record

HIGHD = (
    "frame,id,x,y,width,height,xVelocity,yVelocity,xAcceleration,yAcceleration,precedingId,laneId",
    "1,1,10.0,5.0,4.0,2.0,20.0,0.0,0.5,0.0,0,2",
    "2,1,10.8,5.0,4.0,2.0,20.0,0.0,0.5,0.0,0,2",
    "1,2,0.0,5.0,4.0,2.0,22.0,0.0,-1.0,0.1,1,2",
    "2,2,0.88,5.0,4.0,2.0,22.0,0.0,-1.0,0.1,1,2",
)
NGSIM_ROW = "{v} {f} 2 {e} 6.0 {y} 1000.0 {gy} 15.0 6.0 2 30.0 3.28 3 {p} 0 40.0 1.3"
FIELDS = ("t", "uid", "x", "y", "heading", "vx", "vy", "length", "width", "kind")
EXTRA = ("frame", "precedingId", "laneId", "xAcceleration")


def _write(path, lines, eol, bom=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = eol.join(lines) + eol
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data.encode("utf-8"))
    return path


def _same(a, b):
    for f in FIELDS:
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert set(a.columns) == set(b.columns)
    for k in a.columns:
        np.testing.assert_array_equal(a.columns[k], b.columns[k])


@pytest.fixture(params=["plain", "with space", "çğ مسیر"])
def folder(request, tmp_path):
    return tmp_path / request.param


def test_levelx_crlf_bom_and_str_paths(folder):
    lf = io.read_levelx(_write(folder / "lf_tracks.csv", HIGHD, "\n"), extra_columns=EXTRA)
    crlf = _write(folder / "crlf_tracks.csv", HIGHD, "\r\n")
    _same(lf, io.read_levelx(crlf, extra_columns=EXTRA))
    _same(lf, io.read_levelx(str(crlf), extra_columns=EXTRA))
    bom = _write(folder / "bom_tracks.csv", HIGHD, "\r\n", bom=True)
    _same(lf, io.read_levelx(bom, extra_columns=EXTRA))


def test_levelx_cache_in_unusual_folder_and_staleness(folder):
    f = _write(folder / "01_tracks.csv", HIGHD, "\r\n")
    cache = folder / "cache dir"
    first = io.load_levelx_fast(str(f), cache_dir=str(cache), extra_columns=EXTRA)
    _same(io.read_levelx(f, extra_columns=EXTRA), first)
    # same size, new content, newer modification time: the cache must be rebuilt
    lines = list(HIGHD)
    lines[1] = lines[1].replace("10.0,5.0", "11.0,5.0")
    _write(f, lines, "\r\n")
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    second = io.load_levelx_fast(f, cache_dir=cache, extra_columns=EXTRA)
    assert second.x[0] != first.x[0]


def test_ngsim_crlf_and_tabs(folder):
    rows = [
        NGSIM_ROW.format(v=v, f=f, e=1_118_000_000_000 + f * 100, y=y + f, gy=2000 + y + f, p=p)
        for f in (10, 11)
        for v, y, p in ((1, 100.0, 0), (2, 60.0, 1))
    ]
    lf = io.read_ngsim(_write(folder / "lf.txt", rows, "\n"), extra_columns=("leader_id",))
    crlf = io.read_ngsim(_write(folder / "crlf.txt", rows, "\r\n"), extra_columns=("leader_id",))
    tabs = [r.replace(" ", "\t") for r in rows]  # the arterial dictionaries say tab-delimited
    tab = io.read_ngsim(_write(folder / "tab.txt", tabs, "\r\n"), extra_columns=("leader_id",))
    _same(lf, crlf)
    _same(lf, tab)


def test_trj_round_trip_and_record_in_unusual_folder(folder):
    tr = datasets.make("crossing", n_pairs=2)
    p = folder / "out.trj"
    p.parent.mkdir(parents=True, exist_ok=True)
    io.write_trj(tr, str(p))
    back = io.read_trj(p)
    o1, o2 = np.lexsort((tr.t, tr.uid)), np.lexsort((back.t, back.uid))  # .trj is time-ordered
    np.testing.assert_allclose(back.x[o2], tr.x[o1], atol=1e-4)
    np.testing.assert_allclose(back.y[o2], tr.y[o1], atol=1e-4)
    out = write_record(run_record(config={"folder": folder.name}), folder / "rec.json")
    assert out.read_bytes().count(b"\r\n") in (0, out.read_bytes().count(b"\n"))
