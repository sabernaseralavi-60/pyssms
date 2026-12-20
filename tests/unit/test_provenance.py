"""Run records (Phase 1, slice 1.4)."""

import hashlib
import json
import shutil
import subprocess

import pytest

import trajflow
from trajflow.provenance import file_fingerprint, run_record, write_record


def test_record_contents_and_json(tmp_path):
    rec = run_record(config={"horizon": 10.0, "story": "constant speed"}, seed=3,
                     data={"dataset": "highD", "recordings": [1, 2]},
                     packages=("numpy", "surely-not-installed-xyz"))  # fmt: skip
    assert rec["trajflow"] == trajflow.__version__
    assert rec["seed"] == 3 and rec["config"]["horizon"] == 10.0
    assert rec["packages"]["numpy"] and rec["packages"]["surely-not-installed-xyz"] is None
    assert "git" not in rec
    out = write_record(rec, tmp_path / "runs" / "rec.json")
    assert json.loads(out.read_text(encoding="utf-8")) == rec
    with pytest.raises(FileExistsError):
        write_record(rec, out)
    write_record(rec, out, overwrite=True)


def test_rejects_non_json_config():
    with pytest.raises(TypeError, match="config"):
        run_record(config={"f": object()})


def test_fingerprint_has_no_directory(tmp_path):
    f = tmp_path / "sub" / "01_tracks.csv"
    f.parent.mkdir()
    f.write_bytes(b"frame,id\n1,1\n")
    fp = file_fingerprint(f, sha256=True)
    assert fp["name"] == "01_tracks.csv" and str(tmp_path) not in json.dumps(fp)
    assert fp["bytes"] == 13 and fp["sha256"] == hashlib.sha256(b"frame,id\n1,1\n").hexdigest()
    assert "sha256" not in file_fingerprint(f)


def test_git_revision_and_dirty_flag(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    run = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True,  # noqa: E731
                                    capture_output=True)  # fmt: skip
    run("init", "-q")
    (tmp_path / "a.txt").write_text("1")
    run("add", "a.txt")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    rev = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True,
                         text=True, check=True).stdout.strip()  # fmt: skip
    g = run_record(repo=tmp_path)["git"]
    assert g == {"available": True, "revision": rev, "dirty": False}
    (tmp_path / "a.txt").write_text("2")
    assert run_record(repo=tmp_path)["git"]["dirty"] is True
    assert run_record(repo=tmp_path / "nowhere")["git"] == {"available": False}
