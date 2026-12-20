"""Opt-in checks of the catalogue and the quality report on locally licensed data.

Run with ``pytest -m data tests/data`` and ``PYSSMS_DATA_HOME`` set; never in CI. Nothing is
written; only counts are asserted. The recording counts are those of the full downloads (highD
1.0, inD 1.1, rounD 1.1, exiD 2.1, uniD 1.1, the ten NGSIM periods) and fail on a partial copy.
"""

import os

import pytest

from trajflow import catalog, quality

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))
COUNTS = {"highD": 60, "inD": 33, "rounD": 24, "exiD": 93, "uniD": 13, "NGSIM": 10}


@pytest.fixture(scope="module")
def home():
    if not HOME:
        pytest.skip("PYSSMS_DATA_HOME not set")
    return HOME


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_recordings_listed_and_first_one_reads_cleanly(home, name):
    if catalog.dataset_folder(name, home) is None:
        pytest.skip(f"{name} not in PYSSMS_DATA_HOME")
    recs = catalog.recordings(name, home)
    assert len(recs) == COUNTS[name]
    assert all(r.frame_rate == catalog.DATASETS[name].nominal_frame_rate for r in recs)
    tr = recs[0].read()
    rep = quality.check(tr)
    assert rep.n_rows > 100_000 and rep.ok  # no error-severity issue in the first recording
    assert rep.dt_from == "frame_rate"
