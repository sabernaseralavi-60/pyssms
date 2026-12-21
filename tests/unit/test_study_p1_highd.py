"""The P1-highD study configuration on a synthetic recording (no restricted data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from trajflow.experiments import compare, load_universe, run

STUDY = Path(__file__).resolve().parents[2] / "studies" / "p1_highd_ssm1d"
sys.path.insert(0, str(STUDY))

import make_universe  # noqa: E402
import p1_highd  # noqa: E402


def _recording(tmp: Path, rid: str = "01", location: int = 3) -> None:
    samples = tmp / "samples"
    data = tmp / "home" / "highD-dataset-v1.0" / "data"
    samples.mkdir(exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    # pair 1-2 closes at 5 m/s from 5 m (TTC1 = 1 s), pair 3-4 opens, pair 5-6 equal speeds
    arr = {"frame": np.arange(4.0), "follower": np.array([1.0, 1, 3, 5]),
           "leader": np.array([2.0, 2, 4, 6]), "gap": np.array([5.0, 5, 30, 40]),
           "v_f": np.array([30.0, 30, 20, 25]), "v_l": np.array([25.0, 25, 25, 25]),
           "a_f": np.zeros(4), "a_l": np.zeros(4)}
    meta = {"version": 1, "rec": rid, "n_sample": 4, "n_pair_frames": 100, "step": 25}
    np.savez(samples / f"{rid}.npz", _meta=np.array(json.dumps(meta)), **arr)
    (data / f"{rid}_recordingMeta.csv").write_text(
        f"id,frameRate,locationId,totalDrivenTime\n1,25,{location},7200\n", encoding="utf-8")


def test_frozen_universe_matches_builder() -> None:
    frozen = load_universe(STUDY / "universe.yaml")
    assert not compare(make_universe.universe(), frozen)["post_hoc"]
    assert len(frozen.specs()) == 44


def test_outcomes_on_synthetic_recording(tmp_path: Path) -> None:
    _recording(tmp_path)
    units, info = p1_highd.units(tmp_path / "home", tmp_path / "samples")
    assert list(units) == ["highD-01"] and info["highD-01"]["site"] == "highD-L3"
    uni = load_universe(STUDY / "universe.yaml")
    res = run(uni, units, p1_highd.evaluate, unit_info=info, frozen=STUDY / "universe.yaml")
    assert res.record["config"]["freeze"]["post_hoc"] is False
    one = res.rows(indicator="ttc1", threshold="L1")  # TTC1 = 1 s < 3 s on two samples
    assert one.values["share"][0] == pytest.approx(0.5)
    assert one.values["events_per_veh_h"][0] == pytest.approx(0.5)  # one pair, 2 veh-h
    assert one.values["tet_s_per_veh_h"][0] == pytest.approx(1.0)  # 2 s / 2 veh-h
    strict = res.rows(indicator="ttc1", threshold="L4")  # 1 s is not < 1 s
    assert strict.values["share"][0] == 0.0


def test_undefined_values_are_not_critical() -> None:
    v = np.array([np.nan, 0.5, 2.0])
    assert p1_highd.critical(v, 1.0, below=True).tolist() == [False, True, False]
    assert p1_highd.critical(v, 1.0, below=False).tolist() == [False, False, True]
