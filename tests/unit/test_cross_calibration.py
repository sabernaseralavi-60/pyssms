"""trajflow.fitting.cross: leakage-checked splits drive calibration."""

import json

import numpy as np
import pytest

from trajflow.behavior.car_following import IDM, EpisodeData, LeaderInput
from trajflow.fitting import cross_calibrate, episode_design
from trajflow.ml import Custom, GroupCV, LeakageError, LeaveOneGroupOut, TimeForward

TRUE = {"v0": 30.0, "T": 1.2, "s0": 2.5, "a": 1.4, "b": 2.0, "delta": 4.0}


def _episodes(n=6, followers=None):
    out = []
    for k in range(n):
        rng = np.random.default_rng(k)
        t = 30.0 * k + np.arange(0, 20.05, 0.1)
        a = np.repeat(rng.uniform(-1.5, 1.0, size=t.size // 50 + 1), 50)[: t.size]
        v = np.clip(18 + np.cumsum(a) * 0.1, 2.0, 30.0)
        lead = LeaderInput(t, 40 + np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.1)], v)
        s = IDM().simulate(lead, 0.0, 17.0, TRUE)
        f = 100 + k if followers is None else followers[k]
        out.append(EpisodeData(k, f, lead, s.x, s.v, s.gap, s.a))
    return out


def test_episode_design_groups_and_times():
    eps = _episodes(4)
    d = episode_design(eps, recording=[1, 1, 2, 2], dataset="highD")
    assert d.group("vehicle").tolist()[0] == "highD/1/100"
    assert d.protect == ("vehicle", "episode")
    assert d.time.tolist() == [0.0, 30.0, 60.0, 90.0]
    assert d.time_end[0] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        episode_design([])


def test_cross_calibrate_folds_table_record(tmp_path):
    eps = _episodes(6)
    cc = cross_calibrate(
        IDM(),
        eps,
        GroupCV("vehicle", 3),
        optimizer="random",
        budget=30,
        seeds=[0, 1],
        free=["T", "s0"],
        data={"dataset": "synthetic"},
    )
    rows = cc.table()
    assert len(rows) == 3 and all(r["n_train"] == 4 and r["n_test"] == 2 for r in rows)
    assert all(np.isfinite(r["test_rmse_gap"]) for r in rows)
    split = cc.folds[0].result.data["split"]
    assert split["fold"] == 0 and split["sha256"] == cc.splits["sha256"]
    assert cc.folds[0].result.data["dataset"] == "synthetic"
    agg = cc.aggregate()
    assert agg["param_T"]["n"] == 3 and "test_rmse_gap" in agg
    rec = cc.record()
    assert rec["kind"] == "cross_calibration" and len(rec["folds"]) == 3
    json.dumps(rec)
    assert cc.save(tmp_path / "cc.json").exists()


def test_cross_calibrate_refuses_shared_follower_and_supports_transfer_and_time():
    eps = _episodes(4, followers=[7, 7, 8, 9])  # the same follower in episodes 0 and 1
    with pytest.raises(LeakageError, match="vehicle"):
        cross_calibrate(
            IDM(), eps, Custom([([0, 2, 3], [1])], "bad"), optimizer="random", budget=5, free=["T"]
        )
    d = episode_design(eps, recording=[1, 1, 2, 2])
    cc = cross_calibrate(
        IDM(), eps, LeaveOneGroupOut("recording"), d, optimizer="random", budget=5, free=["T"]
    )
    assert [f.test["n_episodes"] for f in cc.folds] == [2, 2]
    eps6 = _episodes(6)
    tf = cross_calibrate(
        IDM(), eps6, TimeForward("vehicle", folds=2), optimizer="random", budget=5, free=["T"]
    )
    assert tf.splits["resampling"]["time_ordered"] is True
    with pytest.raises(ValueError, match="units"):
        cross_calibrate(IDM(), eps6, GroupCV("vehicle", 2), episode_design(eps), budget=5)
