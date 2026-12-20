"""Opt-in: a fair optimizer benchmark on IDM calibration with highD episodes (``pytest -m data``).

Software behaviour only: same budget, seeds and start points for every optimizer; profiles and
ranks are computed. Aggregates only; no claim about which optimizer is better in general.
"""

import os

import numpy as np
import pytest

from trajflow import catalog
from trajflow.behavior.car_following import episode_data, get_model
from trajflow.following import episode_table, following_pairs

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))


def test_optimizer_benchmark_on_highd_calibration():
    pytest.importorskip("scipy")
    from trajflow.fitting import Objective, calibration_problem
    from trajflow.optim import benchmark

    if not HOME or catalog.dataset_folder("highD", HOME) is None:
        pytest.skip("highD not in PYSSMS_DATA_HOME")
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=("precedingId",))
    pairs = following_pairs(tr, max_step=0.05).longer_than(10.0)
    eps = [episode_data(pairs, int(e)) for e in episode_table(pairs)["episode"][:6]]
    probs = [calibration_problem(get_model("IDM"), eps[k : k + 2], Objective(),
                                 free=["v0", "T", "s0", "a", "b"], name=f"IDM pair {k // 2}")
             for k in (0, 2, 4)]  # fmt: skip
    bm = benchmark(probs, ["random", "nelder-mead", "differential-evolution"], budget=150,
                   seeds=(0, 1))  # fmt: skip
    v, keys = bm.final_values()
    assert v.shape == (6, 3) and np.isfinite(v).all()
    for res in bm.results.values():
        starts = [r.runs[0].start for r in res.values()]
        assert all(s == starts[0] for s in starts)
        assert all(r.runs[0].n_evals <= 150 for r in res.values())
    dp = bm.data_profile([10, 25, 1e9], tau=0.1)
    assert dp.shape == (3, 3) and np.all(dp[-1] <= 1)
    rk = bm.ranks()
    print("median best RMSE gap (m):", np.round(np.median(v, axis=0), 3), "ranks:",
          rk["average_ranks"])  # fmt: skip
