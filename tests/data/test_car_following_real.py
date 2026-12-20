"""Opt-in: every car-following model runs on real highD episodes (``pytest -m data``).

Software behaviour only (finite output of the right shape on observed leaders); no calibration
and no claim about the fit of default parameters. Only counts are asserted.
"""

import os

import numpy as np
import pytest

from trajflow import catalog
from trajflow.behavior.car_following import MODELS, episode_data, get_model
from trajflow.following import episode_table, following_pairs

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))


def test_models_run_on_highd_episodes():
    if not HOME or catalog.dataset_folder("highD", HOME) is None:
        pytest.skip("highD not in PYSSMS_DATA_HOME")
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=("precedingId",))
    pairs = following_pairs(tr, max_step=0.05).longer_than(10.0)
    eps = episode_table(pairs)["episode"][:20]
    assert eps.size == 20
    for e in eps:
        ep = episode_data(pairs, int(e))
        for name in MODELS:
            sim = get_model(name).simulate(ep.leader, ep.x0, ep.v0)
            assert sim.x.shape == ep.x.shape and np.isfinite(sim.x).all()
            assert sim.v.min() >= 0


def test_calibration_runs_on_highd_episodes():
    """Software behaviour only: budget respected, finite record, held-out evaluation runs."""
    import json

    from trajflow.fitting import calibrate, evaluate

    if not HOME or catalog.dataset_folder("highD", HOME) is None:
        pytest.skip("highD not in PYSSMS_DATA_HOME")
    tr = catalog.recording("highD", 1, HOME).read(extra_columns=("precedingId",))
    pairs = following_pairs(tr, max_step=0.05).longer_than(10.0)
    eps = [episode_data(pairs, int(e)) for e in episode_table(pairs)["episode"][:8]]
    train, test = eps[:6], eps[6:]
    res = calibrate(
        get_model("IDM"),
        train,
        optimizer="random",
        budget=30,
        seeds=(0, 1),
        data={"dataset": "highD", "recording": 1, "split": "episodes 0-5 / 6-7"},
    )
    assert all(r.n_evals == 30 for r in res.runs) and np.isfinite(res.best.best_value)
    json.dumps(res.record(with_trace=False), allow_nan=True)
    out = evaluate(get_model("IDM"), test, res.best.best_params)
    assert out["n_episodes"] == 2 and np.isfinite(out["rmse_gap"])


def test_ngsim_and_highd_are_compared_on_one_grid():
    """10 Hz NGSIM and 25 Hz highD: mixing is refused; on one 0.1 s grid the settings match."""
    from trajflow.behavior.car_following import common_grid, grid_step
    from trajflow.fitting import calibrate, compare_settings

    if not HOME or catalog.dataset_folder("highD", HOME) is None:
        pytest.skip("highD not in PYSSMS_DATA_HOME")
    if catalog.dataset_folder("NGSIM", HOME) is None:
        pytest.skip("NGSIM not in PYSSMS_DATA_HOME")
    recs = (
        (catalog.recordings("NGSIM", HOME)[0], {"coordinates": "local"}, "leader_id"),
        (catalog.recording("highD", 1, HOME), {}, "precedingId"),
    )
    sets = []
    for rec, kw, col in recs:  # both readers store the named leader as "leader_id"
        tr = rec.read(extra_columns=(col,), **kw)
        pairs = following_pairs(tr, max_step=1.5 / rec.frame_rate).longer_than(10.0)
        sets.append([episode_data(pairs, int(e)) for e in episode_table(pairs)["episode"][:6]])
    with pytest.raises(ValueError, match="different time steps"):
        grid_step(sets[0] + sets[1])
    ngsim, highd = common_grid(*sets)
    assert grid_step(ngsim + highd) == pytest.approx(0.1)
    kw = {"optimizer": "random", "budget": 20, "seeds": (0,)}
    ra, rb = calibrate(get_model("IDM"), ngsim, **kw), calibrate(get_model("IDM"), highd, **kw)
    assert compare_settings(ra, rb) == {}
    assert np.isfinite(ra.best.best_value) and np.isfinite(rb.best.best_value)
