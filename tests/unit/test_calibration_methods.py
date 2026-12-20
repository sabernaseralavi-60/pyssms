import json

import numpy as np
import pytest

import trajflow.behavior.car_following as cf
from trajflow.behavior.car_following import Comparison, EpisodeData
from trajflow.fitting import METRICS, Objective, identifiability, metrics, profile


def _comp(obs, sim):
    t = np.arange(len(obs), dtype=float)
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    z = np.zeros_like(o)
    return Comparison(0, t, {"gap": o, "speed": z, "acceleration": z},
                      {"gap": s, "speed": z, "acceleration": z}, False, np.nan)  # fmt: skip


def test_new_metrics_exact_values():
    c = _comp([10.0, 20.0, 0.05], [11.0, 18.0, 0.05])
    e, o, s = np.array([1.0, -2.0, 0.0]), np.array([10.0, 20.0, 0.05]), np.array([11, 18, 0.05])
    d = np.maximum(np.abs(o), 0.1)
    assert Objective(metric="rmspe")([c]) == pytest.approx(np.sqrt(np.mean((e / d) ** 2)))
    assert Objective(metric="mape")([c]) == pytest.approx(np.mean(np.abs(e / d)))
    assert Objective(metric="theil_u")([c]) == pytest.approx(
        np.sqrt(e @ e) / (np.sqrt(s @ s) + np.sqrt(o @ o)))
    assert Objective(metric="mixed")([c]) == pytest.approx(np.sqrt((e * e / d).sum() / d.sum()))
    assert Objective(metric="nll")([c]) == pytest.approx(1.5 * (1 + np.log(2 * np.pi * 5 / 3)))
    assert Objective(metric="mape", rel_floor=1.0)([c]) == pytest.approx(
        np.mean(np.abs(e / np.maximum(o, 1.0))))
    for m in ("rmspe", "mape", "theil_u", "mixed", "nll"):
        assert Objective(metric=m).unit == "-"
        json.dumps(Objective(metric=m).describe())
    with pytest.raises(ValueError):
        Objective(rel_floor=0.0)


def test_pooling_and_metric_table():
    c1, c2 = _comp([10.0, 12.0], [11.0, 12.0]), _comp([5.0], [4.0])
    pooled = Objective(metric="theil_u")([c1, c2])
    e2, s2, o2 = 2.0, 121 + 144 + 16, 100 + 144 + 25
    assert pooled == pytest.approx(np.sqrt(e2) / (np.sqrt(s2) + np.sqrt(o2)))
    per = Objective(metric="mape", pooling="episode_mean")([c1, c2])
    assert per == pytest.approx(np.mean([0.05, 0.2]))
    out = metrics([c1, c2], measures=("gap",))
    assert {f"{m}_gap" for m in METRICS} <= set(out)
    assert Objective(metric="nll")([_comp([1.0], [1.0])]) == -np.inf  # perfect fit


def _episode(scenario, params, noise, seed=0):
    s = cf.SCENARIOS[scenario](dt=0.1)
    sim = cf.IDM().simulate(s.leader, s.x0, s.v0, params)
    g = sim.gap + np.random.default_rng(seed).normal(0.0, noise, sim.gap.size)
    return EpisodeData(0, 1, s.leader, sim.x, sim.v, g, sim.a)


TRUE = {"T": 1.2, "s0": 2.0, "a": 1.0, "b": 1.5}


def test_identifiability_rich_vs_poor_episode():
    free = ["T", "s0", "a", "b"]
    rich = identifiability(cf.IDM(), [_episode("stop_and_go", TRUE, 0.2)], TRUE, free=free)
    assert rich.positive_definite and np.isfinite(rich.condition_number)
    assert np.allclose(np.diag(rich.correlation), 1.0)
    assert np.allclose(rich.hessian, rich.hessian.T)
    assert np.abs(rich.gradient).max() < 0.5 * np.abs(rich.hessian).max()
    # leader far away: only the free-road parameters act, gap parameters are unidentifiable
    poor = identifiability(cf.IDM(), [_episode("free_start", TRUE, 0.2)], TRUE, free=free)
    assert not poor.positive_definite and poor.condition_number > 1e6
    assert max(abs(poor.sloppiest()[n]) for n in ("T", "s0", "b")) > 0.9
    assert rich.std_errors is None
    json.dumps(rich.as_dict())


def test_identifiability_nll_standard_errors_scale_with_noise():
    se = []
    for noise in (0.1, 0.4):
        ep = _episode("stop_and_go", TRUE, noise, seed=1)
        r = identifiability(cf.IDM(), [ep], TRUE, Objective(metric="nll"), free=["T", "s0"])
        assert r.positive_definite and r.std_errors is not None
        se.append(r.std_errors["T"])
    assert 2.0 < se[1] / se[0] < 8.0  # about 4 at the optimum; evaluated at the true point


def test_identifiability_at_bound_and_checks():
    p = {**TRUE, "s0": 0.0}  # lower bound of s0
    r = identifiability(cf.IDM(), [_episode("stop_and_go", p, 0.2)], p, free=["T", "s0"])
    assert r.at_bound == ("s0",) and np.isnan(r.condition_number)
    with pytest.raises(ValueError):
        identifiability(cf.IDM(), [_episode("stop_and_go", TRUE, 0.2)], TRUE, step=0.5)


def test_profile_finds_true_value():
    ep = _episode("stop_and_go", TRUE, 0.2)
    pr = profile(cf.IDM(), [ep], "T", np.linspace(0.8, 1.6, 5), free=["T", "s0", "a", "b"],
                 budget=150)  # fmt: skip
    assert pr.argmin == pytest.approx(1.2)
    lo, hi = pr.interval(0.05)
    assert lo - 1e-9 <= 1.2 <= hi + 1e-9 and pr.objective.min() == pytest.approx(0.2, rel=0.15)
    assert all(row["T"] == v for row, v in zip(pr.best_params, pr.values, strict=True))
    assert (pr.n_evals <= 150).all() and pr.settings["free"] == ["s0", "a", "b"]
    with pytest.raises(ValueError):
        profile(cf.IDM(), [ep], "nope", [1.0, 2.0])
    with pytest.raises(ValueError):
        pr.interval(-1.0)
