"""trajflow.fitting: objective formulas, counting policy, optimizers, runner and run records."""

import json

import numpy as np
import pytest

from trajflow.behavior.car_following import (
    IDM,
    OVM,
    Comparison,
    EpisodeData,
    Gipps,
    LeaderInput,
    Newell,
    compare,
    simulate_episodes,
)
from trajflow.fitting import (
    BudgetExhausted,
    Composite,
    Objective,
    Problem,
    calibrate,
    episodes_fingerprint,
    evaluate,
    get_optimizer,
    metrics,
)

needs_scipy = pytest.mark.skipif(
    __import__("importlib").util.find_spec("scipy") is None, reason="scipy not installed"
)

TRUE = {"v0": 30.0, "T": 1.2, "s0": 2.5, "a": 1.4, "b": 2.0, "delta": 4.0}


def _leader(seed, dur=40.0, dt=0.1):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur + dt / 2, dt)
    a = np.repeat(rng.uniform(-1.5, 1.0, size=t.size // 50 + 1), 50)[: t.size]
    v = np.clip(18 + np.cumsum(a) * dt, 2.0, 30.0)
    x = 40 + np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]
    return LeaderInput(t, x, v)


def _episodes(model=None, params=None, n=3):
    model = model or IDM()
    out = []
    for k in range(n):
        lead = _leader(k)
        s = model.simulate(lead, 0.0, 17.0, params or TRUE)
        out.append(EpisodeData(k, 100 + k, lead, s.x, s.v, s.gap, s.a))
    return out


def _comp(obs, sim, collided=False):
    t = np.arange(len(obs), dtype=float)
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    z = np.zeros_like(o)
    return Comparison(
        0,
        t,
        {"gap": o, "speed": z, "acceleration": z},
        {"gap": s, "speed": z, "acceleration": z},
        collided,
        np.nan,
    )


# --- step B: batch simulation and comparison --------------------------------------------------


def test_simulate_episodes_and_compare_reproduce_the_truth():
    eps = _episodes()
    sims = simulate_episodes(IDM(), eps, TRUE)
    assert len(sims) == 3 and all(s.provenance == "simulated" for s in sims)
    for e, s in zip(eps, sims, strict=True):
        c = compare(e, s)
        assert c.n_valid("gap") == e.gap.size and np.abs(c.error("gap")).max() < 1e-9
    for m in (Gipps(), Newell(), OVM()):  # model default schemes run
        assert len(simulate_episodes(m, eps)) == 3


def test_compare_rejects_other_grid_and_counts_missing():
    e = _episodes(n=1)[0]
    s = IDM().simulate(_leader(5, dur=10.0), 0.0, 17.0)
    with pytest.raises(ValueError, match="time grid"):
        compare(e, s)
    a = e.a.copy()
    a[:10] = np.nan
    e2 = EpisodeData(e.episode, e.follower, e.leader, e.x, e.v, e.gap, a)
    c = compare(e2, IDM().simulate(e.leader, 0.0, 17.0, TRUE))
    assert c.n_valid("acceleration") == a.size - 10
    with pytest.raises(KeyError):
        c.valid("jerk")


# --- objectives -----------------------------------------------------------------------------


def test_objective_formulas_by_hand():
    c1, c2 = _comp([1, 2, 3], [2, 2, 3]), _comp([4, 4], [4, 7])
    assert Objective()([c1, c2]) == pytest.approx(np.sqrt((1 + 9) / 5))
    assert Objective(metric="mae")([c1, c2]) == pytest.approx(4 / 5)
    assert Objective(metric="nrmse")([c1, c2]) == pytest.approx(np.sqrt(10 / (14 + 32)))
    per = Objective(pooling="episode_mean")([c1, c2])
    assert per == pytest.approx((np.sqrt(1 / 3) + np.sqrt(9 / 2)) / 2)
    pen = Objective(collision_penalty=10.0)([c1, _comp([4, 4], [4, 7], collided=True)])
    assert pen == pytest.approx(np.sqrt(10 / 5) + 5.0)
    assert Objective(metric="nrmse").unit == "-" and Objective(measure="speed").unit == "m/s"


def test_objective_missing_samples_and_errors():
    c = _comp([1, np.nan, 3], [2, 5, np.nan])
    assert Objective()([c]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no valid"):
        Objective()([_comp([np.nan], [1.0])])
    with pytest.raises(ValueError, match="no valid"):
        Objective(pooling="episode_mean")([_comp([np.nan], [1.0])])
    with pytest.raises(ValueError, match="no episodes"):
        Objective()([])
    for bad in ({"measure": "x"}, {"metric": "x"}, {"pooling": "x"}, {"collision_penalty": -1}):
        with pytest.raises(ValueError):
            Objective(**bad)
    assert np.isnan(Objective(metric="nrmse")([_comp([0.0], [1.0])]))


def test_composite_and_metrics():
    c = _comp([1, 2, 3], [2, 2, 3])
    comp = Composite(((Objective(), 2.0), (Objective(metric="mae"), 1.0)))
    assert comp([c]) == pytest.approx(2 * np.sqrt(1 / 3) + 1 / 3)
    assert set(comp.components([c])) == {"rmse_gap", "mae_gap"}
    assert comp.unit == "mixed" and Composite(((Objective(metric="nrmse"), 1.0),)).unit == "-"
    assert [t["weight"] for t in comp.describe()["terms"]] == [2.0, 1.0]
    with pytest.raises(ValueError):
        Composite(())
    with pytest.raises(ValueError):
        Composite(((Objective(), 0.0),))
    m = metrics([c], measures=("gap", "acceleration"))
    assert m["rmse_gap"] == pytest.approx(np.sqrt(1 / 3)) and m["n_episodes"] == 1
    assert np.isnan(m["nrmse_acceleration"]) and m["n_samples_gap"] == 3


# --- problem and counting policy -------------------------------------------------------------


def test_problem_counts_every_call_and_stops_at_budget():
    eps = _episodes(n=1)
    p = Problem(IDM(), eps, Objective(), budget=3, free=["T", "s0"], fixed={"a": 1.4})
    assert p.dim == 2 and p.fixed["a"] == 1.4 and p.fixed["v0"] == IDM().defaults()["v0"]
    p([0.5, 0.5])
    p([0.5, 0.5])  # repeated points count
    p([2.0, -1.0])  # clipped, counts
    with pytest.raises(BudgetExhausted):
        p([0.1, 0.1])
    assert p.n_evals == 3 and len(p.values) == 3 and p.trace.size == 3
    assert np.all(np.diff(p.trace) <= 0) and p.best_value == p.trace[-1]
    u = p.to_unit({"T": 1.6, "s0": 2.0})
    assert p.to_params(u)["T"] == pytest.approx(1.6)


def test_problem_invalid_evaluations_are_counted():
    eps = _episodes(n=1)
    eps[0] = EpisodeData(
        0, 1, eps[0].leader, eps[0].x, eps[0].v, np.full(eps[0].gap.size, np.nan), eps[0].a
    )
    p = Problem(IDM(), eps, Objective(), budget=2, free=["T"])
    assert p(np.array([0.5])) == np.inf and p.n_invalid == 1 and p.best_u is None


@pytest.mark.parametrize(
    "kw",
    [
        {"free": ["nope"]},
        {"free": []},
        {"free": ["T", "T"]},
        {"free": ["T"], "fixed": {"T": 1}},
        {"free": ["T"], "bounds": {"s0": (1, 2)}},
        {"free": ["T"], "bounds": {"T": (0.0, 2.0)}},
        {"free": ["T"], "bounds": {"T": (2.0, 1.0)}},
        {"budget": 0},
    ],
)
def test_problem_rejects_bad_settings(kw):
    args = {"budget": 5, **kw}
    with pytest.raises(ValueError):
        Problem(IDM(), _episodes(n=1), Objective(), **args)
    with pytest.raises(ValueError):
        Problem(IDM(), [], Objective(), budget=5)
    with pytest.raises(ValueError):
        Problem(IDM(), _episodes(n=1), Objective(), budget=5).to_params([0.5])


# --- optimizers and runner ------------------------------------------------------------------


def test_get_optimizer():
    assert get_optimizer("Nelder-Mead").describe()["settings"]["method"] == "Nelder-Mead"
    assert get_optimizer("differential-evolution", popsize=5).settings["popsize"] == 5
    with pytest.raises(KeyError, match="unknown optimizer"):
        get_optimizer("simplex")


@needs_scipy
@pytest.mark.parametrize("opt", ["nelder-mead", "powell", "l-bfgs-b", "differential-evolution"])
def test_known_parameters_are_recovered(opt):
    eps = _episodes(n=2)
    free = ["T", "s0", "a", "b"]
    fixed = {"v0": 30.0, "delta": 4.0}
    res = calibrate(
        IDM(),
        eps,
        optimizer=opt,
        budget=1500,
        seeds=(1,),
        free=free,
        fixed=fixed,
        bounds={"T": (0.5, 2.5), "s0": (0.5, 5.0), "a": (0.3, 3.0), "b": (0.5, 4.0)},
    )
    r = res.best
    assert r.n_evals <= 1500 and r.best_value < 0.05
    assert r.best_params["T"] == pytest.approx(1.2, abs=0.05)
    assert r.best_params["s0"] == pytest.approx(2.5, abs=0.25)


def test_runner_seeds_budget_trace_and_record(tmp_path):
    eps = _episodes(n=2)
    kw = {"optimizer": "random", "budget": 40, "seeds": (3, 4), "free": ["T", "s0"]}
    r1, r2 = calibrate(IDM(), eps, **kw), calibrate(IDM(), eps, **kw)
    assert [r.best_value for r in r1.runs] == [r.best_value for r in r2.runs]  # reproducible
    assert r1.runs[0].start != r1.runs[1].start
    assert all(
        r.n_evals == 40 and r.termination == "budget" and r.trace.size == 40 for r in r1.runs
    )
    s = r1.summary()
    assert s["n_runs"] == 2 and s["n_evals_total"] == 80 and s["terminations"] == {"budget": 2}
    assert s["best_value_min"] == r1.best.best_value
    rec = r1.record()
    json.dumps(rec, allow_nan=True)
    assert rec["kind"] == "calibration" and rec["seeds"] == [3, 4]
    assert rec["config"]["budget"] == 40 and rec["config"]["optimizer"]["name"] == "random"
    assert rec["config"]["objective"]["name"] == "rmse_gap"
    assert rec["data"]["episodes"] == [0, 1] and len(rec["data"]["sha256"]) == 64
    assert "trace" not in r1.record(with_trace=False)["runs"][0]
    path = r1.save(tmp_path / "cal.json")
    assert json.loads(path.read_text("utf-8"))["best"]["seed"] == r1.best.seed


@needs_scipy
def test_runner_defaults_init_converged_and_bad_settings():
    eps = _episodes(n=1)
    res = calibrate(
        IDM(),
        eps,
        optimizer=get_optimizer("nelder-mead", maxfev=30),
        budget=500,
        free=["T"],
        init="defaults",
        data={"split": "train"},
    )
    r = res.best
    assert r.termination == "converged" and r.message and r.n_evals < 500
    assert r.start["T"] == pytest.approx(IDM().defaults()["T"])
    assert res.data["split"] == "train"
    with pytest.raises(ValueError):
        calibrate(IDM(), eps, init="center")
    with pytest.raises(ValueError):
        calibrate(IDM(), eps, seeds=(1, 1))


def test_evaluate_on_held_out_and_fingerprint():
    train, test = _episodes(n=2), _episodes(n=3)[2:]
    out = evaluate(IDM(), test, TRUE, objective=Objective())
    assert out["rmse_gap"] < 1e-9 and out["objective"] < 1e-9 and out["data"]["n_episodes"] == 1
    worse = evaluate(IDM(), test, IDM().defaults())
    assert worse["rmse_gap"] > 0.1
    f1, f2 = episodes_fingerprint(train), episodes_fingerprint(_episodes(n=2))
    assert f1 == f2 and f1["sha256"] != episodes_fingerprint(test)["sha256"]


def test_custom_optimizer_object_is_accepted():
    class Grid:
        name, stochastic, settings = "grid", False, {"n": 5}

        def minimize(self, fun, dim, x0, rng):
            for u in np.linspace(0, 1, 5):
                fun(np.full(dim, u))
            return "grid done"

    res = calibrate(IDM(), _episodes(n=1), optimizer=Grid(), budget=10, free=["T"])
    assert res.best.n_evals == 5 and res.best.message == "grid done"
    assert res.config["optimizer"] == {"name": "grid", "settings": {"n": 5}, "stochastic": False}
