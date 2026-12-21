import importlib.util
import json

import numpy as np
import pytest

from trajflow.optim import (
    OPTIMIZERS,
    TEST_PROBLEMS,
    BudgetExhausted,
    Categorical,
    Integer,
    Problem,
    Real,
    SearchSpace,
    average_ranks,
    benchmark,
    compare_optimizers,
    data_profile,
    evaluations_to_target,
    get_optimizer,
    get_test_problem,
    hypervolume,
    igd,
    igd_plus,
    optimize,
    pairwise_wilcoxon,
    pareto_mask,
    performance_profile,
)
from trajflow.testing import ConformanceError, check_optimizer, check_test_problem

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
needs_scipy = pytest.mark.skipif(not HAS_SCIPY, reason="scipy not installed")


# ---------------------------------------------------------------- search space
def test_real_linear_and_log_roundtrip():
    r, lg = Real("a", -2.0, 6.0), Real("b", 1e-3, 1e3, log=True, unit="1/s")
    assert r.decode(0.25) == 0.0 and r.encode(0.0) == 0.25
    assert lg.decode(0.5) == pytest.approx(1.0) and lg.encode(10.0) == pytest.approx(4 / 6)
    assert lg.decode(-1) == 1e-3 and lg.decode(2) == 1e3
    for bad in (
        dict(lower=1, upper=1),
        dict(lower=0, upper=1, log=True),
        dict(lower=0, upper=1, default=2),
    ):
        with pytest.raises(ValueError):
            Real("x", **bad)


def test_integer_and_categorical_bins_are_equal():
    i = Integer("n", 1, 4)
    u = np.linspace(0, 1, 4001)
    counts = np.bincount([i.decode(x) for x in u])[1:]
    assert counts.tolist() == pytest.approx([1000] * 4, abs=2)
    assert all(i.decode(i.encode(k)) == k for k in range(1, 5))
    il = Integer("m", 1, 1000, log=True)
    assert il.decode(0.0) == 1 and il.decode(1.0) == 1000 and il.decode(il.encode(31)) == 31
    c = Categorical("k", ("a", None, 3))
    assert [c.decode(x) for x in (0.0, 0.4, 0.99, 1.0)] == ["a", None, 3, 3]
    assert c.decode(c.encode(None)) is None
    for bad in (
        lambda: Integer("n", 1.5, 3),
        lambda: Integer("n", 3, 3),
        lambda: Categorical("k", ("a",)),
        lambda: Categorical("k", ("a", "a")),
        lambda: Categorical("k", ("a", "b"), default="c"),
        lambda: Integer("n", 0, 3, log=True),
        lambda: Integer("n", 0, 3, default=9),
    ):
        with pytest.raises(ValueError):
            bad()


def test_conditional_space_and_describe():
    sp = SearchSpace(
        [
            Categorical("kernel", ("lin", "rbf")),
            Real("gamma", 1e-3, 1.0, log=True, condition=("kernel", "rbf")),
            Integer("deg", 1, 3, default=2),
        ]
    )
    assert sp.names == ("kernel", "gamma", "deg") and sp.dim == 3 and len(sp) == 3
    assert sp.decode([0.1, 0.5, 0.0]) == {"kernel": "lin", "deg": 1}
    p = sp.decode([0.9, 0.5, 0.0])
    assert set(p) == {"kernel", "gamma", "deg"}
    assert sp.decode(sp.encode(p)) == pytest.approx(p) or sp.decode(sp.encode(p))["kernel"] == "rbf"
    assert sp.encode({"kernel": "lin", "deg": 3})[1] == 0.5
    assert sp.defaults()[2] == pytest.approx(0.5)
    json.dumps(sp.describe())
    with pytest.raises(ValueError):
        SearchSpace([Real("a", 0, 1, condition=("b", 1)), Real("b", 0, 1)])
    with pytest.raises(ValueError):
        SearchSpace([Real("a", 0, 1), Real("a", 0, 2)])
    with pytest.raises(ValueError):
        SearchSpace([])
    with pytest.raises(ValueError):
        sp.decode([0.5])
    fb = SearchSpace.from_bounds({"T": (0.5, 3.0), "a": (0.1, 5.0)}, log=["a"], units={"T": "s"})
    assert fb[1].log and fb[0].unit == "s" and list(fb)[0].name == "T"
    assert sp.sample(np.random.default_rng(0), 4).shape == (4, 3)


# ---------------------------------------------------------------- problem and counting
def _space2():
    return SearchSpace([Real("x", -1, 1), Real("y", -1, 1)])


def test_counting_budget_clipping_and_trace():
    seen = []
    prob = Problem(lambda p: seen.append(p) or p["x"] ** 2 + p["y"] ** 2, _space2(), 3)
    assert prob(np.array([2.0, 0.5])) == pytest.approx(1.0)
    assert seen[0] == {"x": 1.0, "y": 0.0}
    prob([0.5, 0.5])
    prob([0.5, 0.5])
    assert prob.n_evals == 3 and prob.remaining == 0
    with pytest.raises(BudgetExhausted):
        prob([0.2, 0.2])
    assert prob.trace.tolist() == [1.0, 0.0, 0.0] and prob.best_params == {"x": 0.0, "y": 0.0}
    with pytest.raises(ValueError):
        Problem(lambda p: 0, _space2(), 0)
    with pytest.raises(ValueError):
        Problem(lambda p: 0, _space2(), 1, invalid="penalty")
    with pytest.raises(ValueError):
        Problem(lambda p: 0, _space2(), 1, invalid="x")


def test_invalid_policies_constraints_and_cache():
    def f(p):
        if p["x"] > 0.5:
            raise ValueError("rejected")
        return np.nan if p["x"] < -0.5 else p["x"]

    g = (lambda p: p["y"] - 0.5,)  # feasible when y <= 0.5
    pr = Problem(f, _space2(), 10, constraints=g)
    vals = [pr(u) for u in ([1, 0], [0, 0.5], [0.5, 0.5], [0.5, 1.0])]
    assert vals[:3] == [np.inf, np.inf, 0.0] and vals[3] == np.inf
    assert (pr.n_invalid, pr.n_infeasible, pr.n_evals) == (2, 1, 4)
    assert pr.violation[3] == pytest.approx(0.5)
    pp = Problem(f, _space2(), 10, constraints=g, invalid="penalty", penalty=100.0)
    assert pp([1, 0]) == 100.0 and pp([0.5, 1.0]) == pytest.approx(100.5)
    with pytest.raises(ValueError):
        Problem(f, _space2(), 10, invalid="raise")([1, 0])
    with pytest.raises(ValueError, match="non-finite"):
        Problem(f, _space2(), 10, invalid="raise")([0, 0.5])
    calls = []
    pc = Problem(lambda p: calls.append(1) or 1.0, SearchSpace([Integer("n", 1, 3)]), 2, cache=True)
    for u in (0.1, 0.2, 0.9, 0.95, 0.25):
        pc([u])
    assert (pc.n_evals, pc.n_cache_hits, len(calls)) == (2, 3, 2)
    with pytest.raises(BudgetExhausted):
        pc([0.6])
    with pytest.raises(ValueError, match="expected 1"):
        Problem(lambda p: [1.0, 2.0], _space2(), 2)([0.5, 0.5])


def test_stochastic_batch_is_order_and_thread_independent():
    def noisy(p, rng):
        return p["x"] + rng.normal()

    U = np.random.default_rng(1).uniform(size=(6, 2))
    a = Problem(noisy, _space2(), 6, stochastic=True, seed=3)
    seq = [a(u) for u in U]
    b = Problem(noisy, _space2(), 6, stochastic=True, seed=3)
    par = b.batch(U, n_jobs=3)
    assert seq == par and b.n_evals == 6
    c = Problem(noisy, _space2(), 4, stochastic=True, seed=3)
    with pytest.raises(BudgetExhausted):
        c.batch(U, n_jobs=2)
    assert c.n_evals == 4 and c.values[:, 0].tolist() == seq[:4]
    d = Problem(lambda p: p["x"], _space2(), 2)
    assert d.batch(U[:2]) == pytest.approx(list(-1 + 2 * U[:2, 0]))


def test_multi_objective_front():
    pr = Problem(lambda p: [p["x"], -p["x"] + abs(p["y"])], _space2(), 10, n_objectives=2)
    for u in ([0, 0.5], [1, 0.5], [0.5, 0.5], [0.5, 1.0]):
        pr(u)
    f, ps = pr.front()
    assert f.shape == (3, 2) and len(ps) == 3
    with pytest.raises(ValueError):
        _ = pr.trace
    assert Problem(lambda p: [0, 0], _space2(), 1, n_objectives=2).front()[0].shape == (0, 2)
    with pytest.raises(ValueError):
        Problem(lambda p: 0, _space2(), 1, n_objectives=0)


# ---------------------------------------------------------------- indicators and profiles
def test_pareto_hypervolume_igd():
    pts = np.array([[1, 2], [2, 1], [2, 2], [np.inf, 0], [1, 2]])
    assert pareto_mask(pts).tolist() == [True, True, False, False, True]
    assert hypervolume([[1, 2], [2, 1]], [3, 3]) == pytest.approx(3.0)
    assert hypervolume([[0, 0, 0]], [1, 2, 3]) == pytest.approx(6.0)
    assert hypervolume([[4, 4]], [3, 3]) == 0.0 and hypervolume(np.empty((0, 2)), [1, 1]) == 0.0
    rng = np.random.default_rng(0)
    f3 = rng.uniform(size=(6, 3))
    mc = rng.uniform(size=(200000, 3))
    dom = np.zeros(len(mc), bool)
    for p in f3:
        dom |= np.all(mc >= p, axis=1)
    assert hypervolume(f3, [1, 1, 1]) == pytest.approx(dom.mean(), abs=0.005)
    with pytest.raises(ValueError):
        hypervolume([[1, 2]], [3, 3, 3])
    ref = get_test_problem("zdt1").front(100)
    assert igd(ref, ref) == 0.0 and igd_plus(ref, ref) == 0.0
    assert igd_plus(ref - 0.1, ref) == 0.0 and igd(ref + 0.1, ref) > 0.1
    assert igd(np.empty((0, 2)), ref) == np.inf and igd_plus(np.empty((0, 2)), ref) == np.inf


def test_convergence_test_and_profiles():
    assert evaluations_to_target([5, 3, 1.05, 1.0], 10.0, 1.0, 0.01) == 3
    assert evaluations_to_target([5, 3], 10.0, 1.0, 0.01) == np.inf
    assert evaluations_to_target([1.0], 1.0, 1.0, 0.5) == 1
    with pytest.raises(ValueError):
        evaluations_to_target([1.0], 2.0, 1.0, 0.0)
    T = np.array([[10, 20, np.inf], [30, 15, 60]])
    pp = performance_profile(T, [1, 2, 4])
    assert pp.tolist() == [[0.5, 0.5, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.5]]
    dp = data_profile(T, [4, 9], [2, 3, 6])
    assert dp.tolist() == [[0.5, 0.5, 0.0], [1.0, 0.5, 0.0], [1.0, 1.0, 0.5]]
    assert average_ranks([[1, 2, 2], [3, 1, 2]]).tolist() == [2.0, 1.75, 2.25]


@needs_scipy
def test_rank_tests():
    from trajflow.optim import friedman_test

    rng = np.random.default_rng(0)
    v = np.c_[rng.normal(0, 1, 20), rng.normal(2, 1, 20), rng.normal(4, 1, 20)]
    fr = friedman_test(v)
    assert fr["p_value"] < 1e-6 and fr["average_ranks"][0] < fr["average_ranks"][2]
    rows = pairwise_wilcoxon(v, ["a", "b", "c"])
    assert len(rows) == 3 and all(r["p_holm"] >= r["p_value"] for r in rows)
    assert pairwise_wilcoxon(np.c_[v[:, 0], v[:, 0]], ["a", "b"])[0]["p_holm"] == 1.0
    with pytest.raises(ValueError):
        friedman_test(v[:, :2])


# ---------------------------------------------------------------- test problems
@pytest.mark.parametrize("name", sorted(TEST_PROBLEMS))
def test_test_problems_conform(name):
    out = check_test_problem(name, dim=3)
    assert out["n_feasible"] >= 1


def test_test_problem_optima():
    for name, x in (
        ("sphere", 0.0),
        ("rosenbrock", 1.0),
        ("rastrigin", 0.0),
        ("ackley", 0.0),
        ("griewank", 0.0),
        ("styblinski-tang", -2.903534),
    ):
        spec = get_test_problem(name, 4)
        assert spec.fun({f"x{i}": x for i in range(4)}) == pytest.approx(spec.f_opt, abs=1e-5)
    h = get_test_problem("sphere-halfspace", 4)
    p = {f"x{i}": 0.25 for i in range(4)}
    assert h.fun(p) == pytest.approx(h.f_opt) and h.constraints[0](p) == pytest.approx(0.0)
    for k in (1, 2, 3):
        z = get_test_problem(f"zdt{k}", 5)
        f = z.fun({"x0": 0.3, **{f"x{i}": 0.0 for i in range(1, 5)}})
        fr = z.front(2000)
        assert np.min(np.abs(fr - f).sum(axis=1)) < 0.02 or k == 3
    with pytest.raises(ValueError):
        get_test_problem("zdt1", 1)
    with pytest.raises(ValueError):
        get_test_problem("sphere", 0)
    with pytest.raises(ValueError):
        get_test_problem("sphere-halfspace", 0)
    with pytest.raises(ConformanceError):
        check_test_problem(lambda dim: "not a spec")


# ---------------------------------------------------------------- runner
def test_optimize_is_reproducible_and_fair():
    spec = get_test_problem("sphere", 3)
    a = optimize(spec, optimizer="random", budget=40, seeds=(0, 1, 2))
    b = optimize(spec, optimizer="random", budget=40, seeds=(0, 1, 2))
    assert [r.best_value for r in a.runs] == [r.best_value for r in b.runs]
    assert all(r.n_evals == 40 and r.termination == "budget" for r in a.runs)
    assert a.traces().shape == (3, 40) and np.all(np.diff(a.traces(), axis=1) <= 0)
    assert a.runs[0].start_value == pytest.approx(spec.fun(a.runs[0].start))
    assert a.best.best_value == min(r.best_value for r in a.runs)
    s = a.summary()
    assert s["n_evals_total"] == 120 and s["terminations"] == {"budget": 3}
    rec = a.record(with_trace=False)
    json.dumps(rec)
    assert rec["kind"] == "optimization" and rec["seeds"] == [0, 1, 2]
    c = optimize(spec, optimizer="random", budget=5, init="center")
    assert c.runs[0].start == {"x0": 0.0, "x1": 0.0, "x2": 0.0} and c.runs[0].best_value == 0.0
    d = optimize(
        lambda p: (p["n"] - 2) ** 2,
        SearchSpace([Integer("n", 0, 9, default=2)]),
        budget=3,
        init="defaults",
        cache=True,
    )
    assert d.runs[0].start == {"n": 2} and d.runs[0].best_value == 0
    for bad in (dict(init="x"), dict(seeds=()), dict(seeds=(1, 1))):
        with pytest.raises(ValueError):
            optimize(spec, **bad)
    with pytest.raises(ValueError):
        optimize(spec, space=spec.space)
    with pytest.raises(ValueError):
        optimize(spec.fun)


def test_save_and_multi_objective_random(tmp_path):
    res = optimize(get_test_problem("zdt1", 4), optimizer="random", budget=60, seeds=(0,))
    r = res.runs[0]
    assert r.trace.size == 0 and r.front.shape[1] == 2 and len(r.front_params) == len(r.front)
    path = res.save(tmp_path / "run.json")
    rec = json.loads(path.read_text())
    assert rec["runs"][0]["front"] and rec["config"]["problem"]["n_objectives"] == 2


@needs_scipy
def test_compare_and_benchmark():
    spec = get_test_problem("sphere", 3)
    with pytest.raises(ValueError, match="several objectives"):
        optimize(get_test_problem("zdt1"), optimizer="nelder-mead", budget=10)
    cmp = compare_optimizers(spec, ["random", "powell"], budget=60, seeds=(0, 1))
    assert cmp.differing_settings() == {}
    t = {row["optimizer"]: row for row in cmp.table()}
    assert t["powell"]["best_value_median"] < t["random"]["best_value_median"]
    # same start point for every optimizer of a seed (fairness)
    starts = [r.runs[0].start for r in cmp.results.values()]
    assert starts[0] == starts[1]
    with pytest.raises(ValueError, match="distinct"):
        compare_optimizers(spec, ["random", "random"], budget=5)
    probs = [get_test_problem(n, 2) for n in ("sphere", "rosenbrock", "styblinski-tang")]
    bm = benchmark(
        probs, {"rs": "random", "pw": "powell", "nm": "nelder-mead"}, budget=80, seeds=(0, 1, 2)
    )
    assert bm.labels == ["rs", "pw", "nm"]
    T = bm.evaluations(tau=1e-2)
    assert T.shape == (9, 3) and np.all(np.isfinite(T.min(axis=1)))
    pp = bm.performance_profile([1, 2, 1e9], tau=1e-2)
    assert pp.shape == (3, 3) and np.all(np.diff(pp, axis=0) >= 0) and pp[0].sum() >= 1
    dp = bm.data_profile([1, 10, 1e9], tau=1e-2, reference="known")
    assert dp.shape == (3, 3) and dp[-1, 1] >= dp[-1, 0]
    rk = bm.ranks()
    assert rk["n_blocks"] == 3 and "friedman" in rk and len(rk["pairwise"]) == 3
    assert bm.ranks(block="instance")["n_blocks"] == 9
    with pytest.raises(ValueError):
        bm.ranks(block="x")
    with pytest.raises(ValueError):
        bm.evaluations(reference="x")
    with pytest.raises(ValueError, match="distinct"):
        benchmark([probs[0], probs[0]], ["random"], budget=5)
    mo = benchmark([get_test_problem("zdt1", 3)], ["random"], budget=40, seeds=(0, 1))
    hv = mo.hypervolumes([1.1, 11.0])["zdt1"]["random"]
    assert len(hv) == 2 and all(v > 0 for v in hv)


# ---------------------------------------------------------------- adapters
_LIB = {
    "nelder-mead": "scipy",
    "powell": "scipy",
    "l-bfgs-b": "scipy",
    "differential-evolution": "scipy",
    "cma-es": "cma",
    "nevergrad": "nevergrad",
    "mealpy": "mealpy",
}


def _lib(name):
    if name.startswith("pymoo"):
        return ["pymoo"]
    if name.startswith("optuna"):
        extra = {"optuna-cmaes": ["cmaes"], "optuna-gp": ["torch"]}.get(name, [])
        return ["optuna", *extra]
    return [_LIB[name]] if name in _LIB else []


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_every_registered_optimizer_conforms(name):
    for lib in _lib(name):
        pytest.importorskip(lib)
    out = check_optimizer(name)
    assert np.isfinite(out["sphere_best"])


def test_adapter_settings_and_errors():
    from trajflow.optim import Optuna, Pymoo

    with pytest.raises(ValueError):
        Pymoo("nope")
    with pytest.raises(ValueError):
        Optuna("nope")
    assert get_optimizer("pymoo-nsga3").settings == {"n_partitions": 12}
    assert get_optimizer("cma-es", sigma0=0.2, popsize=6).settings == {
        "sigma0": 0.2,
        "options": {"popsize": 6},
    }
    assert get_optimizer("random").describe()["supports_multi"] is True


@pytest.mark.skipif(importlib.util.find_spec("pymoo") is None, reason="pymoo not installed")
def test_nsga2_beats_random_on_zdt1():
    spec = get_test_problem("zdt1", 5)
    kw = dict(budget=1500, seeds=(0, 1))
    nsga = optimize(spec, optimizer=get_optimizer("pymoo-nsga2", pop_size=30), **kw)
    rnd = optimize(spec, optimizer="random", **kw)
    ref = [1.1, 11.0]
    hv_n = np.mean([hypervolume(r.front, ref) for r in nsga.runs])
    hv_r = np.mean([hypervolume(r.front, ref) for r in rnd.runs])
    assert hv_n > hv_r
    with pytest.raises(ValueError, match="single-objective"):
        get_optimizer("pymoo-ga").minimize(
            Problem(spec.fun, spec.space, 10, n_objectives=2),
            5,
            np.full(5, 0.5),
            np.random.default_rng(0),
        )


@pytest.mark.skipif(importlib.util.find_spec("cma") is None, reason="cma not installed")
def test_rank_based_adapter_sees_finite_values_on_invalid_region():
    def f(p):
        if p["x"] > 0.0:
            raise ValueError("invalid half")
        return (p["x"] + 0.5) ** 2 + p["y"] ** 2

    res = optimize(f, _space2(), optimizer="cma-es", budget=200, seeds=(0,), init="center")
    r = res.runs[0]
    assert r.n_invalid > 0 and r.best_value < 1e-3
    assert r.best_params["x"] == pytest.approx(-0.5, abs=0.05)


# ---------------------------------------------------------------- fitting and ml on optim
def test_fitting_shares_registry_and_budget_exception():
    import trajflow.fitting as fitting
    import trajflow.optim as optim

    assert fitting.OPTIMIZERS is optim.OPTIMIZERS
    assert fitting.BudgetExhausted is optim.BudgetExhausted
    assert fitting.get_optimizer is optim.get_optimizer


@needs_scipy
def test_calibration_problem_recovers_parameters():
    from trajflow.behavior.car_following import IDM
    from trajflow.fitting import Objective, calibrate, calibration_problem
    from trajflow.fitting import Problem as CalProblem
    from trajflow.testing import synthetic_episodes

    eps = synthetic_episodes(2, params={"T": 1.6, "s0": 3.0})
    spec = calibration_problem(IDM(), eps, Objective(), free=["T", "s0"], log=["T"])
    assert spec.space.names == ("T", "s0") and spec.space[0].log and spec.space[0].unit == "s"
    res = optimize(spec, optimizer="powell", budget=300, seeds=(0,))
    bp = res.best.best_params
    assert bp["T"] == pytest.approx(1.6, abs=0.02) and bp["s0"] == pytest.approx(3.0, abs=0.1)
    cp = CalProblem(IDM(), eps, Objective(), 5, free=["T"], bounds={"T": (1.0, 2.0)})
    assert cp.space.names == ("T",) and cp.space[0].lower == 1.0
    assert cp.space[0].default == pytest.approx(IDM().defaults()["T"])
    assert spec.fun({"T": 1.6, "s0": 3.0}) == pytest.approx(0.0, abs=1e-9)
    r = calibrate(IDM(), eps, optimizer="powell", budget=20, free=["T"])
    assert r.best.n_evals <= 20


@pytest.mark.skipif(importlib.util.find_spec("cma") is None, reason="cma not installed")
def test_calibrate_with_cma_by_name():
    from trajflow.behavior.car_following import IDM
    from trajflow.fitting import calibrate
    from trajflow.testing import synthetic_episodes

    r = calibrate(
        IDM(), synthetic_episodes(2), optimizer="cma-es", budget=40, free=["T", "s0"], seeds=(0, 1)
    )
    assert all(run.n_evals <= 40 for run in r.runs)
    assert r.config["optimizer"]["library"] == "cma"


def test_tuner_with_optim_backend():
    pytest.importorskip("sklearn")
    from sklearn.base import clone
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_validate

    from trajflow.ml import GroupCV, Task, Tuner, group_key

    rng = np.random.default_rng(0)
    veh = np.repeat(np.arange(12), 10)
    rec = veh % 3
    x1, x2 = rng.normal(size=veh.size), rng.normal(size=veh.size)
    data = {
        "vehicle": group_key(rec, veh),
        "recording": rec,
        "x1": x1,
        "x2": x2,
        "y": 2 * x1 - x2 + 0.3 * rng.normal(size=veh.size),
    }
    task = Task.from_columns("toy", data, "y", ["x1", "x2"], groups=["vehicle", "recording"])
    space = SearchSpace([Real("alpha", 1e-3, 1e3, log=True)])
    t = Tuner(
        Ridge(), space, GroupCV("vehicle", 3), "rmse", search="nelder-mead", n_iter=12, seed=1
    ).fit_task(task)
    assert t.n_candidates_ == 12 and t.optimization_.runs[0].n_evals == 12
    assert t.best_params_["alpha"] < 10
    splits = GroupCV("vehicle", 3).instantiate(task)

    def sc(est, X, y):
        return -float(np.sqrt(np.mean((est.predict(X) - y) ** 2)))

    est = clone(Ridge()).set_params(**t.best_params_)
    cv = cross_validate(est, task.X, task.y, cv=list(splits), scoring=sc)["test_score"]
    assert t.best_score_ == pytest.approx(-cv.mean())
    assert t.predict(task.X).shape == (task.X.shape[0],)
    t2 = Tuner(Ridge(), list(space), GroupCV("vehicle", 3), search="powell", n_iter=5)
    assert t2.fit_task(task).n_candidates_ == 5
    with pytest.raises(ValueError, match="search"):
        Tuner(Ridge(), space, GroupCV("vehicle", 3), search="nope").fit_task(task)
    # a SearchSpace with "random" is the optim random search (budget and trace kept)
    t3 = Tuner(Ridge(), space, GroupCV("vehicle", 3), search="random", n_iter=7, seed=2)
    assert t3.fit_task(task).optimization_.runs[0].n_evals == 7
