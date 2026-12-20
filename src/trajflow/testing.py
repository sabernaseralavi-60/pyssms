"""Conformance checks for extensions: run them in the test suite of a new component.

A researcher who adds a car-following model, a resampling strategy, an optimizer, a measure or a
calibration objective calls the matching check, for instance in a pytest test::

    from trajflow.testing import check_car_following_model

    def test_my_model():
        check_car_following_model(MyModel)

Each check raises :class:`ConformanceError` (an ``AssertionError``) with the first contract
that fails, and otherwise returns a short report of what was checked. The checks test the
contract trajflow relies on (shapes, finiteness, determinism, parameter handling, budget,
serialisable descriptions, leakage rules), not the scientific validity of the component.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = [
    "ConformanceError",
    "check_car_following_model",
    "check_cf_scenario",
    "check_choice_model",
    "check_decision_rule",
    "check_distribution",
    "check_energy_model",
    "check_estimand",
    "check_fd_model",
    "check_gap_estimator",
    "check_gap_extractor",
    "check_lateral_profile",
    "check_measure",
    "check_objective",
    "check_optimizer",
    "check_test_problem",
    "check_wave_speed_estimator",
    "check_resampling",
    "synthetic_choices",
    "synthetic_design",
    "synthetic_drive_cycle",
    "synthetic_experiment",
    "synthetic_episodes",
    "synthetic_fd_points",
    "synthetic_gaps",
    "synthetic_nested_choices",
    "synthetic_overtaking",
    "synthetic_lane_drop",
    "synthetic_merge",
    "synthetic_panel_choices",
    "synthetic_stream",
    "synthetic_wave_field",
    "synthetic_yield_site",
]


class ConformanceError(AssertionError):
    """An extension breaks the contract trajflow relies on."""


def _require(cond: Any, msg: str) -> None:
    if not cond:
        raise ConformanceError(msg)


def _json(obj: Any, what: str) -> None:
    try:
        json.dumps(obj, allow_nan=True)
    except (TypeError, ValueError) as err:
        raise ConformanceError(f"{what} is not JSON-serialisable: {err}") from None


def _leader(seed: int, dt: float, dur: float = 30.0) -> Any:
    from trajflow.behavior.car_following import LeaderInput

    rng = np.random.default_rng(seed)
    t = 100.0 * seed + np.arange(0, dur + dt / 2, dt)
    steps = max(int(round(5.0 / dt)), 1)
    a = np.repeat(rng.uniform(-2.0, 1.0, size=t.size // steps + 1), steps)[: t.size]
    v = np.clip(20 + np.cumsum(a) * dt, 0.0, 32.0)
    x = 45 + np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]
    return LeaderInput(t, x, v)


def synthetic_episodes(n: int = 4, dt: float = 0.1, model: Any = None,
                       params: Any = None) -> list[Any]:  # fmt: skip
    """Episodes of a follower simulated by ``model`` (default IDM) behind varied leaders."""
    from trajflow.behavior.car_following import IDM, EpisodeData

    m = model or IDM()
    out = []
    for k in range(n):
        lead = _leader(k, dt)
        s = m.simulate(lead, 0.0, 18.0, params)
        out.append(EpisodeData(k, 100 + k, lead, s.x, s.v, s.gap, s.a))
    return out


def synthetic_design(n_vehicles: int = 12, per: int = 5) -> Any:
    """Design with groups ``vehicle`` (unique), ``recording``, ``site``, ``dataset`` and times."""
    from trajflow.ml import Design, group_key

    veh = np.repeat(np.arange(n_vehicles), per)
    rec = veh % 4
    site = np.where(rec < 2, "A", "B")
    t = veh * 10.0 + np.tile(np.arange(per), n_vehicles)
    return Design(
        veh.size,
        {
            "vehicle": group_key(rec, veh),
            "recording": rec,
            "site": site,
            "dataset": np.where(site == "A", "d1", "d2"),
        },
        t,
        t + 0.5,
    )


def check_car_following_model(model: Any) -> dict[str, Any]:
    """Check a car-following model class (or instance) against the model contract.

    Structure (:func:`~trajflow.behavior.car_following.validate_model_class`); parameter handling
    (defaults accepted, unknown names and out-of-bound values refused); ``describe``
    serialisable; simulation at the defaults and at the lower and upper corners of the bounds on
    a 0.1 s and a 0.04 s grid (finite, right shapes, speeds ``>= 0``, ``gap = x_rear - x``,
    ``provenance = "simulated"``, complete parameters, deterministic); a vectorised
    ``acceleration`` for acceleration models; a short calibration and evaluation run.
    """
    from trajflow.behavior.car_following import validate_model_class
    from trajflow.fitting import calibrate, evaluate

    cls: Any = model if isinstance(model, type) else type(model)
    try:
        validate_model_class(cls)
    except (TypeError, ValueError) as err:
        raise ConformanceError(str(err)) from None
    inst = cls()
    d = inst.describe()
    _json(d, "describe()")
    defaults = cls.defaults()
    _require(cls.check(None) == defaults, "check(None) must return the defaults")
    try:
        cls.check({"__not_a_parameter__": 1.0})
        raise ConformanceError("check() must refuse unknown parameter names with KeyError")
    except KeyError:
        pass
    for p in cls.params:
        if np.isfinite(p.upper):
            try:
                cls.check({p.name: p.upper + 1.0 + abs(p.upper)})
                raise ConformanceError(f"check() must refuse {p.name} above its upper bound")
            except ValueError:
                pass
    corners = {"defaults": defaults,
               "lower": {p.name: p.lower for p in cls.params},
               "upper": {p.name: p.upper for p in cls.params}}  # fmt: skip
    n_sims = 0
    for dt in (0.1, 0.04):
        lead = _leader(1, dt)
        for label, par in corners.items():
            s1 = inst.simulate(lead, 0.0, 18.0, par)
            s2 = inst.simulate(lead, 0.0, 18.0, par)
            n_sims += 2
            where = f"simulate at {label}, dt={dt}"
            for name in ("x", "v", "a", "gap"):
                arr = np.asarray(getattr(s1, name))
                _require(arr.shape == lead.t.shape, f"{where}: {name} has shape {arr.shape}")
                _require(np.isfinite(arr).all(), f"{where}: {name} not finite")
                _require(np.array_equal(arr, getattr(s2, name)), f"{where}: not deterministic")
            _require((np.asarray(s1.v) >= 0).all(), f"{where}: negative speed")
            _require(np.allclose(s1.gap, lead.x_rear - s1.x, atol=1e-9),
                     f"{where}: gap must equal x_rear - x")  # fmt: skip
            _require(s1.provenance == "simulated", f"{where}: provenance must be 'simulated'")
            _require(dict(s1.params) == cls.check(par), f"{where}: params must be complete")
    if cls.update == "acceleration":
        g, v, vl = np.linspace(5, 60, 5), np.linspace(0, 30, 5), np.linspace(30, 0, 5)
        acc = inst.acceleration(g, v, vl)
        _require(np.shape(acc) == (5,) and np.isfinite(acc).all(),
                 "acceleration() must be vectorised and finite")  # fmt: skip
    eps = synthetic_episodes(2)
    res = calibrate(inst, eps, optimizer="random", budget=5, seeds=(0,))
    _require(res.best.n_evals == 5, "calibration must use exactly its budget")
    ev = evaluate(inst, eps, res.best.best_params)
    _require(np.isfinite(ev["rmse_gap"]), "evaluate() must give a finite gap RMSE")
    return {"model": cls.name, "update": cls.update, "n_params": len(cls.params),
            "n_simulations": n_sims}  # fmt: skip


def check_cf_scenario(factory: Any) -> dict[str, Any]:
    """Check a car-following scenario factory (``(dt=0.1) -> Scenario``).

    It must return a :class:`~trajflow.behavior.car_following.Scenario` with a name, a
    :class:`~trajflow.behavior.car_following.LeaderInput` on the requested step (0.1 s and
    0.04 s), a finite initial state with ``v0 >= 0`` and a positive initial gap, leader speeds
    ``>= 0``, be deterministic, and run with every built-in model.
    """
    from trajflow.behavior.car_following import MODELS, LeaderInput, Scenario, scenario_metrics

    _require(callable(factory), "a scenario factory must be callable")
    for dt in (0.1, 0.04):
        sc = factory(dt=dt)
        _require(isinstance(sc, Scenario), "the factory must return a Scenario")
        _require(bool(sc.name), "the scenario needs a name")
        _require(isinstance(sc.leader, LeaderInput), "leader must be a LeaderInput")
        _require(abs(sc.leader.dt - dt) <= 1e-9 * dt, f"the grid step must be dt = {dt}")
        _require(np.isfinite([sc.x0, sc.v0]).all() and sc.v0 >= 0, "x0, v0 finite, v0 >= 0")
        _require(sc.leader.x_rear[0] - sc.x0 > 0, "the initial gap must be > 0")
        _require(bool((sc.leader.v >= 0).all()), "leader speeds must be >= 0")
        again = factory(dt=dt)
        _require(np.array_equal(sc.leader.x_rear, again.leader.x_rear) and
                 (sc.x0, sc.v0) == (again.x0, again.v0), "the factory must be deterministic")
        _json(sc.settings, "settings")
    rows = []
    for name in MODELS:
        m = MODELS[name]()
        rows.append(scenario_metrics(m.simulate(sc.leader, sc.x0, sc.v0), sc.leader))
    return {"scenario": sc.name, "models_run": len(rows)}


def check_resampling(resampling: Any, design: Any = None) -> dict[str, Any]:
    """Check a resampling strategy: label, determinism, leakage rules, serialisable records.

    Instantiates the strategy twice on ``design`` (default :func:`synthetic_design`): the
    fingerprints must agree, every fold must pass :func:`~trajflow.ml.check_splits`, the
    description must be serialisable and every fold non-empty.
    """
    from trajflow.ml import LeakageError, Resampling

    _require(isinstance(resampling, Resampling), "a strategy must subclass trajflow.ml.Resampling")
    d = design if design is not None else synthetic_design()
    label = resampling.label
    _require(isinstance(label, str) and label, "label must be a non-empty string")
    try:
        s1, s2 = resampling.instantiate(d), resampling.instantiate(d)
    except LeakageError as err:
        raise ConformanceError(f"the strategy leaks: {err}") from None
    _require(len(s1) >= 1, "at least one fold")
    _require(s1.fingerprint() == s2.fingerprint(), "folds must be deterministic")
    _json(s1.describe(d), "Splits.describe()")
    return {"label": label, "n_folds": len(s1), "sha256": s1.fingerprint()}


def check_optimizer(optimizer: Any) -> dict[str, Any]:
    """Check an optimizer object (or registered name) against :class:`~trajflow.fitting.Optimizer`.

    Members present; settings serialisable; on a small calibration it stays within the budget,
    finds a finite value, and repeats exactly with the same seed.
    """
    from trajflow.behavior.car_following import IDM
    from trajflow.fitting import calibrate, get_optimizer

    opt = get_optimizer(optimizer) if isinstance(optimizer, str) else optimizer
    for m in ("name", "stochastic", "settings", "minimize"):
        _require(hasattr(opt, m), f"optimizer lacks {m!r}")
    _json(dict(opt.settings), "settings")
    eps = synthetic_episodes(2)
    kw: dict[str, Any] = {"optimizer": opt, "budget": 15, "seeds": (0, 1), "free": ["T", "s0"]}
    r1, r2 = calibrate(IDM(), eps, **kw), calibrate(IDM(), eps, **kw)
    for a, b in zip(r1.runs, r2.runs, strict=True):
        _require(a.n_evals <= 15, f"run used {a.n_evals} evaluations for a budget of 15")
        _require(np.isfinite(a.best_value), "no finite objective value found")
        _require(a.best_value == b.best_value, "the same seed must give the same result")
    _json(r1.record(with_trace=False), "calibration record")
    from trajflow.optim import get_test_problem, optimize

    okw: dict[str, Any] = {"optimizer": opt, "budget": 30, "seeds": (0, 1)}
    o1, o2 = (optimize(get_test_problem("sphere", 3), **okw) for _ in range(2))
    for c, d in zip(o1.runs, o2.runs, strict=True):
        _require(c.n_evals <= 30, f"optim run used {c.n_evals} evaluations for a budget of 30")
        _require(np.isfinite(c.best_value), "no finite value on the sphere")
        _require(c.best_value == d.best_value, "the same seed must give the same result (optim)")
    _json(o1.record(with_trace=False), "optimization record")
    out = {"optimizer": opt.name, "best_value": r1.best.best_value,
           "sphere_best": o1.best.best_value}  # fmt: skip
    if getattr(opt, "supports_multi", False):
        m1, m2 = (optimize(get_test_problem("zdt1", 3), **{**okw, "budget": 60})
                  for _ in range(2))  # fmt: skip
        for c, d in zip(m1.runs, m2.runs, strict=True):
            _require(c.front.shape[0] >= 1 and c.front.shape[1] == 2, "empty or malformed front")
            _require(np.array_equal(c.front, d.front), "the same seed must give the same front")
        out["zdt1_front_size"] = int(m1.runs[0].front.shape[0])
    return out


def check_test_problem(factory: Any, dim: int = 3) -> dict[str, Any]:
    """Check a test-problem factory (or registered name) of :data:`trajflow.optim.TEST_PROBLEMS`.

    It returns a :class:`~trajflow.optim.ProblemSpec` with a serialisable description; the
    objective gives ``n_objectives`` finite values on random feasible points, deterministically;
    a known ``f_opt`` is not above any sampled value; a front has ``n_objectives`` columns.
    """
    from trajflow.optim import TEST_PROBLEMS, ProblemSpec

    spec = (TEST_PROBLEMS[factory] if isinstance(factory, str) else factory)(dim=dim)
    _require(isinstance(spec, ProblemSpec), "a factory must return a ProblemSpec")
    _json(spec.describe(), "describe()")
    rng = np.random.default_rng(0)
    vals = []
    for u in rng.uniform(size=(20, spec.space.dim)):
        p = spec.space.decode(u)
        if any(float(g(p)) > 0 for g in spec.constraints):
            continue
        args = (p, np.random.default_rng(1)) if spec.stochastic else (p,)
        f1, f2 = (np.atleast_1d(np.asarray(spec.fun(*args), float)) for _ in range(2))
        _require(f1.size == spec.n_objectives, "wrong number of objective values")
        _require(np.all(np.isfinite(f1)), "non-finite objective value")
        _require(np.array_equal(f1, f2), "the objective must be deterministic for a fixed rng")
        vals.append(f1)
    _require(vals, "no feasible point among 20 random points")
    v = np.array(vals)
    if spec.f_opt is not None:
        _require(spec.n_objectives == 1 and spec.f_opt <= v.min() + 1e-9,
                 "f_opt is above a sampled value")  # fmt: skip
    if spec.front is not None:
        fr = np.asarray(spec.front(50), float)
        _require(fr.ndim == 2 and fr.shape[1] == spec.n_objectives, "malformed front")
    return {"problem": spec.name, "n_feasible": len(vals), "min_value": v.min(axis=0).tolist()}


def check_measure(measure: Any) -> dict[str, Any]:
    """Check a :class:`~trajflow.ml.Measure`: kind, finite and deterministic values."""
    from trajflow.ml import Measure

    _require(isinstance(measure, Measure), "a measure must be a trajflow.ml.Measure")
    _json(measure.describe(), "describe()")
    rng = np.random.default_rng(0)
    if measure.kind == "regression":
        y = rng.normal(size=40)
        args: tuple[Any, ...] = (y, y + rng.normal(size=40), None)
    else:
        cl = np.array(["a", "b"])
        y = cl[rng.integers(0, 2, 40)]
        p = rng.uniform(0.05, 0.95, 40)
        pred = np.column_stack([1 - p, p]) if measure.proba else cl[(p > 0.5).astype(int)]
        args = (y, pred, cl)
    v1, v2 = measure(*args), measure(*args)
    _require(np.isfinite(v1), "value must be finite")
    _require(v1 == v2, "value must be deterministic")
    return {"measure": measure.name, "value": v1}


def check_objective(objective: Callable[..., float]) -> dict[str, Any]:
    """Check a calibration objective: callable on comparisons, finite, serialisable ``describe``,
    and not larger for the true parameters than for perturbed ones.
    """  # noqa: D205
    from trajflow.behavior.car_following import IDM, compare, simulate_episodes

    _require(callable(objective), "an objective must be callable on comparisons")
    _require(hasattr(objective, "describe"), "an objective needs describe() for run records")
    _json(objective.describe(), "describe()")  # type: ignore[attr-defined]
    eps = synthetic_episodes(2)
    vals = []
    for par in ({}, {"T": 2.2, "s0": 4.0}):
        sims = simulate_episodes(IDM(), eps, par)
        vals.append(float(objective([compare(e, s) for e, s in zip(eps, sims, strict=True)])))
    _require(np.isfinite(vals).all(), "values must be finite")
    _require(vals[0] <= vals[1], "a perfect fit must not score worse than a poor one")
    return {"perfect": vals[0], "perturbed": vals[1]}


def synthetic_choices(beta: Any = (-0.8, 0.5), n: int = 3000, seed: int = 0) -> Any:
    """Choice data with known coefficients: attributes ``x1``, ``x2`` (generic) and the
    constants of ``left`` and ``right`` (``stay`` is the reference); choice sets vary (a lane
    may be missing), choosers repeat (``group``). Returns ``(data, true_coefficients)``.
    """  # noqa: D205
    from trajflow.behavior.lane_change import ChoiceData

    rng = np.random.default_rng(seed)
    b = np.r_[np.asarray(beta, float), -1.0, -1.5]
    rows: dict[str, list[Any]] = {k: [] for k in ("s", "alt", "x1", "x2", "ch", "g")}
    for s in range(n):
        alts = ["stay"] + [a for a in ("left", "right") if rng.random() > 0.2]
        x = rng.normal(size=(len(alts), 2))
        u = (x @ b[:2] + np.array([{"stay": 0, "left": b[2], "right": b[3]}[a] for a in alts])
             + rng.gumbel(size=len(alts)))  # fmt: skip
        c = int(np.argmax(u))
        for j, a in enumerate(alts):
            for key, val in (("s", s), ("alt", a), ("x1", x[j, 0]), ("x2", x[j, 1]),
                             ("ch", j == c), ("g", s // 5)):  # fmt: skip
                rows[key].append(val)
    data = ChoiceData.from_columns(rows, "s", "alt", "ch", ["x1", "x2"], reference="stay",
                                   group="g")  # fmt: skip
    return data, dict(zip(data.names, b, strict=True))


def _choice_sets(n: int, rng: Any, group_size: int = 5) -> dict[str, Any]:
    """Rows of ``n`` situations: ``stay`` always, ``left``/``right`` each with probability 0.8."""
    rows: dict[str, list[Any]] = {k: [] for k in ("s", "alt", "x1", "x2", "g")}
    for s in range(n):
        alts = ["stay"] + [a for a in ("left", "right") if rng.random() > 0.2]
        x = rng.normal(size=(len(alts), 2))
        for j, a in enumerate(alts):
            for key, val in (("s", s), ("alt", a), ("x1", x[j, 0]), ("x2", x[j, 1]),
                             ("g", s // group_size)):  # fmt: skip
                rows[key].append(val)
    out = {k: np.asarray(v) for k, v in rows.items()}
    first = np.unique(out["s"], return_index=True)[1]
    out["ch"] = np.zeros(out["s"].size, bool)
    out["ch"][first] = True  # placeholder, replaced by a draw
    return out


def _draw(cols: dict[str, Any], p: Any, rng: Any) -> Any:
    """One chosen row per situation with row probabilities ``p``."""
    from trajflow.behavior.lane_change import ChoiceData

    s = cols["s"]
    u = rng.random(int(s.max()) + 1)
    cum = np.zeros(s.size)
    for i in range(s.size):  # cumulative probability within the situation
        cum[i] = p[i] + (cum[i - 1] if i and s[i - 1] == s[i] else 0.0)
    prev = np.r_[0.0, cum[:-1]] * np.r_[False, s[1:] == s[:-1]]
    cols = dict(cols)
    cols["ch"] = (u[s] >= prev) & (u[s] < cum)
    last = np.r_[s[1:] != s[:-1], True]  # rounding: the last row takes the remainder
    none = np.bincount(s, weights=cols["ch"], minlength=u.size) == 0
    cols["ch"] = cols["ch"] | (last & none[s])
    return ChoiceData.from_columns(cols, "s", "alt", "ch", ["x1", "x2"], reference="stay",
                                   group="g")  # fmt: skip


def synthetic_nested_choices(lam: float = 0.5, n: int = 4000, seed: int = 1) -> Any:
    """Choice data drawn from a nested logit with known parameters: nests ``change`` (left,
    right; ``lambda_change = lam``) and ``stay``; attributes as :func:`synthetic_choices`
    (coefficients -0.8, 0.5, constants -1.0 and -1.5). Returns ``(data, true, nests)``.
    """  # noqa: D205
    from trajflow.behavior.lane_change.nested import nested_probabilities

    rng = np.random.default_rng(seed)
    cols = _choice_sets(n, rng)
    nests = {"change": ["left", "right"], "stay": ["stay"]}
    d0 = _draw(cols, np.where(cols["alt"] == "stay", 1.0, 0.0), rng)
    b = np.array([-0.8, 0.5, -1.0, -1.5])
    p = nested_probabilities(d0, nests, b, {"change": lam})
    data = _draw(cols, p, rng)
    true = dict(zip(data.names, b, strict=True))
    true["lambda_change"] = float(lam)
    return data, true, nests


def synthetic_panel_choices(sd: float = 1.0, n_choosers: int = 400, per: int = 8,
                            seed: int = 2) -> Any:  # fmt: skip
    """Panel choice data: each chooser has its own coefficient of ``x1`` drawn from
    ``N(-0.8, sd^2)`` and keeps it over ``per`` situations; other coefficients as
    :func:`synthetic_choices`. Returns ``(data, true)`` (true holds ``sd_x1``).
    """  # noqa: D205
    rng = np.random.default_rng(seed)
    cols = _choice_sets(n_choosers * per, rng, group_size=per)
    d0 = _draw(cols, np.where(cols["alt"] == "stay", 1.0, 0.0), rng)
    b1 = -0.8 + sd * rng.standard_normal(n_choosers)
    v = d0.X @ np.array([0.0, 0.5, -1.0, -1.5]) + b1[cols["g"]] * d0.X[:, 0]
    ev = np.exp(v - v.max())
    p = ev / np.bincount(d0._codes, weights=ev)[d0._codes]
    data = _draw(cols, p, rng)
    return data, {"x1": -0.8, "x2": 0.5, "asc_left": -1.0, "asc_right": -1.5, "sd_x1": sd}


def check_choice_model(model: Any) -> dict[str, Any]:
    """Check a choice model: it recovers known coefficients from :func:`synthetic_choices`
    (within 4 standard errors when it reports them, else 0.15), its probabilities sum to 1 in
    every situation, and its result can be described and evaluated.
    """  # noqa: D205
    data, true = synthetic_choices()
    res = model.fit(data)
    names = list(res.names)
    coef = dict(zip(names, map(float, res.coef), strict=True))
    se = dict(zip(names, map(float, getattr(res, "se", [0.0375] * len(names))), strict=True))
    for k, v in true.items():
        _require(k in coef, f"coefficient {k!r} missing")
        _require(abs(coef[k] - v) <= 4 * se[k], f"{k}: {coef[k]:.3f} far from {v:.3f}")
    p = res.predict_proba(data)
    sums = np.bincount(data._codes, weights=p)
    _require(np.allclose(sums, 1.0), "probabilities must sum to 1 in every situation")
    ev = res.evaluate(data)
    _require(np.isfinite(ev["loglik"]), "evaluate() must give a finite log-likelihood")
    _json(res.describe(), "result.describe()")
    return {"coef": coef, "loglik": ev["loglik"]}


def synthetic_gaps(
    n_subjects: int = 800,
    flow: float = 0.25,
    median: float = 4.0,
    sigma: float = 0.25,
    duration: float = 4000.0,
    seed: int = 0,
) -> Any:
    """Gap-acceptance data with known critical gaps.

    The priority stream passes as a Poisson process of ``flow`` road users per second; subjects
    arrive at random times independent of it; each has a fixed critical gap drawn from a
    log-normal distribution (``median``, log standard deviation ``sigma``) and departs at the
    start of the first lag or gap at least that long (consistent drivers, no queue).

    Returns:
        ``(observations, truth)``, ``truth = {"mu", "sigma", "median", "mean"}``.
    """
    from trajflow.behavior.gap_acceptance import offered_gaps

    rng = np.random.default_rng(seed)
    c = np.cumsum(rng.exponential(1.0 / flow, size=int(duration * flow * 1.5)))
    c = c[c < duration]
    arr = np.sort(rng.uniform(5.0, duration - 120.0, n_subjects))
    tc = median * np.exp(sigma * rng.standard_normal(n_subjects))
    dep = np.full(n_subjects, np.nan)
    for i, a in enumerate(arr):
        nxt = c[c > a]
        if nxt.size == 0:
            continue
        if nxt[0] - a >= tc[i]:
            dep[i] = a
            continue
        ok = np.flatnonzero(np.diff(nxt) >= tc[i])
        if ok.size:
            dep[i] = nxt[ok[0]]
    obs = offered_gaps(np.arange(n_subjects), arr, dep, c, observed=(0.0, duration))
    mu = float(np.log(median))
    return obs, {"mu": mu, "sigma": sigma, "median": median,
                 "mean": float(np.exp(mu + sigma**2 / 2))}  # fmt: skip


def synthetic_lane_drop(radius: float = 1000.0, n_subjects: int = 150, seed: int = 0,
                        dt: float = 0.1, marking: str = "dashed") -> Any:
    """:func:`synthetic_merge` bent onto a left-hand curve, with a Lanelet2-like map.

    The straight merge (target lane 1, ramp lane 2, ``x`` along the road) is mapped onto an arc
    of ``radius`` m (travel counter-clockwise; the ramp 3.5 m to the right of the target lane's
    centre line; positions at angle ``x / radius``, so that arc length along the target centre
    line is ``x + 1300``). Map: target lanelets 10 (``x`` -1300 to -100), 11 (-100 to 0), 12 (0 to
    300), 13 (300 to 420), 14 (420 to 900); ramp lanelets 20 (-100 to 0, solid bound), 21 (0 to
    300) and 22 (300 to 420, narrowing to width 0), whose left bounds are the right bounds of 11,
    12, 13 (same nodes; ``marking`` for 21 and 22); a lanelet 30 of the opposite direction shares
    the left bound of 12. Rows carry ``lanelet_id``.

    Returns:
        ``(traj, lmap, truth)``: ``truth`` is that of :func:`synthetic_merge` plus ``straight``
        (the unbent trajectories) and ``s_offset`` (1300).
    """
    from trajflow.maps import Lanelet, LaneletMap
    from trajflow.trajectories import Trajectories

    flat, truth = synthetic_merge(n_subjects=n_subjects, seed=seed, dt=dt)
    r = float(radius)

    def xy(x: Any, d: Any) -> Any:
        th = np.asarray(x, float) / r
        rr = r - np.asarray(d, float)
        return np.column_stack([rr * np.sin(th), r - rr * np.cos(th)])

    nodes: dict[int, tuple[float, float]] = {}
    ways: dict[int, dict[str, Any]] = {}
    nid = [1]

    def way(wid: int, x0: float, x1: float, d0: float, d1: float, tags: dict[str, str]) -> Any:
        xs = np.linspace(x0, x1, max(int((x1 - x0) / 10.0), 2) + 1)
        p = xy(xs, np.linspace(d0, d1, xs.size))
        ids = []
        for q in p:
            nodes[nid[0]] = (float(q[0]), float(q[1]))
            ids.append(nid[0])
            nid[0] += 1
        ways[wid] = {"nodes": ids, "tags": tags}
        return p, tuple(ids)

    solid = {"type": "line_thin", "subtype": "solid"}
    mark = {"type": "line_thin", "subtype": marking}
    lls: dict[int, Any] = {}
    road = {"subtype": "highway", "one_way": "yes"}
    spans = {10: (-1300, -100), 11: (-100, 0), 12: (0, 300), 13: (300, 420), 14: (420, 900)}
    for i, (a, b) in spans.items():
        lp, ln = way(100 + i, a, b, 1.75, 1.75, solid)
        share = i in (12, 13)
        rp, rn = way(200 + i, a, b, -1.75, -1.75, mark if share else solid)
        lls[i] = Lanelet(i, lp, rp, ln, rn, dict(road))
    for i, j, (a, b) in ((20, 11, (-100, 0)), (21, 12, (0, 300)), (22, 13, (300, 420))):
        rp, rn = way(300 + i, a, b, -5.25, -1.75 if i == 22 else -5.25, solid)
        tags = dict(road) | {"onramp": "yes"}
        lls[i] = Lanelet(i, lls[j].right, rp, lls[j].right_nodes, rn, tags)
    lp, ln = way(130, 0, 300, 5.25, 5.25, solid)  # opposite direction, shares 12's left bound
    lls[30] = Lanelet(30, lp[::-1], lls[12].left[::-1], ln[::-1], lls[12].left_nodes[::-1],
                      dict(road))  # fmt: skip
    lmap = LaneletMap(nodes, ways, lls, [], {"tol": 0.05, "file": "synthetic_lane_drop"})
    x, lane = flat.x, np.asarray(flat.columns["lane_id"])
    d = np.where(lane == 1, 0.0, -3.5)
    p = xy(x, d)
    th = x / r
    sp = flat.vx * (r - d) / r
    ll_id = np.full(x.size, -1, np.int64)
    for i, (a, b) in spans.items():
        ll_id[(lane == 1) & (x >= a) & (x < b)] = i
    for i, (a, b) in ((20, (-100, 0)), (21, (0, 300)), (22, (300, 420))):
        ll_id[(lane == 2) & (x >= a) & (x < b)] = i
    cols = dict(flat.columns) | {"lanelet_id": ll_id}
    traj = Trajectories(flat.t, flat.uid, p[:, 0], p[:, 1], th, sp * np.cos(th),
                        sp * np.sin(th), flat.length, flat.width, flat.kind,
                        source="trajflow.testing.synthetic_lane_drop", meta=dict(flat.meta),
                        columns=cols)  # fmt: skip
    return traj, lmap, {**truth, "straight": flat, "s_offset": 1300.0}


def synthetic_yield_site(
    n_subjects: int = 300,
    flow: float = 0.2,
    median: float = 4.0,
    sigma: float = 0.25,
    duration: float = 3000.0,
    dt: float = 0.1,
    seed: int = 0,
) -> Any:
    """Trajectories of a priority junction with known passages and critical gaps.

    Priority vehicles drive along ``y = 0`` in ``+x`` at 10 m/s and pass the conflict line
    ``x = -6`` at Poisson times (``flow`` per s); a second stream drives along ``y = 6`` in
    ``-x`` (conflict line ``x = 0``, branch 2, which subjects never enter). Subjects drive along
    ``x = -3`` in ``+y`` at 10 m/s, cross the decision line ``y = -15`` (arrival), stop at
    ``y = -5.5`` and cross the entry line ``y = -5`` when they accept: the lag if it is at least
    their critical gap (log-normal, ``median``, ``sigma``), else 0.3 s after the start of the
    first gap at least that long. Sampled every ``dt`` s on a common grid.

    Returns:
        ``(traj, approach, truth)``: :class:`.Trajectories`, the :class:`.YieldApproach` (conflict
        on branch 1 for the first stream, branch 2 for the second), and ``truth`` with
        ``arrival``, ``departure`` (per subject id), ``passages`` (first stream), ``critical``.
    """
    from trajflow.behavior.gap_acceptance.sites import Conflict, Line, YieldApproach
    from trajflow.trajectories import from_arrays

    rng = np.random.default_rng(seed)
    c = np.cumsum(rng.exponential(1.0 / flow, int(duration * flow * 1.5) + 10))
    c = c[(c > 20) & (c < duration - 20)]
    c2 = np.cumsum(rng.exponential(1.0 / flow, int(duration * flow * 1.5) + 10))
    c2 = c2[(c2 > 20) & (c2 < duration - 20)]
    arr = np.sort(rng.uniform(30.0, duration - 150.0, n_subjects))
    tc = median * np.exp(sigma * rng.standard_normal(n_subjects))
    dep = np.full(n_subjects, np.nan)
    for i, a in enumerate(arr):
        nxt = c[c > a]
        if nxt.size and nxt[0] - a >= tc[i]:
            dep[i] = a + 0.95
            continue
        ok = np.flatnonzero(np.diff(nxt) >= tc[i])
        if ok.size:
            dep[i] = max(nxt[ok[0]] + 0.3, a + 0.95)
    rows: dict[str, list[Any]] = {"t": [], "uid": [], "x": [], "y": []}

    def add(uid: int, tt: Any, xx: Any, yy: Any) -> None:
        rows["t"].append(tt)
        rows["uid"].append(np.full(tt.size, uid))
        rows["x"].append(np.broadcast_to(xx, tt.shape).astype(float))
        rows["y"].append(np.broadcast_to(yy, tt.shape).astype(float))

    def grid(t0: float, t1: float) -> Any:
        return np.arange(np.ceil(t0 / dt), np.floor(t1 / dt) + 1) * dt

    for k, ck in enumerate(c):  # x = -6 at ck
        tt = grid(ck - 8, ck + 8)
        add(1000000 + k, tt, -6 + 10 * (tt - ck), 0.0)
    for k, ck in enumerate(c2):  # x = 0 at ck, moving -x
        tt = grid(ck - 8, ck + 8)
        add(2000000 + k, tt, -10 * (tt - ck), 6.0)
    for i, (a, d) in enumerate(zip(arr, dep, strict=True)):
        go = d - 0.05 if np.isfinite(d) else a + 60
        tt = grid(a - 2.5, go + 4)
        yy = np.where(tt < a + 0.95, -15 + 10 * (tt - a), -5.5)
        yy = np.where(tt >= go, -5.5 + 10 * (tt - go), yy)
        add(i, tt, -3.0, yy)
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    kind = np.full(cat["t"].size, "car", dtype=object)
    traj = from_arrays(cat["t"], cat["uid"], cat["x"], cat["y"], length=4.5, width=1.8,
                       kind=kind, source="trajflow.testing.synthetic_yield_site")  # fmt: skip
    branch = {1: np.array([[-5.0, -5.0], [-1.0, -5.0], [-1.0, 30.0], [-5.0, 30.0]])}
    ap = YieldApproach(
        "synthetic", Line((-4.75, -15.0), (-1.25, -15.0), 1, "given"),
        Line((-4.75, -5.0), (-1.25, -5.0), 1, "given"),
        (Conflict(Line((-6.0, 1.75), (-6.0, -1.75), 1, "given"), "given", None, 1, 5.0),
         Conflict(Line((0.0, 4.25), (0.0, 7.75), 1, "given"), "given", None, 2, 11.0)),
        branch, {"rules": "synthetic"})  # fmt: skip
    return traj, ap, {"arrival": arr, "departure": dep, "passages": c, "critical": tc}


def synthetic_merge(
    n_subjects: int = 300,
    headway_mean: float = 2.5,
    median: float = 3.0,
    sigma: float = 0.25,
    dt: float = 0.1,
    seed: int = 0,
) -> Any:
    """Trajectories of a merge with known offered gaps.

    Target-lane vehicles (lane 1) drive in ``+x`` at 20 m/s with headways ``1 + Exp``
    (mean ``headway_mean``); subjects (lane 2) enter at ``x = 0`` at 15 m/s, so that target
    vehicles overtake them and the ``(lag, lead)`` pair changes, and move to lane 1 0.2 s after
    the first pair whose headway is at least their critical gap (log-normal); lengths 0.

    Returns:
        ``(traj, truth)``: ``truth`` has ``offered`` (per subject the list of offered headways,
        the last one accepted), ``critical`` and ``arrival``.
    """
    from trajflow.trajectories import from_arrays

    rng = np.random.default_rng(seed)
    horizon = 30.0 * n_subjects + 200
    pass0 = np.cumsum(1.0 + rng.exponential(headway_mean - 1.0, int(horizon / headway_mean)))
    pass0 = pass0[pass0 < horizon]  # time each target vehicle passes x = 0
    arr = np.round((50.0 + 25.0 * np.arange(n_subjects) + rng.uniform(0, 5, n_subjects)) / dt) * dt
    tc = median * np.exp(sigma * rng.standard_normal(n_subjects))
    t_all = np.arange(0.0, horizon + 60, dt)
    rows: dict[str, list[Any]] = {"t": [], "uid": [], "x": [], "lane": []}
    offered: list[list[float]] = []
    dep_t = np.full(n_subjects, np.nan)
    for i, a in enumerate(arr):
        ts = t_all[(t_all >= a - 1e-9) & (t_all <= a + 25)]
        xs = 15.0 * (ts - a)
        lane = np.full(ts.size, 2)
        got, prev, offs = False, None, []
        for n, (tt, xx) in enumerate(zip(ts, xs, strict=True)):
            pos = 20.0 * (tt - pass0)  # target vehicles' x at tt
            lag = np.flatnonzero(pos <= xx)
            lead = np.flatnonzero(pos > xx)
            pair = (lag[0] if lag.size else -1, lead[-1] if lead.size else -1)
            if pair != prev:
                prev = pair
                h = pass0[pair[1]] - pass0[pair[0]] if min(pair) >= 0 else np.nan
                offs.append(float(-h))  # pass0 decreasing index order: lag passed later
                if np.isfinite(h) and -h >= tc[i]:
                    k = n + int(round(0.2 / dt))
                    lane[k:] = 1
                    dep_t[i] = ts[k] if k < ts.size else np.nan
                    got = True
                    break
        if not got:
            continue
        keep = ts <= dep_t[i] + 2
        rows["t"].append(ts[keep])
        rows["uid"].append(np.full(int(keep.sum()), i))
        rows["x"].append(xs[keep])
        rows["lane"].append(lane[keep])
        offered.append(offs)
    for k, p0 in enumerate(pass0):
        ts = t_all[(t_all >= p0 - 60) & (t_all <= p0 + 40)]
        rows["t"].append(ts)
        rows["uid"].append(np.full(ts.size, 1000000 + k))
        rows["x"].append(20.0 * (ts - p0))
        rows["lane"].append(np.ones(ts.size, int))
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    traj = from_arrays(cat["t"], cat["uid"], cat["x"], np.zeros(cat["t"].size), length=0.0,
                       kind="car", source="trajflow.testing.synthetic_merge",
                       columns={"lane_id": cat["lane"].astype(np.int64)})  # fmt: skip
    return traj, {"offered": offered, "critical": tc, "arrival": arr, "departure": dep_t}


def check_gap_extractor(extractor: Any, traj: Any) -> dict[str, Any]:
    """Check a gap extractor on trajectories it applies to: ``name`` and JSON ``settings``;
    ``extract(traj)`` returns :class:`.GapObservations` whose ``describe()`` is
    JSON-serialisable, with at most one accepted row per subject, the accepted row last,
    rows only for subjects in its subjects table, statuses from :data:`.STATUSES`, and
    non-negative sizes and waits where not censored.
    """  # noqa: D205
    from trajflow.behavior.gap_acceptance import STATUSES, GapObservations

    _require(isinstance(getattr(extractor, "name", None), str), "an extractor needs a 'name'")
    _json(getattr(extractor, "settings", {}), "settings")
    obs = extractor.extract(traj)
    _require(isinstance(obs, GapObservations), "extract() must return GapObservations")
    _json(obs.describe(), "describe()")
    sub = np.asarray(obs.subject)
    known = set(np.asarray(obs.subjects.get("subject", [])).tolist())
    _require(set(sub.tolist()) <= known, "rows for subjects missing from the subjects table")
    st = set(np.asarray(obs.subjects.get("status", []), dtype=object).tolist())
    _require(st <= set(STATUSES), f"unknown statuses {st - set(STATUSES)}")
    acc = np.asarray(obs.accepted, bool)
    u, n_acc = np.unique(sub[acc], return_counts=True) if acc.any() else ([], np.zeros(0))
    _require(np.all(np.asarray(n_acc) <= 1), "a subject has more than one accepted row")
    for s_ in np.asarray(u).tolist():
        o = np.asarray(obs.order)[sub == s_]
        _require(o[acc[sub == s_]].max() == o.max(), "an accepted row is not the subject's last")
    ok = ~np.asarray(obs.size_censored, bool)
    size = np.asarray(obs.size, float)[ok]
    _require(bool(np.all(size[np.isfinite(size)] >= 0)), "negative size")
    _require(bool(np.all(np.asarray(obs.wait, float) >= -1e-9)), "negative wait")
    return {"rows": len(obs), "subjects": len(known), "accepted": int(acc.sum())}


def check_gap_estimator(estimator: Any) -> dict[str, Any]:
    """Check a critical-gap estimator: on :func:`synthetic_gaps` (median critical gap 4 s) its
    ``critical_gap`` is finite and between 2.5 and 6.5 s, and its result can be described.
    """  # noqa: D205
    obs, truth = synthetic_gaps()
    res = estimator.fit(obs)
    cg = float(res.critical_gap)
    _require(np.isfinite(cg), "critical_gap is not finite")
    _require(2.5 <= cg <= 6.5, f"critical_gap {cg:.2f} s far from the true median 4 s")
    _json(res.describe(), "result.describe()")
    return {"critical_gap": cg, "truth": truth}


def check_decision_rule(rule: Any) -> dict[str, Any]:
    """Check a decision-point rule: ``name``, JSON-serialisable ``settings``, and
    ``times(events)`` returning one float per event (NaN allowed) that is finite for at least
    one of three synthetic events and never after the crossing.
    """  # noqa: D205
    from trajflow.behavior.lane_change import LaneChangeEvents

    _require(isinstance(getattr(rule, "name", None), str), "a rule needs a string 'name'")
    _json(getattr(rule, "settings", {}), "settings")
    tc = np.array([10.0, 20.0, 30.0])
    ev = LaneChangeEvents(np.array([1, 2, 3]), tc, np.array([8.0, np.nan, 27.5]),
                          np.array([12.0, 22.0, 32.0]), np.array([1, 1, 2]),
                          np.array([2, 2, 1]), np.array(["left", "left", "right"]),
                          np.array([3.5, 3.5, -3.5]), np.zeros(3, np.int64),
                          np.arange(3), np.arange(3) + 1)  # fmt: skip
    t = np.asarray(rule.times(ev), float)
    _require(t.shape == (3,), "times(events) must return one value per event")
    fin = np.isfinite(t)
    _require(fin.any(), "times(events) gives no decision time for any event")
    _require(bool(np.all(t[fin] <= tc[fin])), "a decision time is after the crossing")
    return {"name": rule.name, "times": t.tolist()}


def synthetic_stream(
    arrivals: Any,
    speeds: Any,
    lanes: Any = None,
    *,
    s_range: tuple[float, float] = (0.0, 500.0),
    dt: float = 0.04,
    lane_width: float = 3.5,
    angle: float = 0.0,
    length: float = 5.0,
    kind: str = "car",
) -> Any:
    """Vehicles at constant speeds on a straight road: an exact test stream for flow measures.

    Vehicle ``i`` passes ``s = 0`` at ``arrivals[i]`` with ``speeds[i]`` and is sampled at
    the times ``k dt`` while ``s_range[0] <= s <= s_range[1]``. The road runs at ``angle``
    (rad, counter-clockwise from +x) through the origin; lane ``j`` (from ``lanes``, default 1)
    lies ``(j - 1) lane_width`` to the left of the axis. Vehicles do not interact (they may pass
    through each other): the stream is stationary by construction. Columns ``lane_id``,
    ``s`` and ``d`` are added (``s`` along the axis; ``d`` the left offset).
    """
    from trajflow.trajectories import from_arrays

    a = np.asarray(arrivals, float)
    v = np.broadcast_to(np.asarray(speeds, float), a.shape)
    ln = np.ones(a.shape, np.int64) if lanes is None else np.broadcast_to(
        np.asarray(lanes, np.int64), a.shape)
    ux, uy = np.cos(angle), np.sin(angle)
    names = ("t", "uid", "x", "y", "vx", "vy", "lane", "s", "d")
    cols: dict[str, list[Any]] = {k: [] for k in names}
    for i in range(a.size):
        lo = a[i] + s_range[0] / v[i]
        hi = a[i] + s_range[1] / v[i]
        k = np.arange(np.ceil(lo / dt - 1e-9), np.floor(hi / dt + 1e-9) + 1)
        t = k * dt
        if t.size < 2:
            continue
        sv = v[i] * (t - a[i])
        dv = (ln[i] - 1) * lane_width
        cols["t"].append(t)
        cols["uid"].append(np.full(t.size, i + 1))
        cols["x"].append(sv * ux - dv * uy)
        cols["y"].append(sv * uy + dv * ux)
        cols["vx"].append(np.full(t.size, v[i] * ux))
        cols["vy"].append(np.full(t.size, v[i] * uy))
        cols["lane"].append(np.full(t.size, ln[i]))
        cols["s"].append(sv)
        cols["d"].append(np.full(t.size, dv))
    c = {k: np.concatenate(val) for k, val in cols.items()}
    return from_arrays(c["t"], c["uid"], c["x"], c["y"], heading=np.full(c["t"].size, angle),
                       vx=c["vx"], vy=c["vy"], length=length, width=1.8, kind=kind,
                       source="trajflow.testing.synthetic_stream",
                       columns={"lane_id": c["lane"], "s": c["s"], "d": c["d"]})


def synthetic_fd_points(model: Any, params: Any = None, *, n: int = 300, noise: float = 0.0,
                        k_max: float | None = None, seed: int = 0) -> Any:
    """Points ``(k, V(k) + e)`` of an FD model: ``k`` uniform on ``(0, k_max]`` (default 95 %
    of the jam density, at most 0.2 veh/m) and normal speed noise ``e`` (sd ``noise``, m/s).
    """  # noqa: D205
    from trajflow.flow.fd import FDPoints, _model

    m = _model(model)
    p = m.check(params)
    hi = k_max if k_max is not None else 0.95 * min(m.jam_density(p), 0.2)
    rng = np.random.default_rng(seed)
    k = rng.uniform(hi * 0.01, hi, n)
    v = m.speed(k, p) + rng.normal(0.0, noise, n)
    return FDPoints.from_arrays(k, speed=v, settings={"source": "synthetic", "model": m.name,
                                                      "params": p, "noise": noise})


def check_fd_model(model: Any) -> dict[str, Any]:
    """Check an FD model class: defaults inside the bounds; on ``(0, 0.95 k_j]`` the speed is
    finite, non-negative and non-increasing and ``flow = k speed``; ``capacity`` is the maximum
    of the flow; :func:`.fit_fd` started from the middle of the bounds recovers the defaults
    from noise-free points (speeds within 1 %); ``describe`` is JSON-serialisable.
    """  # noqa: D205
    from trajflow.flow.fd import fit_fd

    m = model()
    p = m.check()
    kj = m.jam_density(p)
    k = np.linspace(1e-3, 0.95 * min(kj, 0.2), 400)
    v = np.asarray(m.speed(k, p), float)
    _require(bool(np.all(np.isfinite(v)) and np.all(v >= 0)), "speed not finite or negative")
    _require(bool(np.all(np.diff(v) <= 1e-9 * max(1.0, float(v.max())))),
             "speed increases with density")
    _require(np.allclose(m.flow(k, p), k * v), "flow differs from k * speed")
    kc, qc = m.capacity(p)
    q = k * v
    _require(qc >= q.max() * (1 - 1e-6), f"capacity {qc} below the largest flow {q.max()}")
    _require(abs(float(m.flow(kc, p)) - qc) <= 1e-6 * qc, "flow at k_c differs from capacity")
    mid = {pp.name: 0.5 * (pp.lower + pp.upper) for pp in m.params}
    fit = fit_fd(synthetic_fd_points(model, n=120), model, x0=mid, starts=4)
    vf = np.asarray(fit.predict(k), float)
    _require(bool(np.max(np.abs(vf - v)) <= 0.01 * float(v.max())),
             "fit_fd does not recover the defaults from noise-free points")
    _json(m.describe(), "describe()")
    _json(fit.describe(), "fit.describe()")
    return {"name": m.name, "capacity": qc, "critical_density": kc, "fit": fit.params}


def check_distribution(model: Any) -> dict[str, Any]:
    """Check a distribution class: defaults inside the bounds; ``sample`` deterministic for a
    seed and inside the support; ``cdf`` non-decreasing in ``[0, 1]`` and followed by 4000 draws
    (sup distance <= 0.04); with a density, the density integrates to the ``cdf`` increment
    (within 0.01); :func:`.fit_distribution` on the draws gives a distribution function within
    0.03 of the true one; ``describe`` is JSON-serialisable.
    """  # noqa: D205
    from trajflow.flow.headways import fit_distribution

    d = model()
    p = d.check()
    a = np.asarray(d.sample(4000, p, 1), float)
    _require(np.array_equal(a, np.asarray(d.sample(4000, p, 1), float)),
             "sample is not deterministic for a fixed seed")
    lo, hi = d.support
    _require(bool(np.all(np.isfinite(a)) and np.all(a >= lo) and np.all(a <= hi)),
             "draws outside the support")
    grid = np.unique(np.quantile(a, np.linspace(0.001, 0.999, 300)))
    c = np.asarray(d.cdf(grid, p), float)
    _require(bool(np.all(np.diff(c) >= -1e-12) and c.min() >= 0 and c.max() <= 1),
             "cdf not non-decreasing in [0, 1]")
    emp = np.searchsorted(np.sort(a), grid, side="right") / a.size
    _require(float(np.max(np.abs(emp - c))) <= 0.04, "draws do not follow the cdf")
    if d.has_density:
        x = np.linspace(grid[0], grid[-1], 8001)
        f = np.asarray(d.pdf(x, p), float)
        integ = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))
        cx = np.asarray(d.cdf(x[[0, -1]], p), float)
        _require(abs(integ - (cx[1] - cx[0])) <= 0.01, "density does not integrate to the cdf")
    fit = fit_distribution(a, model)
    _require(float(np.max(np.abs(np.asarray(fit.cdf(grid), float) - c))) <= 0.03,
             "fit_distribution does not recover the defaults")
    _json(d.describe(), "describe()")
    _json(fit.describe(), "fit.describe()")
    return {"name": d.name, "fit": fit.params, "method": fit.method}


_GOLDEN = (1 + 5 ** 0.5) / 2


def synthetic_wave_field(c: float = -16 / 3.6, period: float = 120.0, amplitude: float = 5.0,
                         v_mean: float = 15.0, *, t: tuple[float, float, float] = (0, 1200, 1.0),
                         s: tuple[float, float, float] = (0, 1000, 100.0), noise: float = 0.0,
                         seed: int = 0) -> Any:
    """A travelling speed wave of ``xi = t - s/c``:
    ``v = v_mean - amplitude [cos(2 pi xi / period) + cos(2 pi xi / (phi period)) / 2]``.

    The second component (``phi`` the golden ratio) makes the pattern aperiodic, so lags are
    unique; the dominant period is ``period``.

    ``t`` and ``s`` are ``(start, stop, step)`` (stop excluded); the wave moves at ``c`` (m/s;
    negative upstream). Gaussian ``noise`` (m/s, seeded) is added. Returns a
    :class:`~trajflow.flow.waves.SpeedField`.
    """  # noqa: D205
    from trajflow.flow.waves import SpeedField

    tt = np.arange(*t, dtype=float)
    ss = np.arange(*s, dtype=float)
    xi = tt[:, None] - ss[None, :] / c
    v = v_mean - amplitude * (np.cos(2 * np.pi * xi / period)
                              + 0.5 * np.cos(2 * np.pi * xi / (period * _GOLDEN)))
    if noise > 0:
        v = v + np.random.default_rng(seed).normal(0.0, noise, v.shape)
    return SpeedField(tt, ss, v, None, {"method": "trajflow.testing.synthetic_wave_field", "c": c,
                                        "period": period, "amplitude": amplitude,
                                        "noise": noise, "seed": seed})


def check_wave_speed_estimator(estimator: Callable[..., Any]) -> dict[str, Any]:
    """A wave-speed estimator ``f(field, **options) -> WaveSpeed`` recovers the speed of
    :func:`synthetic_wave_field` (congested ``-16 km/h`` and free ``+60 km/h``, with noise)
    within 5 %, is deterministic, and its ``describe`` is JSON-serialisable.
    """  # noqa: D205
    from trajflow.flow.waves import WaveSpeed

    out: dict[str, Any] = {}
    for c, s in ((-16 / 3.6, (0, 600, 100.0)), (60 / 3.6, (0, 1500, 250.0))):
        f = synthetic_wave_field(c, 120.0, s=s, noise=0.3, seed=3)
        r = estimator(f)
        _require(isinstance(r, WaveSpeed), "the estimator must return a WaveSpeed")
        _require(bool(np.isfinite(r.speed)) and abs(r.speed - c) <= 0.05 * abs(c),
                 f"wave speed {r.speed:.3f} m/s not within 5 % of {c:.3f}")
        _require(estimator(f).speed == r.speed, "estimator is not deterministic")
        _json(r.describe(), "describe()")
        out[f"{c:.3f}"] = r.speed
    return out


def synthetic_drive_cycle(v0: float = 30 / 3.6, accel: float = 2.0, decel: float = 2.0,
                          length: float = 1000.0, stops: int = 5, wait: float = 0.0,
                          dt: float = 0.01) -> tuple[Any, Any, Any]:
    """Stop-and-go cycle of Treiber and Kesting (2025), sec. 23.4.4, pattern 1: over
    ``length`` m at ``v0``, ``stops`` times cruise, brake at ``decel`` to a stop, wait ``wait`` s
    and accelerate at ``accel`` back to ``v0``. Returns ``(t, v, a)`` with the exact piecewise
    constant acceleration; the phase boundaries are sample times.
    """  # noqa: D205
    la, lb = v0**2 / (2 * accel), v0**2 / (2 * decel)
    lc = length - stops * (la + lb)
    if lc < 0 or min(v0, accel, decel, dt) <= 0 or stops < 0 or wait < 0:
        raise ValueError("the stops do not fit into length, or a value is not positive")
    phases: list[tuple[float, float, float]] = []  # (duration, acceleration, start speed)
    for _ in range(stops):
        phases += [(lc / stops / v0, 0.0, v0), (v0 / decel, -decel, v0)]
        if wait > 0:
            phases.append((wait, 0.0, 0.0))
        phases.append((v0 / accel, accel, 0.0))
    if stops == 0:
        phases.append((length / v0, 0.0, v0))
    starts = np.r_[0.0, np.cumsum([p[0] for p in phases])]
    t = np.union1d(np.arange(0.0, starts[-1], dt), starts)
    k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(phases) - 1)
    a = np.array([phases[i][1] for i in k])
    v = np.array([phases[i][2] for i in k]) + a * (t - starts[k])
    return t, np.maximum(v, 0.0), a


def check_energy_model(model: Any) -> dict[str, Any]:
    """An energy-model instance has string ``name``, ``quantity``, ``unit`` and ``total_unit``;
    ``rate(v, a, grade)`` broadcasts speeds ``(4,)`` against accelerations ``(3, 1)`` to floats of
    shape ``(3, 4)``, accepts a grade, is deterministic, finite at rest and finite and
    non-decreasing in the acceleration at 15 m/s (-0.5 to 1 m/s^2);
    :func:`trajflow.energy.energy_profile` over :func:`synthetic_drive_cycle` gives a finite total;
    ``describe()`` is JSON-serialisable.
    """  # noqa: D205
    from trajflow.energy import energy_profile

    for attr in ("name", "quantity", "unit", "total_unit"):
        _require(isinstance(getattr(model, attr, None), str) and getattr(model, attr),
                 f"model.{attr} must be a non-empty string")
    v = np.array([0.0, 5.0, 15.0, 30.0])
    a = np.array([[-1.0], [0.0], [1.0]])
    r = np.asarray(model.rate(v, a, 0.0))
    _require(r.shape == (3, 4) and r.dtype.kind == "f", f"rate shape {r.shape}, expected (3, 4)")
    _require(np.array_equal(r, np.asarray(model.rate(v, a, 0.0)), equal_nan=True),
             "rate is not deterministic")
    _require(np.isfinite(np.asarray(model.rate(15.0, 0.0, 0.02))), "rate with a grade not finite")
    _require(np.isfinite(np.asarray(model.rate(0.0, 0.0))), "rate at rest is not finite")
    aa = np.array([-0.5, 0.0, 0.5, 1.0])
    ra = np.asarray(model.rate(np.full(4, 15.0), aa))
    _require(np.all(np.isfinite(ra)), "rate at 15 m/s not finite for a in [-0.5, 1]")
    _require(np.all(np.diff(ra) >= -1e-12 * np.abs(ra[:-1]).max()),
             "rate decreases with the acceleration")
    t, vv, acc = synthetic_drive_cycle(dt=0.05)
    p = energy_profile(model, t, vv, acc)
    _require(np.isfinite(p.total), "total over the synthetic drive cycle is not finite")
    _json(model.describe(), "describe()")
    _json(p.describe(), "EnergyProfile.describe()")
    return {"rate_at_15": ra.tolist(), "cycle_total": p.total, "total_unit": model.total_unit}


def synthetic_overtaking(
    n_subjects: int = 200,
    flow: float = 0.12,
    v_passive: float = 20.0,
    v_oncoming: float = 25.0,
    median: float = 12.0,
    sigma: float = 0.3,
    p_never: float = 0.2,
    duration: float = 3000.0,
    life: float = 300.0,
    dt: float = 0.5,
    seed: int = 0,
) -> Any:
    """Two-lane two-way road with overtakers, passive vehicles and an oncoming stream.

    Oncomers enter at ``x = 10 km`` as a Poisson process of ``flow`` per second at
    ``v_oncoming``; passive vehicle ``i`` enters at ``x = 0`` at a random time at
    ``v_passive``, followed 20 m behind by overtaker ``i``, both observed for ``life`` s. Each
    overtaker has a log-normal critical gap (``median``, ``sigma``) in the gap seen from the
    passive vehicle, or none with probability ``p_never``, and starts to overtake at the start
    of the first lag or gap at least that long, 1 microsecond after it opens (then drives 6 m/s
    faster).

    Returns:
        ``(traj, subjects, truth)``: trajectories (uids: oncomers from 0, passive vehicles
        from 100000, overtakers from 200000), ``subjects`` with ``overtaker``, ``passive``,
        ``arrival``, ``departure``, ``critical_gap``, and ``truth`` with ``mu``, ``sigma``,
        ``median``, ``p_never``, ``meetings`` (true meeting times per passive vehicle).
    """
    from trajflow.trajectories import from_arrays

    rng = np.random.default_rng(seed)
    road, vp, vo = 10000.0, float(v_passive), float(v_oncoming)
    tau = -road / vo + np.cumsum(rng.exponential(1.0 / flow, int((duration + 2 * road / vo)
                                                                * flow * 1.5)))  # fmt: skip
    tau = tau[tau < duration + life]
    arr = np.round(np.sort(rng.uniform(10.0, duration - life, n_subjects)) / dt) * dt
    cg = median * np.exp(sigma * rng.standard_normal(n_subjects))
    cg[rng.uniform(size=n_subjects) < p_never] = np.inf
    cols: list[list[Any]] = [[], [], [], []]

    def add(uid: int, t: Any, x: Any) -> None:
        for c, v in zip(cols, (t, np.full(t.size, uid), x, np.zeros(t.size)), strict=True):
            c.append(v)

    first, last = np.full(tau.size, np.inf), np.full(tau.size, -np.inf)
    for j, tj in enumerate(tau):
        t = np.arange(np.ceil(max(tj, 0.0) / dt) * dt, min(tj + road / vo, duration + life), dt)
        if t.size > 1:
            add(j, t, road - vo * (t - tj))
            first[j], last[j] = t[0], t[-1]
    dep = np.full(n_subjects, np.nan)
    meets: dict[int, Any] = {}
    for i, a in enumerate(arr):
        t = np.arange(a, a + life, dt)
        m = (road + vo * tau + vp * a) / (vp + vo)
        ok = (m > a) & (m < t[-1]) & (m >= first) & (m <= last)  # both observed
        m = np.sort(m[ok])
        meets[100000 + i] = m
        opens = np.r_[a, m[:-1]]
        sizes = m - opens
        acc = np.flatnonzero(sizes >= cg[i])
        if acc.size:  # just after the opening meeting (a departure at a passage is ambiguous)
            dep[i] = opens[acc[0]] + 1e-6
        xp = vp * (t - a)
        xo = xp - 20.0
        if np.isfinite(dep[i]):
            xo = xo + 6.0 * np.clip(t - dep[i], 0.0, None)
        add(100000 + i, t, xp)
        add(200000 + i, t, xo)
    tt, uu, xx, yy = (np.concatenate(c) for c in cols)
    traj = from_arrays(tt, uu, xx, yy, length=4.5, width=1.8)
    subjects = {"overtaker": 200000 + np.arange(n_subjects), "passive": 100000 +
                np.arange(n_subjects), "arrival": arr, "departure": dep,
                "critical_gap": cg}  # fmt: skip
    return traj, subjects, {"mu": float(np.log(median)), "sigma": sigma, "median": median,
                            "p_never": p_never, "meetings": meets}  # fmt: skip


def check_lateral_profile(shape: Any) -> dict[str, Any]:
    """Check a lateral-profile shape (class, instance or name of
    :data:`trajflow.behavior.lane_change.LATERAL_PROFILES`): ``fraction`` is non-decreasing, near
    0 at ``z = -1/2`` and near 1 at ``z = 1/2`` (exactly, for ``bounded`` shapes, and constant
    outside); ``rate`` and ``curvature`` agree with finite differences; ``peak_rate`` and a
    finite ``peak_curvature`` bound them; :func:`~trajflow.behavior.lane_change.fit_lateral_profile`
    recovers centre, duration and width of a noise-free profile; ``settings`` is JSON.
    """  # noqa: D205
    from trajflow.behavior.lane_change.profiles import LATERAL_PROFILES, fit_lateral_profile

    f = LATERAL_PROFILES[shape]() if isinstance(shape, str) else (
        shape() if isinstance(shape, type) else shape)  # fmt: skip
    _require(isinstance(getattr(f, "name", None), str), "a shape needs a string 'name'")
    _json(getattr(f, "settings", {}), "settings")
    z = np.linspace(-0.49, 0.49, 981)
    fr = np.asarray(f.fraction(z), float)
    _require(np.all(np.diff(fr) >= -1e-12), "fraction decreases")
    lo, hi = float(f.fraction(-0.5)), float(f.fraction(0.5))
    tol = 1e-9 if f.bounded else 0.2
    _require(abs(lo) <= tol and abs(hi - 1.0) <= tol, f"fraction(-1/2), fraction(1/2) = {lo}, {hi}")
    if f.bounded:
        _require(np.allclose(f.fraction([-1.0, 1.0]), [0.0, 1.0]), "not constant outside")
    h = 1e-5
    num = (np.asarray(f.fraction(z + h)) - np.asarray(f.fraction(z - h))) / (2 * h)
    _require(np.allclose(num, f.rate(z), atol=1e-4), "rate is not df/dz")
    rate = np.asarray(f.rate(z), float)
    _require(rate.max() <= f.peak_rate * (1 + 1e-6), "rate exceeds peak_rate")
    if np.isfinite(f.peak_curvature):
        num2 = (np.asarray(f.rate(z + h)) - np.asarray(f.rate(z - h))) / (2 * h)
        _require(np.allclose(num2, f.curvature(z), atol=1e-3), "curvature is not d2f/dz2")
        _require(np.abs(f.curvature(z)).max() <= f.peak_curvature * (1 + 1e-6),
                 "curvature exceeds peak_curvature")
    t = np.arange(-8.0, 8.0, 0.04)
    e = 0.3 + 3.5 * np.asarray(f.fraction((t - 0.4) / 4.5), float)
    r = fit_lateral_profile(t, e, f)
    _require(abs(r["t_c"] - 0.4) < 0.05 and abs(r["duration"] - 4.5) < 0.05
             and abs(r["width"] - 3.5) < 0.02, f"fit does not recover the profile: {r}")
    return {"name": f.name, "fit": {k: r[k] for k in ("t_c", "duration", "width", "rmse")}}


def synthetic_experiment(n_sites: int = 4, n_recordings: int = 3, noise: float = 0.0,
                         seed: int = 0) -> Any:
    """Known-answer multiverse: ``Y = base(site) * f(threshold) * g(story) [* noise]``.

    Dimensions ``threshold`` (``1.0``, ``1.5``, ``2.0``, ``3.0``: ``f`` = 1, 2, 4, 8), ``story``
    (``cv``, ``brake``: ``g`` = 1, 3) and ``smoothing`` (``none``, ``centred``: no effect); the
    combination ``story=brake, threshold=3.0`` is excluded. Site ``s`` has ``base = 10 (s + 1)``;
    units are recordings ``s<site>r<k>`` with info columns ``site`` and ``family``. Without
    noise, on the log scale only ``site``, ``threshold`` and ``story`` explain variance, every
    specification ranks the sites alike (W = 1) and the last site is always top. With ``noise``,
    each value is multiplied by ``exp(N(0, noise))`` drawn from the cell seed.

    Returns:
        :class:`~trajflow.experiments.ExperimentResult`.
    """
    from trajflow.experiments import Dimension, Universe, run

    uni = Universe([Dimension("threshold", {"1.0": 1.0, "1.5": 1.5, "2.0": 2.0, "3.0": 3.0}),
                    Dimension("story", ["cv", "brake"]),
                    Dimension("smoothing", ["none", "centred"])],
                   [{"story": ["brake"], "threshold": ["3.0"]}], "synthetic")
    f = {1.0: 1.0, 1.5: 2.0, 2.0: 4.0, 3.0: 8.0}
    g = {"cv": 1.0, "brake": 3.0}

    def evaluate(spec: Any, base: float, seed: int | None = None) -> dict[str, float]:
        y = base * f[spec["threshold"]] * g[spec["story"]]
        if noise > 0:
            y *= float(np.exp(np.random.default_rng(seed).normal(0.0, noise)))
        return {"Y": y}

    units = {f"s{s}r{k}": 10.0 * (s + 1) for s in range(n_sites) for k in range(n_recordings)}
    info = {u: {"site": f"s{u[1:].split('r')[0]}", "family": "synthetic"} for u in units}
    return run(uni, units, evaluate, unit_info=info, seed=seed)


def check_estimand(estimand: Callable[..., Any]) -> dict[str, Any]:
    """An estimand ``f(result, outcome, **options)`` works on :func:`synthetic_experiment`.

    It must return an object whose ``describe()`` is JSON-serialisable, be deterministic, accept
    a result aggregated to sites (``unit="site"`` is not required: the aggregated result has the
    sites as units) and leave the result unchanged.
    """
    res = synthetic_experiment().aggregate("site")
    before = res.values["Y"].copy()
    r1 = estimand(res, "Y")
    _require(hasattr(r1, "describe"), "an estimand must return an object with describe()")
    d1 = r1.describe()
    _json(d1, "describe()")
    _require(json.dumps(estimand(res, "Y").describe(), sort_keys=True, allow_nan=True)
             == json.dumps(d1, sort_keys=True, allow_nan=True), "estimand is not deterministic")
    _require(np.array_equal(before, res.values["Y"]), "the estimand changed the result")
    return {"describe": d1}
