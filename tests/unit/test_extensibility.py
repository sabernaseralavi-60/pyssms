"""Extensibility: registries, entry points, conformance checks, and components added from outside.

Every component here is defined in the test, as a researcher would in an own module.
"""

import json
import warnings

import numpy as np
import pytest

from trajflow.behavior.car_following import (
    MODELS,
    CarFollowingModel,
    Param,
    get_model,
    split_in_time,
    validate_model_class,
)
from trajflow.fitting import OPTIMIZERS, calibrate, cross_calibrate, get_optimizer
from trajflow.ml import (
    MEASURES,
    RESAMPLINGS,
    Design,
    GroupCV,
    LeakageError,
    Measure,
    Resampling,
    WithinGroupTime,
    check_splits,
    get_resampling,
)
from trajflow.registry import PluginWarning, Registry, registries
from trajflow.testing import (
    ConformanceError,
    check_car_following_model,
    check_measure,
    check_objective,
    check_optimizer,
    check_resampling,
    synthetic_design,
    synthetic_episodes,
)


# ---------------------------------------------------------------- a "future" model
class Helly(CarFollowingModel):
    """Linear model of Helly (1959): a = c1 (gap - s0 - T v) + c2 (v_lead - v)."""

    name = "Helly"
    reference = "Helly (1959)"
    params = (
        Param("c1", "1/s^2", 0.1, 0.0, 1.0, "gap gain"),
        Param("c2", "1/s", 0.5, 0.0, 2.0, "speed-difference gain"),
        Param("s0", "m", 2.0, 0.0, 10.0, "standstill gap"),
        Param("T", "s", 1.2, 0.2, 3.0, "time headway"),
    )

    def _acceleration(self, gap, v, v_lead, p):
        a = p["c1"] * (gap - p["s0"] - p["T"] * v) + p["c2"] * (v_lead - v)
        return np.clip(a, -9.0, 4.0)


@pytest.fixture
def helly():
    MODELS.register(Helly)
    yield Helly
    MODELS.unregister("helly")


def test_new_model_plugs_into_everything(helly):
    assert "HELLY" in MODELS and isinstance(get_model("helly"), Helly)
    assert MODELS.source("helly")["origin"] == "registered"
    rep = check_car_following_model(Helly)
    assert rep["n_params"] == 4
    true = {"c1": 0.2, "c2": 0.6}
    eps = synthetic_episodes(4, model=Helly(), params=true)
    res = calibrate(
        get_model("helly"),
        eps,
        optimizer="random",
        budget=40,
        free=["c1", "c2"],
        fixed={"s0": 2.0, "T": 1.2},
    )
    assert res.config["model"]["class"].endswith("Helly")
    cc = cross_calibrate(
        Helly(), eps, GroupCV("vehicle", 2), optimizer="random", budget=10, free=["c1"]
    )
    assert len(cc.table()) == 2


def test_invalid_models_are_refused():
    class NoName(Helly):
        name = ""

    class BadDefault(Helly):
        name = "bad"
        params = (Param("c1", "1/s^2", 5.0, 0.0, 1.0, "x"),)

    class NoUnit(Helly):
        name = "nounit"
        params = (Param("c1", "", 0.1, 0.0, 1.0, "x"),)

    class NoDynamics(CarFollowingModel):
        name = "nodyn"

    class MapWithoutSimulate(Helly):
        name = "map"
        update = "map"

    class NeedsArgs(Helly):
        name = "args"

        def __init__(self, k):
            self.k = k

    for cls, err in (
        (NoName, ValueError),
        (BadDefault, ValueError),
        (NoUnit, ValueError),
        (NoDynamics, TypeError),
        (MapWithoutSimulate, TypeError),
        (NeedsArgs, TypeError),
        (int, TypeError),
    ):
        with pytest.raises(err):
            validate_model_class(cls)
        with pytest.raises(err):
            MODELS.register(cls.__name__, cls)
    with pytest.raises(ConformanceError):
        check_car_following_model(NoDynamics)

    class Unstable(Helly):
        name = "unstable"

        def _acceleration(self, gap, v, v_lead, p):
            return np.full_like(np.asarray(gap, float), np.nan)

    with pytest.raises(ConformanceError, match="not finite"):
        check_car_following_model(Unstable)


# ---------------------------------------------------------------- registry mechanics
def test_registry_register_overwrite_unregister_case():
    r = Registry("thing")
    r.register("A", 1)

    @r.register
    def foo():
        return 2

    @r.register("Bar")
    def bar():
        return 3

    assert sorted(r) == ["a", "bar", "foo"] and r["BAR"]() == 3 and len(r) == 3
    with pytest.raises(ValueError, match="already registered"):
        r.register("a", 5)
    r.register("a", 5, overwrite=True)
    assert r["a"] == 5 and r.unregister("a") == 5
    with pytest.raises(KeyError, match="unknown thing"):
        r["a"]
    with pytest.raises(ValueError, match="give a name"):
        r.register(None, 7)
    json.dumps(r.describe())
    with pytest.raises(ValueError, match="already registered"):
        MODELS.register("idm", Helly)


class _EP:
    def __init__(self, name, obj, fail=False):
        self.name, self.value, self._obj, self._fail = name, f"pkg.mod:{name}", obj, fail
        self.dist = type("D", (), {"name": "trajflow-plugin-x", "version": "0.3"})()

    def load(self):
        if self._fail:
            raise ImportError("missing dependency")
        return self._obj


def test_entry_points_loaded_lazily_with_failures_reported(monkeypatch):
    import importlib.metadata as md

    eps = [_EP("good", 1), _EP("broken", None, fail=True), _EP("dup", 2), _EP("dup", 3)]
    calls = []

    def fake(group=None):
        calls.append(group)
        return eps if group == "trajflow.test" else []

    monkeypatch.setattr(md, "entry_points", fake)
    r = Registry("plugin thing", "trajflow.test")
    assert calls == []  # lazy
    with pytest.warns(PluginWarning) as rec:
        assert r["good"] == 1
    assert len(rec) == 2  # broken + duplicate name
    assert "broken" in r.failed and "dup" in r.failed and r["dup"] == 2
    src = r.source("good")
    assert src["origin"] == "entry point" and src["version"] == "0.3"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r.reload()
    assert calls.count("trajflow.test") == 2


def test_registries_overview():
    out = registries()
    assert {"car-following model", "optimizer", "resampling", "measure"} <= set(out)
    assert out["optimizer"]["entries"]["random"]["origin"] == "builtin"
    json.dumps(out)


# ---------------------------------------------------------------- new resampling strategy
class EveryOtherGroup(Resampling):
    """Two folds: groups at even and at odd positions of the sorted ids."""

    question = "unseen {group} (alternating)"

    def __init__(self, group):
        self.group = group

    def split(self, d):
        u, inv = np.unique(d.group(self.group), return_inverse=True)
        odd = inv % 2 == 1
        return [
            (np.flatnonzero(~odd), np.flatnonzero(odd)),
            (np.flatnonzero(odd), np.flatnonzero(~odd)),
        ]


class Leaky(EveryOtherGroup):
    def split(self, d):
        n = d.n
        return [(np.arange(0, n, 2), np.arange(1, n, 2))]  # rows, not vehicles


def test_new_resampling_registered_checked_and_used():
    RESAMPLINGS.register("every_other", EveryOtherGroup)
    try:
        r = get_resampling("every_other", group="vehicle")
        assert check_resampling(r)["n_folds"] == 2
        assert r.label == "unseen vehicle (alternating)"
        eps = synthetic_episodes(4)
        cc = cross_calibrate(get_model("idm"), eps, r, optimizer="random", budget=5, free=["T"])
        assert len(cc.folds) == 2
    finally:
        RESAMPLINGS.unregister("every_other")
    with pytest.raises(ConformanceError, match="leaks"):
        check_resampling(Leaky("vehicle"))
    with pytest.raises(TypeError):
        RESAMPLINGS.register("x", int)

    class NoSplit(Resampling):
        question = "x"

    with pytest.raises(TypeError, match="split"):
        RESAMPLINGS.register("nosplit", NoSplit)


def test_within_group_time_split_and_guard():
    d = synthetic_design(4, 10)
    s = WithinGroupTime("vehicle", test_share=0.3, embargo=1.0).instantiate(d)
    ((tr, te),) = s
    v = d.group("vehicle")
    for g in np.unique(v):
        assert d.time_end[tr][v[tr] == g].max() <= d.time[te][v[te] == g].min() - 1.0
        assert (v[te] == g).sum() == 3
    assert set(s.resampling["crosses"]) == {"vehicle"}
    check_resampling(WithinGroupTime("vehicle"))
    # reversed order is caught by the guard
    s.resampling["embargo"] = 0.0
    bad = type(s)(s.resampling, ((te, tr),), s.n)
    with pytest.raises(LeakageError, match="does not end"):
        check_splits(d, bad)
    with pytest.raises(ValueError, match="times"):
        WithinGroupTime("vehicle").instantiate(Design(4, {"vehicle": [0, 0, 1, 1]}))


def test_split_episode_in_time():
    (ep,) = synthetic_episodes(1)
    tr, te = split_in_time(ep, test_share=0.25, embargo=2.0)
    assert te.leader.t[0] - tr.leader.t[-1] >= 2.0 - 1e-9
    assert te.leader.t.size == int(np.ceil(0.25 * ep.leader.t.size))
    assert np.array_equal(te.gap, ep.gap[-te.gap.size :])
    res = calibrate(get_model("idm"), [tr], optimizer="random", budget=5)
    from trajflow.fitting import evaluate

    assert np.isfinite(evaluate(get_model("idm"), [te], res.best.best_params)["rmse_gap"])
    with pytest.raises(ValueError):
        split_in_time(ep, test_share=1.5)


# ---------------------------------------------------------------- optimizer, measure, objective
class GridSearch1D:
    """A toy optimizer: a regular grid on the first coordinate (others at 0.5)."""

    name, stochastic = "grid1d", False

    def __init__(self, points=7):
        self.settings = {"points": points}

    def minimize(self, fun, dim, x0, rng):
        for g in np.linspace(0, 1, self.settings["points"]):
            x = np.full(dim, 0.5)
            x[0] = g
            fun(x)
        return "grid done"


def test_new_optimizer_measure_and_objective():
    OPTIMIZERS.register("grid1d", GridSearch1D)
    try:
        assert check_optimizer("grid1d")["optimizer"] == "grid1d"
        assert get_optimizer("grid1d", points=3).settings == {"points": 3}
    finally:
        OPTIMIZERS.unregister("grid1d")
    OPTIMIZERS.register("broken", lambda **o: object())
    try:
        with pytest.raises(TypeError, match="lacks"):
            get_optimizer("broken")
    finally:
        OPTIMIZERS.unregister("broken")

    medae = Measure(
        "medae", "regression", True, False, "target", lambda y, p, _: np.median(np.abs(p - y))
    )
    MEASURES.register(medae)
    try:
        check_measure(medae)
        from sklearn.linear_model import LinearRegression

        from trajflow.ml import Task, benchmark

        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 2))
        task = Task(
            "t",
            X,
            X @ [1.0, 2.0],
            "regression",
            Design(40, {"vehicle": np.repeat(np.arange(8), 5)}),
        )
        res = benchmark(
            task, [LinearRegression()], GroupCV("vehicle", 2), measures=["medae", "rmse"]
        )
        assert all(r["medae"] < 1e-9 for r in res.rows if r["learner"] != "baseline")
    finally:
        MEASURES.unregister("medae")
    with pytest.raises(TypeError):
        MEASURES.register("x", 3)

    class MaxGapError:
        """Largest absolute gap error over all episodes (m)."""

        def __call__(self, comps):
            return max(
                float(np.nanmax(np.abs(c.simulated["gap"] - c.observed["gap"]))) for c in comps
            )

        def describe(self):
            return {"type": "MaxGapError", "unit": "m", "formula": "max |e_gap|"}

    obj = MaxGapError()
    check_objective(obj)
    res = calibrate(
        get_model("idm"), synthetic_episodes(2), objective=obj, optimizer="random", budget=5
    )
    assert res.config["objective"]["type"] == "MaxGapError"
    with pytest.raises(ConformanceError):
        check_objective(lambda comps: 1.0)
