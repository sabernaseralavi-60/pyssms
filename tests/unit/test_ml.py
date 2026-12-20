"""trajflow.ml: designs, tasks, resampling, leakage guards, measures, benchmark, tuning."""

import json
import warnings

import numpy as np
import pytest

from trajflow.ml import (
    MEASURES,
    Custom,
    Design,
    GroupCV,
    Holdout,
    LeakageError,
    LeakageWarning,
    LeaveOneGroupOut,
    RowCV,
    Task,
    TimeForward,
    check_splits,
    group_key,
    summarise,
)

sk = pytest.importorskip("sklearn")


def _data(n_veh=12, per=10, seed=0, classif=False):
    rng = np.random.default_rng(seed)
    veh = np.repeat(np.arange(n_veh), per)
    rec = np.repeat(np.arange(n_veh) % 3, per)
    t = np.repeat(np.arange(n_veh) * 10.0, per) + np.tile(np.arange(per), n_veh)
    x1, x2 = rng.normal(size=veh.size), rng.normal(size=veh.size)
    y = 2 * x1 - x2 + 0.1 * rng.normal(size=veh.size)
    if classif:
        y = np.where(y > 0, "yes", "no")
    return {"vehicle": group_key(rec, veh), "recording": rec, "t": t, "x1": x1, "x2": x2, "y": y}


def _task(**kw):
    return Task.from_columns(
        "toy", _data(**kw), "y", ["x1", "x2"], groups=["vehicle", "recording"], time="t"
    )


# ---------------------------------------------------------------- design and task
def test_group_key_and_design_defaults():
    k = group_key([1, 1, 2], [5, 6, 5])
    assert k.tolist() == ["1/5", "1/6", "2/5"]
    d = Design(3, {"vehicle": k, "site": "A"})
    assert d.protect == ("vehicle",)
    assert d.group("site").tolist() == ["A"] * 3
    assert d.subset([0, 2]).n == 2
    with pytest.raises(KeyError):
        d.group("nope")
    with pytest.raises(KeyError):
        Design(3, {"vehicle": k}, protect=["site"])
    with pytest.raises(ValueError):
        Design(3, {"vehicle": [1, 2]})
    with pytest.raises(ValueError):
        Design(2, {"vehicle": [1.0, np.nan]})
    with pytest.raises(ValueError):
        Design(2, time=[0, 1], time_end=[0.5, 0.5])
    assert json.dumps(Design(3, {"vehicle": k}, time=[0, 1, 2]).describe())


def test_task_roles_and_guards():
    task = _task()
    assert task.kind == "regression" and task.features == ("x1", "x2") and task.n == 120
    assert _task(classif=True).kind == "classification"
    with pytest.raises(ValueError, match="among the features"):
        Task.from_columns("t", _data(), "y", ["x1", "y"])
    with pytest.warns(LeakageWarning):
        Task.from_columns("t", _data(), "y", ["x1", "recording"], groups=["recording"])
    sub = task.subset(np.arange(10))
    assert sub.n == 10 and sub.design.group("vehicle").size == 10
    assert task.fingerprint() == _task().fingerprint() != _task(seed=1).fingerprint()
    json.dumps(task.describe())


# ---------------------------------------------------------------- resampling
def _partition(splits, n):
    tested = np.concatenate([te for _, te in splits])
    assert np.array_equal(np.sort(tested), np.arange(n))  # each unit tested once


def test_group_cv_groups_disjoint_balanced_reproducible():
    task = _task()
    s = GroupCV("vehicle", folds=4, seed=3).instantiate(task)
    _partition(s, task.n)
    v = task.design.group("vehicle")
    for tr, te in s:
        assert not set(v[tr]) & set(v[te])
        assert te.size == 30  # 12 equal vehicles in 4 folds
    assert s.fingerprint() == GroupCV("vehicle", 4, seed=3).instantiate(task).fingerprint()
    assert s.fingerprint() != GroupCV("vehicle", 4, seed=4).instantiate(task).fingerprint()
    assert len(GroupCV("vehicle", 3, repeats=2).instantiate(task)) == 6
    d = s.describe(task)
    assert d["n_folds"] == 4 and len(d["folds"][0]["test_groups"]) == 3
    with pytest.raises(ValueError):
        GroupCV("vehicle", folds=20).instantiate(task)


def test_holdout_and_logo_match_sklearn():
    from sklearn.model_selection import LeaveOneGroupOut as SkLOGO

    task = _task()
    ((tr, te),) = Holdout("vehicle", ratio=0.25).instantiate(task)
    assert np.unique(task.design.group("vehicle")[te]).size == 3
    s = LeaveOneGroupOut("recording").instantiate(task)
    ref = list(SkLOGO().split(np.zeros(task.n), groups=task.design.group("recording")))
    assert len(s) == 3
    for (a, b), (c, d) in zip(s, ref, strict=True):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    assert "transfer" in s.resampling["label"]


def test_time_forward_purges_and_embargo():
    d = Design(4, {"vehicle": [0, 1, 2, 3]}, time=[0, 5, 10, 20], time_end=[4, 11, 15, 30])
    s = TimeForward("vehicle", folds=3).instantiate(d)
    assert [te.tolist() for _, te in s] == [[1], [2], [3]]
    assert s.folds[1][0].tolist() == [0]  # vehicle 1 ends at 11 > test start 10: purged
    assert s.folds[2][0].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="embargo"):
        TimeForward("vehicle", folds=3, embargo=2.0).instantiate(d)
    with pytest.raises(ValueError, match="times"):
        TimeForward("vehicle").instantiate(Design(4, {"vehicle": [0, 1, 2, 3]}))
    # the guard itself: a hand-made time-ordered split that overlaps is refused
    bad = Custom([([1], [0])], "x")
    bad_s = bad.instantiate(Design(2, time=[0, 5]))
    bad_s.resampling["time_ordered"] = True
    with pytest.raises(LeakageError, match="training ends"):
        check_splits(Design(2, time=[0, 5]), bad_s)


def test_row_cv_refused_when_vehicles_protected():
    task = _task()
    with pytest.raises(LeakageError, match="vehicle"):
        RowCV(5).instantiate(task)
    s = RowCV(5).instantiate(task, protect=())  # explicit: rows treated as independent
    _partition(s, task.n)


def test_repeated_ids_across_recordings_are_caught():
    rec = np.repeat([0, 1], 4)
    track = np.tile([1, 1, 2, 2], 2)  # ids repeat in each recording
    d = Design(8, {"vehicle": track, "recording": rec})
    with pytest.raises(LeakageError, match="group_key"):
        LeaveOneGroupOut("recording").instantiate(d)
    d2 = Design(8, {"vehicle": group_key(rec, track), "recording": rec})
    assert len(LeaveOneGroupOut("recording").instantiate(d2)) == 2


def test_custom_overlap_and_empty_refused():
    d = Design(4)
    with pytest.raises(LeakageError, match="same units"):
        Custom([([0, 1, 2], [2, 3])], "x").instantiate(d)
    with pytest.raises(LeakageError, match="empty"):
        Custom([([0, 1], [])], "x").instantiate(d)
    with pytest.raises(LeakageError, match="outside"):
        Custom([([0, 1], [7])], "x").instantiate(d)


def test_from_sklearn_stratified_group():
    from sklearn.model_selection import StratifiedGroupKFold

    from trajflow.ml import FromSklearn

    task = _task(classif=True)
    s = FromSklearn(StratifiedGroupKFold(3), "vehicle", "unseen vehicles, stratified")
    sp = s.instantiate(task)
    _partition(sp, task.n)
    assert "StratifiedGroupKFold" in sp.resampling["splitter"]


# ---------------------------------------------------------------- measures
def test_measure_formulas():
    from sklearn.metrics import log_loss, r2_score, roc_auc_score

    y, p = np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 1.0])
    assert MEASURES["rmse"](y, p) == pytest.approx(np.sqrt(10 / 3))
    assert MEASURES["mae"](y, p) == pytest.approx(4 / 3)
    assert MEASURES["bias"](y, p) == pytest.approx(-2 / 3)
    assert MEASURES["r2"](y, p) == pytest.approx(r2_score(y, p))
    yc = np.array(["a", "b", "b", "b"])
    pc = np.array(["a", "a", "b", "b"])
    assert MEASURES["accuracy"](yc, pc) == 0.75
    assert MEASURES["balanced_accuracy"](yc, pc) == pytest.approx((1 + 2 / 3) / 2)
    pr = np.array([[0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.1, 0.9]])
    cl = np.array(["a", "b"])
    assert MEASURES["logloss"](yc, pr, cl) == pytest.approx(log_loss(yc, pr, labels=cl))
    assert MEASURES["brier"](yc, pr, cl) == pytest.approx(
        np.mean([2 * 0.2**2, 2 * 0.6**2, 2 * 0.3**2, 2 * 0.1**2])
    )
    assert MEASURES["auc"](yc, pr, cl) == pytest.approx(roc_auc_score(yc == "b", pr[:, 1]))
    with pytest.raises(ValueError, match="classes"):
        MEASURES["logloss"](np.array(["c"]), pr[:1], cl)


def test_summarise_t_and_corrected():
    s = summarise([1.0, 2.0, 3.0, np.nan])
    assert s["n"] == 3 and s["mean"] == 2.0 and s["se"] == pytest.approx(1 / np.sqrt(3))
    assert s["ci_high"] - s["mean"] == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)
    c = summarise([1.0, 2.0, 3.0], ratio=0.5)
    assert c["se"] == pytest.approx(np.sqrt(1 / 3 + 0.5))
    assert summarise([])["n"] == 0 and np.isnan(summarise([1.0])["sd"])


# ---------------------------------------------------------------- benchmark
def _counting_scaler():
    from sklearn.base import BaseEstimator, TransformerMixin

    class CountingScaler(TransformerMixin, BaseEstimator):
        """Records how many rows it was fitted on."""

        seen: list = []

        def fit(self, X, y=None):
            CountingScaler.seen.append(len(X))
            self.mu_ = np.asarray(X).mean(axis=0)
            return self

        def transform(self, X):
            return np.asarray(X) - self.mu_

    return CountingScaler


def test_preprocessing_fitted_on_training_rows_only():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline

    from trajflow.ml import resample

    scaler = _counting_scaler()
    task = _task()
    res = resample(task, make_pipeline(scaler(), LinearRegression()), GroupCV("vehicle", 4))
    assert scaler.seen == [r["n_train"] for r in res.rows] == [90] * 4


def test_benchmark_regression_same_splits_baseline_record(tmp_path):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.tree import DecisionTreeRegressor

    from trajflow.ml import benchmark

    task = _task()
    res = benchmark(
        task,
        [
            LinearRegression(),
            DecisionTreeRegressor(max_depth=2, random_state=0),
            LogisticRegression(),
        ],
        [GroupCV("vehicle", 3), LeaveOneGroupOut("recording")],
    )
    assert {r["learner"] for r in res.rows} == {
        "baseline",
        "LinearRegression",
        "DecisionTreeRegressor",
    }
    assert res.skipped[0]["learner"] == "LogisticRegression"
    assert len(res.rows) == 3 * (3 + 3)
    assert len(res.splits) == 2  # one instantiation per task and resampling, shared
    agg = {(a["learner"], a["resampling"], a["measure"]): a for a in res.aggregate()}
    lab = "unseen vehicle (3-fold)"
    assert agg[("LinearRegression", lab, "rmse")]["mean"] < 0.2
    assert agg[("baseline", lab, "rmse")]["mean"] > 1.5
    assert agg[("LinearRegression", lab, "r2")]["mean"] > 0.99
    plain = res.aggregate()[0]
    corr = res.aggregate(corrected=True)[0]
    assert corr["ci_high"] - corr["ci_low"] > plain["ci_high"] - plain["ci_low"]
    rec = res.record(note="test")
    assert rec["kind"] == "benchmark" and rec["packages"]["scikit-learn"]
    json.dumps(rec)
    assert res.save(tmp_path / "b.json").exists()
    with pytest.raises(ValueError, match="do not fit"):
        benchmark(task, [LinearRegression()], GroupCV("vehicle", 3), measures=["accuracy"])


def test_benchmark_classification_with_proba_and_class_counts():
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    from trajflow.ml import benchmark

    task = _task(classif=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = benchmark(
            task,
            {"logit": LogisticRegression(), "svm": LinearSVC()},
            GroupCV("vehicle", 3),
            measures=["accuracy", "logloss", "auc"],
            store_predictions=True,
        )
    logit = [r for r in res.rows if r["learner"] == "logit"]
    assert np.mean([r["accuracy"] for r in logit]) > 0.85
    assert all(np.isfinite(r["logloss"]) for r in logit)
    svm = [r for r in res.rows if r["learner"] == "svm"]
    assert all(np.isnan(r["logloss"]) and r["missing"] == ["logloss", "auc"] for r in svm)
    assert sum(logit[0]["test_classes"].values()) == logit[0]["n_test"]
    assert "prediction" in logit[0] and "prediction" not in res.table()[0]


def test_tuner_nested_resampling():
    from sklearn.base import clone
    from sklearn.linear_model import Ridge

    from trajflow.ml import Tuner, benchmark

    task = _task()
    tun = Tuner(Ridge(), {"alpha": [1e-3, 1.0, 1e3]}, GroupCV("vehicle", 3), "rmse")
    with pytest.raises(TypeError):
        tun.fit(task.X, task.y)
    assert clone(tun).get_params()["params"] == {"alpha": [1e-3, 1.0, 1e3]}
    res = benchmark(task, {"ridge_tuned": tun}, GroupCV("vehicle", 4), with_baseline=False)
    for r in res.rows:
        assert r["tuned"] == {"alpha": 0.001}
    t = clone(tun).fit_task(task.subset(np.arange(90)))
    assert t.inner_splits_["n"] == 90 and t.n_candidates_ == 3 and t.best_score_ > 0
    with pytest.raises(LeakageError):
        Tuner(Ridge(), {"alpha": [1.0]}, RowCV(3)).fit_task(task)
    with pytest.raises(ValueError, match="descriptive"):
        Tuner(Ridge(), {"alpha": [1.0]}, GroupCV("vehicle", 3), "bias").fit_task(task)
    rnd = Tuner(
        Ridge(), {"alpha": [0.1, 1.0, 10.0]}, GroupCV("vehicle", 3), search="random", n_iter=2
    ).fit_task(task)
    assert rnd.n_candidates_ == 2


def test_small_helpers():
    from sklearn.linear_model import LinearRegression, Ridge

    from trajflow.ml import Tuner, benchmark, get_measure, learner_kind

    t = Tuner(Ridge(), {"alpha": [1.0]}, GroupCV("vehicle", 3))
    assert t.set_params(n_iter=3).n_iter == 3 and t.learner_kind == "regression"
    with pytest.raises(ValueError):
        t.set_params(bogus=1)
    with pytest.raises(ValueError, match="search"):
        Tuner(Ridge(), {"alpha": [1.0]}, GroupCV("vehicle", 3), search="x").fit_task(_task())
    assert learner_kind(object()) is None
    with pytest.raises(KeyError):
        get_measure("nope")
    yc = np.array(["a", "b", "c", "a"])
    pr = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
    assert MEASURES["auc"](yc, pr, np.array(["a", "b", "c"])) == 1.0
    assert np.isnan(MEASURES["auc"](np.array(["a"]), pr[:1, :2], np.array(["a", "b"])))
    assert MEASURES["f1_macro"](yc, yc) == 1.0
    res = benchmark(
        _task(),
        [LinearRegression(), LinearRegression()],
        GroupCV("vehicle", 3),
        with_baseline=False,
    )
    assert set(res.learners) == {"LinearRegression", "LinearRegression#2"}
    with pytest.raises(ValueError, match="unique"):
        benchmark([_task(), _task()], [LinearRegression()], GroupCV("vehicle", 3))
