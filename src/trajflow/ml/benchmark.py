"""Resample and benchmark scikit-learn compatible learners on tasks (mlr3-like).

Learners are ordinary scikit-learn estimators or pipelines; no new learner abstraction. For each
fold a fresh ``sklearn.base.clone`` of the learner is fitted on the training rows only, so every
learned preprocessing step (scaling, imputation, feature selection, ...) inside a ``Pipeline``
sees training data only. Learners with a ``fit_task(task)`` method (:class:`~.tuning.Tuner`)
receive the training rows as a task, so their inner resampling respects the groups (nested
resampling).

Fairness: :func:`benchmark` instantiates each resampling once per task and gives the same splits
to every learner, including the baseline (``DummyRegressor(mean)`` or ``DummyClassifier(prior)``).
Fold values of one resampling are not independent, so the plain t interval of
:func:`summarise` is descriptive; ``corrected=True`` applies the Nadeau and Bengio (2003)
variance correction ``(1/k + n_test/n_train)``.
"""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.ml.measures import DEFAULT_MEASURES, Measure, get_measure
from trajflow.ml.resampling import Resampling, Splits
from trajflow.ml.task import Task
from trajflow.summary import Describable

#: Packages whose versions are written into benchmark records.
__all__ = [
    "BenchmarkResult",
    "ML_PACKAGES",
    "baseline",
    "benchmark",
    "describe_learner",
    "learner_kind",
    "resample",
    "summarise",
]


ML_PACKAGES = ("trajflow", "numpy", "scipy", "scikit-learn", "pandas")


def _jsonable(v: Any) -> Any:
    try:
        json.dumps(v)
        return v
    except (TypeError, ValueError):
        if isinstance(v, Mapping):
            return {str(k): _jsonable(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [_jsonable(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return repr(v)


def learner_kind(est: Any) -> str | None:
    """``"regression"``, ``"classification"`` or ``None`` (unknown) for a learner."""
    k = getattr(est, "learner_kind", None)
    if k is not None:
        return str(k)
    try:
        from sklearn.base import is_classifier, is_regressor

        with warnings.catch_warnings():  # objects without scikit-learn tags
            warnings.simplefilter("ignore")
            if is_classifier(est):
                return "classification"
            if is_regressor(est):
                return "regression"
    except Exception:  # noqa: BLE001 - foreign objects
        pass
    return None


def describe_learner(est: Any) -> dict[str, Any]:
    """Class and constructor parameters (non-serialisable values as ``repr``)."""
    params = est.get_params(deep=False) if hasattr(est, "get_params") else {}
    return {"class": f"{type(est).__module__}.{type(est).__qualname__}",
            "params": _jsonable(params), "kind": learner_kind(est)}  # fmt: skip


def summarise(values: Sequence[float], level: float = 0.95, ratio: float | None = None
              ) -> dict[str, float]:  # fmt: skip
    """Mean, SD, standard error and a t interval of fold values (finite values only).

    Args:
        values: One value per fold.
        level: Confidence level.
        ratio: ``n_test / n_train``; when given, the variance of the mean is
            ``s^2 (1/k + ratio)`` (Nadeau and Bengio, 2003) instead of ``s^2 / k``.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    k = int(v.size)
    nan = float("nan")
    if k == 0:
        return {"n": 0, "mean": nan, "sd": nan, "se": nan, "ci_low": nan, "ci_high": nan}
    mean = float(v.mean())
    if k < 2:
        return {"n": 1, "mean": mean, "sd": nan, "se": nan, "ci_low": nan, "ci_high": nan}
    sd = float(v.std(ddof=1))
    se = sd * float(np.sqrt(1 / k + ratio)) if ratio is not None else sd / float(np.sqrt(k))
    try:
        from scipy.stats import t as student

        q = float(student.ppf(0.5 + level / 2, k - 1))
    except ImportError:  # pragma: no cover - scipy comes with scikit-learn
        q = nan
    return {"n": k, "mean": mean, "sd": sd, "se": se, "ci_low": mean - q * se,
            "ci_high": mean + q * se}  # fmt: skip


def _measures(task: Task, measures: Sequence[str | Measure] | None) -> list[Measure]:
    ms = [get_measure(m) for m in (measures or DEFAULT_MEASURES[task.kind])]
    bad = [m.name for m in ms if m.kind != task.kind]
    if bad:
        raise ValueError(f"measures {bad} do not fit a {task.kind} task")
    return ms


def _fold(task: Task, learner: Any, tr: Any, te: Any, ms: Sequence[Measure],
          keep: bool) -> dict[str, Any]:  # fmt: skip
    from sklearn.base import clone

    est = clone(learner)
    t0 = time.perf_counter()
    if hasattr(est, "fit_task"):
        est.fit_task(task.subset(tr))
    else:
        est.fit(*task.rows(tr))
    t1 = time.perf_counter()
    X, y = task.rows(te)
    pred = est.predict(X)
    need_p = any(m.proba for m in ms)
    proba = est.predict_proba(X) if need_p and hasattr(est, "predict_proba") else None
    t2 = time.perf_counter()
    classes = getattr(est, "classes_", None)
    row: dict[str, Any] = {"n_train": int(np.size(tr)), "n_test": int(np.size(te))}
    missing = []
    for m in ms:
        if m.proba and proba is None:
            row[m.name] = float("nan")
            missing.append(m.name)
        else:
            row[m.name] = m(y, proba if m.proba else pred, classes)
    row["fit_time_s"], row["predict_time_s"] = t1 - t0, t2 - t1
    if missing:
        row["missing"] = missing
    if task.kind == "classification":
        row["train_classes"], row["test_classes"] = task.class_counts(tr), task.class_counts(te)
    if hasattr(est, "best_params_"):
        row["tuned"] = _jsonable(dict(est.best_params_))
    if keep:
        row["prediction"] = {"test": np.asarray(te).tolist(), "pred": _jsonable(np.asarray(
            pred).tolist())}  # fmt: skip
    return row


@dataclass
class BenchmarkResult(Describable):
    """Per-fold rows and descriptions of tasks, learners, splits and measures.

    Attributes:
        rows: One dictionary per task, learner, resampling and fold.
        tasks: :meth:`~.task.Task.describe` by task name.
        learners: :func:`describe_learner` by learner id.
        splits: :meth:`~.resampling.Splits.describe` by ``"task | resampling"``.
        measures: Measure descriptions.
        skipped: Learner-task pairs of incompatible kinds.
    """

    rows: list[dict[str, Any]] = field(default_factory=list)
    tasks: dict[str, Any] = field(default_factory=dict)
    learners: dict[str, Any] = field(default_factory=dict)
    splits: dict[str, Any] = field(default_factory=dict)
    measures: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def table(self) -> list[dict[str, Any]]:
        """The per-fold rows (without stored predictions)."""
        return [{k: v for k, v in r.items() if k != "prediction"} for r in self.rows]

    def to_frame(self) -> Any:
        """:meth:`table` as a pandas data frame (needs pandas)."""
        import pandas as pd

        return pd.DataFrame(self.table())

    def aggregate(self, level: float = 0.95, corrected: bool = False) -> list[dict[str, Any]]:
        """:func:`summarise` per task, learner, resampling and measure."""
        out = []
        names = [m["name"] for m in self.measures]
        keys = list(dict.fromkeys((r["task"], r["learner"], r["resampling"]) for r in self.rows))
        for key in keys:
            rs = [r for r in self.rows if (r["task"], r["learner"], r["resampling"]) == key]
            ratio = float(np.mean([r["n_test"] / r["n_train"] for r in rs])) if corrected else None
            for m in names:
                if m in rs[0]:
                    out.append(
                        {
                            "task": key[0],
                            "learner": key[1],
                            "resampling": key[2],
                            "measure": m,
                            **summarise([r[m] for r in rs], level, ratio),
                        }
                    )
        return out

    def record(self, repo: str | Path | None = None, note: str = "") -> dict[str, Any]:
        """Run record (:func:`trajflow.provenance.run_record`) with rows and aggregates."""
        from trajflow.provenance import run_record

        cfg = {
            "learners": self.learners,
            "measures": self.measures,
            "resamplings": {k: v["resampling"] for k, v in self.splits.items()},
        }
        rec = run_record(
            config=_jsonable(cfg),
            data=_jsonable({"tasks": self.tasks, "splits": self.splits}),
            packages=ML_PACKAGES,
            repo=repo,
            note=note,
        )
        rec["kind"] = "benchmark"
        rec["rows"] = _jsonable(self.rows)
        rec["aggregate"] = self.aggregate()
        rec["skipped"] = self.skipped
        return rec

    def save(self, path: str | Path, overwrite: bool = False, **kw: Any) -> Path:
        """Write :meth:`record` as JSON."""
        from trajflow.provenance import write_record

        return write_record(self.record(**kw), path, overwrite=overwrite)


def _ids(learners: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
    if isinstance(learners, Mapping):
        return dict(learners)
    out: dict[str, Any] = {}
    for est in learners:
        steps = getattr(est, "steps", None)
        base = type(steps[-1][1] if steps else est).__name__
        name, i = base, 2
        while name in out:
            name, i = f"{base}#{i}", i + 1
        out[name] = est
    return out


def baseline(kind: str) -> Any:
    """``DummyRegressor(strategy="mean")`` or ``DummyClassifier(strategy="prior")``."""
    from sklearn.dummy import DummyClassifier, DummyRegressor

    return DummyRegressor(strategy="mean") if kind == "regression" else DummyClassifier(
        strategy="prior")  # fmt: skip


def benchmark(
    tasks: Task | Sequence[Task],
    learners: Mapping[str, Any] | Sequence[Any],
    resamplings: Resampling | Sequence[Resampling],
    measures: Sequence[str | Measure] | None = None,
    with_baseline: bool = True,
    store_predictions: bool = False,
) -> BenchmarkResult:
    """Evaluate every learner on every task under every resampling (same splits for all).

    Args:
        tasks: Tasks (names must be unique).
        learners: Learners by id, or a sequence (ids from the class names).
        resamplings: Strategies; each is instantiated once per task and checked for leakage.
        measures: Default per task kind: :data:`~.measures.DEFAULT_MEASURES`.
        with_baseline: Add :func:`baseline` as learner ``"baseline"``.
        store_predictions: Keep test positions and predictions in the rows (and the record).

    Raises:
        LeakageError: A resampling leaks on a task.
        ValueError: Duplicate task names, or measures of the wrong kind.
    """
    tl = [tasks] if isinstance(tasks, Task) else list(tasks)
    rl = [resamplings] if isinstance(resamplings, Resampling) else list(resamplings)
    if len({t.name for t in tl}) != len(tl):
        raise ValueError("task names must be unique")
    lrn = _ids(learners)
    res = BenchmarkResult()
    labels: list[str] = []
    for r in rl:
        lab, i = r.label, 2
        while lab in labels:
            lab, i = f"{r.label}#{i}", i + 1
        labels.append(lab)
    seen_m: dict[str, Any] = {}
    for task in tl:
        ms = _measures(task, measures)
        seen_m.update({m.name: m.describe() for m in ms})
        res.tasks[task.name] = task.describe()
        here = dict(lrn)
        if with_baseline:
            here = {"baseline": baseline(task.kind), **here}
        for lid, est in here.items():
            res.learners.setdefault(lid, describe_learner(est))
        splits: list[Splits] = [r.instantiate(task) for r in rl]
        for lab, sp in zip(labels, splits, strict=True):
            res.splits[f"{task.name} | {lab}"] = sp.describe(task)
        for lid, est in here.items():
            k = learner_kind(est)
            if k is not None and k != task.kind:
                res.skipped.append({"task": task.name, "learner": lid, "reason": f"{k} learner"})
                continue
            for lab, sp in zip(labels, splits, strict=True):
                for f, (tr, te) in enumerate(sp):
                    row = {"task": task.name, "learner": lid, "resampling": lab, "fold": f}
                    row.update(_fold(task, est, tr, te, ms, store_predictions))
                    res.rows.append(row)
    res.measures = list(seen_m.values())
    return res


def resample(task: Task, learner: Any, resampling: Resampling,
             measures: Sequence[str | Measure] | None = None,
             store_predictions: bool = False) -> BenchmarkResult:  # fmt: skip
    """One learner on one task under one resampling (no baseline); see :func:`benchmark`."""
    return benchmark(task, {"learner": learner}, resampling, measures, with_baseline=False,
                     store_predictions=store_predictions)  # fmt: skip
