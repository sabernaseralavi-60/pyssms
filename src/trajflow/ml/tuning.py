"""Nested resampling: hyperparameter search inside the training folds.

:class:`Tuner` wraps scikit-learn's ``GridSearchCV`` / ``RandomizedSearchCV`` and gives them the
inner folds of a trajflow :class:`~.resampling.Resampling` instantiated on the outer training rows
only, so the groups are respected at both levels and tuning never sees the outer test rows. The
search is scored with a :class:`~.measures.Measure` (sign handled here).

Besides ``"grid"`` and ``"random"``, ``search`` may name any optimizer of
:data:`trajflow.optim.OPTIMIZERS` (``"optuna-tpe"``, ``"cma-es"``, ``"pymoo-ga"``, a plugin, ...):
``params`` is then a :class:`trajflow.optim.SearchSpace` (or a list of its dimensions), ``n_iter``
the evaluation budget and ``seed`` the run's seed. Each evaluation is the mean inner-fold value
of the measure, computed on exactly the same inner folds as the scikit-learn searches. With a
``SearchSpace``, ``"random"`` is the optim random search (uniform on the space), so that it can be
compared with the other optimizers on the same budget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from trajflow.ml.measures import Measure, get_measure
from trajflow.ml.resampling import Resampling
from trajflow.ml.task import Task

__all__ = [
    "SEARCHES",
    "Tuner",
]


SEARCHES = ("grid", "random")


class Tuner:
    """A learner that tunes ``estimator`` on its training task, then refits the best settings.

    Args:
        estimator: scikit-learn estimator or pipeline.
        params: Parameter grid (``"grid"``) or distributions (``"random"``), in scikit-learn's
            ``step__param`` notation.
        inner: Inner resampling (for instance ``GroupCV("vehicle", 3)``).
        measure: Measure to optimise.
        search: ``"grid"`` or ``"random"``.
        n_iter: Candidates of a random search.
        seed: Seed of a random search.
    """

    def __init__(self, estimator: Any, params: Mapping[str, Any] | Sequence[Mapping[str, Any]],
                 inner: Resampling, measure: str | Measure = "rmse", search: str = "grid",
                 n_iter: int = 20, seed: int = 0) -> None:  # fmt: skip
        """Store settings (scikit-learn convention: no validation here)."""
        self.estimator, self.params, self.inner, self.measure = estimator, params, inner, measure
        self.search, self.n_iter, self.seed = search, n_iter, seed

    _PARAMS = ("estimator", "params", "inner", "measure", "search", "n_iter", "seed")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor parameters."""
        return {k: getattr(self, k) for k in self._PARAMS}

    def set_params(self, **kw: Any) -> Tuner:
        """Set constructor parameters."""
        for k, v in kw.items():
            if k not in self._PARAMS:
                raise ValueError(f"invalid parameter {k!r}")
            setattr(self, k, v)
        return self

    @property
    def learner_kind(self) -> str | None:
        """Kind of the wrapped estimator."""
        from trajflow.ml.benchmark import learner_kind

        return learner_kind(self.estimator)

    def fit(self, X: Any, y: Any) -> Tuner:
        """Not supported: the inner resampling needs the groups (use :meth:`fit_task`)."""
        raise TypeError("Tuner needs the task's groups: call fit_task(task) or use benchmark()")

    def fit_task(self, task: Task) -> Tuner:
        """Search on ``task`` with the inner folds, then refit the best candidate on all rows.

        Sets ``best_params_``, ``best_score_`` (in the measure's own sign), ``best_estimator_``,
        ``n_candidates_``, ``inner_splits_`` and, for classifiers, ``classes_``.
        """
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

        m = get_measure(self.measure)
        if m.minimize is None:
            raise ValueError(f"measure {m.name!r} is descriptive and cannot be optimised")
        from trajflow.optim import OPTIMIZERS

        if self.search not in SEARCHES and self.search not in OPTIMIZERS:
            raise ValueError(f"search must be one of {SEARCHES} or an optimizer of "
                             f"trajflow.optim.OPTIMIZERS")  # fmt: skip
        sign = -1.0 if m.minimize else 1.0
        splits = self.inner.instantiate(task)
        from trajflow.optim import SearchSpace

        if self.search not in SEARCHES or isinstance(self.params, SearchSpace):
            # a SearchSpace always goes to trajflow.optim ("random" is then its random search)
            return self._fit_optim(task, m, sign, splits)

        def scorer(est: Any, X: Any, y: Any) -> float:
            p = est.predict_proba(X) if m.proba else est.predict(X)
            return sign * m(y, p, getattr(est, "classes_", None))

        common = {"scoring": scorer, "cv": list(splits), "refit": True, "error_score": "raise"}
        s = (GridSearchCV(self.estimator, self.params, **common) if self.search == "grid" else
             RandomizedSearchCV(self.estimator, self.params, n_iter=self.n_iter,
                                random_state=self.seed, **common))  # fmt: skip
        s.fit(task.X, task.y)
        self.best_estimator_ = s.best_estimator_
        self.best_params_ = dict(s.best_params_)
        self.best_score_ = sign * float(s.best_score_)
        self.n_candidates_ = len(s.cv_results_["params"])
        self.inner_splits_ = splits.describe(task)
        if hasattr(s.best_estimator_, "classes_"):
            self.classes_ = s.best_estimator_.classes_
        return self

    def _fit_optim(self, task: Task, m: Measure, sign: float, splits: Any) -> Tuner:
        from sklearn.base import clone
        from sklearn.model_selection import cross_validate

        from trajflow.optim import SearchSpace, optimize

        prm: Any = self.params
        space = prm if isinstance(prm, SearchSpace) else SearchSpace(prm)

        def scorer(est: Any, X: Any, y: Any) -> float:
            p = est.predict_proba(X) if m.proba else est.predict(X)
            return sign * m(y, p, getattr(est, "classes_", None))

        def loss(params: dict[str, Any]) -> float:
            est = clone(self.estimator).set_params(**params)
            sc = cross_validate(est, task.X, task.y, cv=list(splits), scoring=scorer,
                                error_score="raise")["test_score"]  # fmt: skip
            return -float(sc.mean())

        loss.__name__ = "inner-fold loss"
        res = optimize(loss, space, optimizer=self.search, budget=int(self.n_iter),
                       seeds=(int(self.seed),))  # fmt: skip
        run = res.runs[0]
        if run.best_params is None:
            raise ValueError("no valid candidate was found")
        self.best_params_ = dict(run.best_params)
        self.best_score_ = -sign * run.best_value
        self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_)
        self.best_estimator_.fit(task.X, task.y)
        self.n_candidates_ = run.n_evals
        self.inner_splits_ = splits.describe(task)
        self.optimization_ = res
        if hasattr(self.best_estimator_, "classes_"):
            self.classes_ = self.best_estimator_.classes_
        return self

    def predict(self, X: Any) -> Any:
        """Predictions of the refitted best estimator."""
        return self.best_estimator_.predict(X)

    def predict_proba(self, X: Any) -> Any:
        """Class probabilities of the refitted best estimator."""
        return self.best_estimator_.predict_proba(X)
