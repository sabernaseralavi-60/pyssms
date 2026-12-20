r"""Performance measures with explicit formulas.

With errors :math:`e_i = \hat y_i - y_i` (prediction minus observation, as in
:mod:`trajflow.fitting`):

==================== ====================================================== ========== ======
name                 formula                                                unit       better
==================== ====================================================== ========== ======
``rmse``             :math:`\sqrt{\sum e_i^2 / n}`                          of target  lower
``mae``              :math:`\sum |e_i| / n`                                 of target  lower
``bias``             :math:`\sum e_i / n`                                   of target  near 0
``r2``               :math:`1 - \sum e_i^2 / \sum (y_i - \bar y)^2`         -          higher
``accuracy``         share of correct labels                                -          higher
``balanced_accuracy`` mean recall over the classes present in ``y``         -          higher
``logloss``          :math:`-\sum \log p_{i,y_i} / n`, p clipped at 1e-15   nats       lower
``brier``            :math:`\sum_i \sum_c (p_{ic} - [y_i = c])^2 / n`       -          lower
``auc``              ROC AUC (binary; one-vs-rest macro for more classes)   -          higher
``f1_macro``         unweighted mean of per-class F1                        -          higher
==================== ====================================================== ========== ======

``bias`` is reported, never optimised (``minimize`` is ``None``). ``auc`` and ``f1_macro`` use
scikit-learn.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from trajflow.registry import Registry

__all__ = [
    "DEFAULT_MEASURES",
    "MEASURES",
    "Measure",
    "get_measure",
]


@dataclass(frozen=True)
class Measure:
    """A performance measure.

    Attributes:
        name: Identifier.
        kind: ``"regression"`` or ``"classification"``.
        minimize: ``True`` if lower is better, ``False`` if higher is better, ``None`` for
            descriptive measures.
        proba: Needs class probabilities (``predict_proba``).
        unit: ``"target"`` (the target's unit), ``"nats"`` or ``"-"``.
        fn: ``fn(y_true, prediction, classes) -> float``.
    """

    name: str
    kind: str
    minimize: bool | None
    proba: bool
    unit: str
    fn: Callable[[Any, Any, Any], float]

    def __call__(self, y_true: Any, pred: Any, classes: Any = None) -> float:
        """Value of the measure."""
        return float(self.fn(np.asarray(y_true), np.asarray(pred), classes))

    def describe(self) -> dict[str, Any]:
        """Name, kind, direction and unit."""
        return {"name": self.name, "kind": self.kind, "minimize": self.minimize,
                "proba": self.proba, "unit": self.unit}  # fmt: skip


def _e(y: Any, p: Any) -> Any:
    return p.astype(float) - y.astype(float)


def _r2(y: Any, p: Any, _: Any) -> float:
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum(_e(y, p) ** 2)) / sst if sst > 0 else float("nan")


def _bacc(y: Any, p: Any, _: Any) -> float:
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def _onehot(y: Any, classes: Any) -> Any:
    cl = np.asarray(classes)
    idx = np.searchsorted(cl, y)
    if (idx >= cl.size).any() or (cl[np.minimum(idx, cl.size - 1)] != y).any():
        raise ValueError("test labels not among the learner's classes")
    out = np.zeros((y.size, cl.size))
    out[np.arange(y.size), idx] = 1.0
    return out


def _logloss(y: Any, p: Any, classes: Any) -> float:
    pt = np.sum(np.clip(p, 1e-15, 1.0) * _onehot(y, classes), axis=1)
    return float(-np.mean(np.log(pt)))


def _brier(y: Any, p: Any, classes: Any) -> float:
    return float(np.mean(np.sum((p - _onehot(y, classes)) ** 2, axis=1)))


def _auc(y: Any, p: Any, classes: Any) -> float:
    from sklearn.metrics import roc_auc_score

    if np.unique(y).size < 2:
        return float("nan")
    if len(classes) == 2:
        return float(roc_auc_score(y == classes[1], p[:, 1]))
    return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(classes)))


def _f1(y: Any, p: Any, _: Any) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, p, average="macro"))


def _validate_measure(m: Any) -> None:
    if not isinstance(m, Measure):
        raise TypeError("a measure must be a trajflow.ml.Measure")
    if m.kind not in ("regression", "classification"):
        raise ValueError(f"measure {m.name!r}: kind must be regression or classification")


R, C = "regression", "classification"
#: Measures by name (case-insensitive); extend with ``MEASURES.register(Measure(...))`` or the
#: entry-point group ``trajflow.measures`` (see :mod:`trajflow.registry`).
MEASURES: Registry[Measure] = Registry("measure", "trajflow.measures", _validate_measure)
for _m in (
    Measure("rmse", R, True, False, "target", lambda y, p, _: np.sqrt(np.mean(_e(y, p) ** 2))),
    Measure("mae", R, True, False, "target", lambda y, p, _: np.mean(np.abs(_e(y, p)))),
    Measure("bias", R, None, False, "target", lambda y, p, _: np.mean(_e(y, p))),
    Measure("r2", R, False, False, "-", _r2),
    Measure("accuracy", C, False, False, "-", lambda y, p, _: np.mean(y == p)),
    Measure("balanced_accuracy", C, False, False, "-", _bacc),
    Measure("logloss", C, True, True, "nats", _logloss),
    Measure("brier", C, True, True, "-", _brier),
    Measure("auc", C, False, True, "-", _auc),
    Measure("f1_macro", C, False, False, "-", _f1),
):  # fmt: skip
    MEASURES._builtin(_m.name, _m)

#: Default measures per task kind.
DEFAULT_MEASURES = {R: ("rmse", "mae", "r2", "bias"),
                    C: ("accuracy", "balanced_accuracy", "logloss")}  # fmt: skip


def get_measure(m: str | Measure) -> Measure:
    """Measure by name (or the measure itself)."""
    if isinstance(m, Measure):
        return m
    try:
        return MEASURES[m]
    except KeyError:
        raise KeyError(f"unknown measure {m!r}; available: {sorted(MEASURES)}") from None
