"""Leakage-safe machine learning on trajectory data (an mlr3-like layer over scikit-learn).

trajflow adds only what scikit-learn lacks for trajectory data; learners, pipelines, searches and
splitters stay scikit-learn objects:

* :mod:`.task`: :class:`Design` (units, groups, times, protected groups) and :class:`Task`
  (features, target, kind, evaluation question);
* :mod:`.resampling`: grouped, transfer, time-ordered (purged, embargo) and explicit splits,
  instantiated once and recorded by fingerprint;
* :mod:`.leakage`: :func:`check_splits` and :class:`LeakageError`;
* :mod:`.measures`: measures with explicit formulas;
* :mod:`.benchmark`: :func:`benchmark` / :func:`resample` over tasks x learners x resamplings,
  with a baseline, per-fold rows, uncertainty summaries and run records;
* :mod:`.tuning`: :class:`Tuner` for nested resampling.

Every strategy and measure is extensible (:data:`RESAMPLINGS`, :data:`MEASURES`; see
:mod:`trajflow.registry` and :mod:`trajflow.testing`).

The same splits drive model calibration: :func:`trajflow.fitting.cross_calibrate`. Needs
``pip install trajflow[ml]`` for learners and benchmarks; tasks, designs and splits need numpy
only.

>>> import numpy as np
>>> from trajflow.ml import Design, GroupCV
>>> d = Design(6, {"vehicle": [1, 1, 2, 2, 3, 3]})
>>> len(GroupCV("vehicle", folds=3).instantiate(d))
3
"""

from trajflow.ml.benchmark import (
    ML_PACKAGES,
    BenchmarkResult,
    baseline,
    benchmark,
    describe_learner,
    learner_kind,
    resample,
    summarise,
)
from trajflow.ml.leakage import LeakageError, LeakageWarning, check_splits
from trajflow.ml.measures import DEFAULT_MEASURES, MEASURES, Measure, get_measure
from trajflow.ml.resampling import (
    RESAMPLINGS,
    Custom,
    FromSklearn,
    GroupCV,
    Holdout,
    LeaveOneGroupOut,
    Resampling,
    RowCV,
    Splits,
    TimeForward,
    WithinGroupTime,
    get_resampling,
)
from trajflow.ml.task import KINDS, PROTECTED_GROUPS, Design, Task, group_key
from trajflow.ml.tuning import Tuner

__all__ = [
    "DEFAULT_MEASURES",
    "KINDS",
    "MEASURES",
    "ML_PACKAGES",
    "PROTECTED_GROUPS",
    "RESAMPLINGS",
    "BenchmarkResult",
    "Custom",
    "Design",
    "FromSklearn",
    "GroupCV",
    "Holdout",
    "LeakageError",
    "LeakageWarning",
    "LeaveOneGroupOut",
    "Measure",
    "Resampling",
    "RowCV",
    "Splits",
    "Task",
    "TimeForward",
    "Tuner",
    "WithinGroupTime",
    "baseline",
    "benchmark",
    "check_splits",
    "describe_learner",
    "get_measure",
    "get_resampling",
    "group_key",
    "learner_kind",
    "resample",
    "summarise",
]
