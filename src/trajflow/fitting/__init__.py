r"""Calibration of car-following models: objectives, evaluation budget, optimizers, runner.

>>> import numpy as np
>>> from trajflow.behavior.car_following import IDM, LeaderInput, EpisodeData
>>> from trajflow.fitting import calibrate
>>> t = np.arange(0, 20, 0.1)
>>> lead = LeaderInput(t, 30 + 20 * t, np.full(t.size, 20.0))
>>> sim = IDM().simulate(lead, 0.0, 20.0, {"T": 1.2})
>>> ep = EpisodeData(0, 1, lead, sim.x, sim.v, sim.gap, sim.a)
>>> res = calibrate(IDM(), [ep], optimizer="random", budget=50, free=["T"])
>>> res.best.n_evals
50

* :mod:`.objectives`: exact goodness-of-fit formulas (RMSE, NRMSE, MAE of gap, speed,
  acceleration; relative, Theil, mixed and likelihood forms; pooling; composite objectives) and
  evaluation metrics;
* :mod:`.problem`: the problem on the unit cube and the evaluation-counting policy;
  :func:`calibration_problem` for :mod:`trajflow.optim` benchmarks;
* :mod:`.optimizers`: the adapters of :mod:`trajflow.optim` (random search, scipy, cma, pymoo,
  optuna, nevergrad, mealpy), same registry;
* :mod:`.runner`: multi-seed :func:`calibrate`, held-out :func:`evaluate`, run records;
* :mod:`.cross`: :func:`cross_calibrate` over the leakage-checked splits of :mod:`trajflow.ml`;
* :mod:`.identifiability`: Hessian conditioning, parameter correlations, standard errors (nll)
  and profile objectives;
* approaches (``approach=`` of :func:`calibrate`): ``"global"`` (whole-episode simulation),
  ``"local"`` (one-step predictions, :mod:`.local`) and ``"platoon"`` (closed-loop platoons,
  :mod:`.platoon`);
* :mod:`.likelihood`: maximum likelihood of one-step transitions (stochastic models such as
  Krauss, or Gaussian errors), standard errors, AIC and BIC;
* :mod:`.recovery`: parameter-recovery studies of measurement and driver estimation errors.
"""

from trajflow.fitting.cross import (
    CrossCalibration,
    FoldCalibration,
    cross_calibrate,
    episode_design,
)
from trajflow.fitting.identifiability import Identifiability, Profile, identifiability, profile
from trajflow.fitting.likelihood import (
    LikelihoodFit,
    fit_likelihood,
    transition_logpdf,
    transition_nll,
)
from trajflow.fitting.local import next_speeds, one_step, supports_local
from trajflow.fitting.objectives import (
    DIMENSIONLESS,
    METRICS,
    POOLING,
    Composite,
    Objective,
    ObjectiveFunction,
    metrics,
)
from trajflow.fitting.optimizers import (
    OPTIMIZERS,
    DifferentialEvolution,
    Optimizer,
    RandomSearch,
    ScipyMinimize,
    get_optimizer,
)
from trajflow.fitting.platoon import PlatoonData, platoon_comparisons, platoon_data
from trajflow.fitting.problem import (
    APPROACHES,
    BudgetExhausted,
    Problem,
    calibration_problem,
    comparisons,
    data_step,
)
from trajflow.fitting.recovery import (
    RECOVERY_APPROACHES,
    Recovery,
    measurement_error,
    recovery_study,
)
from trajflow.fitting.runner import (
    COMPARABLE_KEYS,
    INITS,
    CalibrationResult,
    Run,
    calibrate,
    compare_settings,
    episodes_fingerprint,
    evaluate,
)

__all__ = [
    "APPROACHES",
    "RECOVERY_APPROACHES",
    "LikelihoodFit",
    "PlatoonData",
    "Recovery",
    "comparisons",
    "data_step",
    "fit_likelihood",
    "measurement_error",
    "next_speeds",
    "one_step",
    "platoon_comparisons",
    "platoon_data",
    "recovery_study",
    "supports_local",
    "transition_logpdf",
    "transition_nll",
    "COMPARABLE_KEYS",
    "DIMENSIONLESS",
    "Identifiability",
    "Profile",
    "identifiability",
    "profile",
    "INITS",
    "METRICS",
    "OPTIMIZERS",
    "POOLING",
    "BudgetExhausted",
    "CalibrationResult",
    "Composite",
    "CrossCalibration",
    "DifferentialEvolution",
    "FoldCalibration",
    "Objective",
    "ObjectiveFunction",
    "Optimizer",
    "Problem",
    "RandomSearch",
    "Run",
    "ScipyMinimize",
    "calibrate",
    "calibration_problem",
    "compare_settings",
    "cross_calibrate",
    "episode_design",
    "episodes_fingerprint",
    "evaluate",
    "get_optimizer",
    "metrics",
]
