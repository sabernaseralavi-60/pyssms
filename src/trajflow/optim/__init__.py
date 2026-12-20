r"""Unified optimisation: search spaces, counted problems, optimizer adapters, fair comparison.

>>> from trajflow.optim import get_test_problem, optimize
>>> res = optimize(get_test_problem("sphere", 3), optimizer="random", budget=50, seeds=(0, 1))
>>> [r.n_evals for r in res.runs]
[50, 50]

* :mod:`.space`: real (linear or log), integer, categorical and conditional dimensions encoded
  on the unit cube;
* :mod:`.problem`: evaluation budget, counting, constraints, invalid values, cache, stochastic
  objectives with per-evaluation seeds, parallel batches;
* :mod:`.adapters`: :data:`OPTIMIZERS` (random, scipy, cma, pymoo, optuna, nevergrad, mealpy);
* :mod:`.runner`: multi-seed :func:`optimize`, :func:`compare_optimizers`, :func:`benchmark`;
* :mod:`.profiles`: convergence test, performance and data profiles, ranks and tests,
  hypervolume, IGD, IGD+;
* :mod:`.functions`: :data:`TEST_PROBLEMS` with known optima and Pareto fronts.
"""

from trajflow.optim.adapters import (
    CMAES,
    OPTIMIZERS,
    DifferentialEvolution,
    Mealpy,
    Nevergrad,
    Optimizer,
    Optuna,
    Pymoo,
    RandomSearch,
    ScipyMinimize,
    get_optimizer,
)
from trajflow.optim.functions import TEST_PROBLEMS, ProblemSpec, get_test_problem
from trajflow.optim.problem import INVALID_POLICIES, BudgetExhausted, Problem, pareto_mask
from trajflow.optim.profiles import (
    average_ranks,
    data_profile,
    evaluations_to_target,
    friedman_test,
    hypervolume,
    igd,
    igd_plus,
    pairwise_wilcoxon,
    performance_profile,
)
from trajflow.optim.runner import (
    INITS,
    Benchmark,
    Comparison,
    OptimizationResult,
    OptimRun,
    benchmark,
    compare_optimizers,
    optimize,
)
from trajflow.optim.space import Categorical, Dimension, Integer, Real, SearchSpace

__all__ = [
    "CMAES",
    "INITS",
    "INVALID_POLICIES",
    "OPTIMIZERS",
    "TEST_PROBLEMS",
    "Benchmark",
    "BudgetExhausted",
    "Categorical",
    "Comparison",
    "DifferentialEvolution",
    "Dimension",
    "Integer",
    "Mealpy",
    "Nevergrad",
    "OptimRun",
    "OptimizationResult",
    "Optimizer",
    "Optuna",
    "Problem",
    "ProblemSpec",
    "Pymoo",
    "RandomSearch",
    "Real",
    "ScipyMinimize",
    "SearchSpace",
    "average_ranks",
    "benchmark",
    "compare_optimizers",
    "data_profile",
    "evaluations_to_target",
    "friedman_test",
    "get_optimizer",
    "get_test_problem",
    "hypervolume",
    "igd",
    "igd_plus",
    "optimize",
    "pairwise_wilcoxon",
    "pareto_mask",
    "performance_profile",
]
