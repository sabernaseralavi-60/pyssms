# Optimisation (optim)

One optimisation layer for every search in the package: car-following calibration, ML hyperparameter search, FD and likelihood fits, and fair benchmarks of optimizers. The base install needs only numpy (random search); `pip install trajflow[optim]` adds scipy, cma, pymoo, optuna (with cmaes) and nevergrad. mealpy is installed on its own (`pip install mealpy`): its releases pin an old numpy, the adapter is tested with numpy 2.2.

```python
from trajflow.optim import benchmark, get_test_problem, optimize

res = optimize(get_test_problem("rosenbrock", 4), optimizer="cma-es", budget=500, seeds=range(10))
res.summary()                      # best value over seeds, evaluations, terminations
bm = benchmark([get_test_problem(n, 4) for n in ("sphere", "rosenbrock", "rastrigin")],
               ["random", "nelder-mead", "cma-es", "optuna-tpe"], budget=400, seeds=range(5))
bm.data_profile(kappas=[10, 50, 100], tau=1e-3)
bm.ranks()                         # average ranks, Friedman test, pairwise Wilcoxon (Holm)
```

## Search spaces

`SearchSpace([Real("T", 0.5, 3.0, unit="s"), Real("alpha", 1e-4, 10, log=True), Integer("depth", 1, 8), Categorical("kernel", ("lin", "rbf")), Real("gamma", 1e-3, 1, log=True, condition=("kernel", "rbf"))])`. Every dimension owns one coordinate of the unit cube, so every optimizer sees the same encoded space:

| dimension | decoding of `u` in [0, 1] |
|---|---|
| `Real` | `lower + u (upper - lower)`; log: `exp(log lower + u (log upper - log lower))` |
| `Integer` | `upper - lower + 1` equal bins (log: the real log map, rounded) |
| `Categorical` | one equal bin per choice, in order |

A conditional dimension keeps its coordinate but is left out of the parameters unless its parent's value is allowed. Adapters therefore always see real coordinates: optuna's own categorical handling, for instance, is not used, so the comparison stays on one space.

## Problem and counting

`Problem(fun, space, budget, ...)` is what an optimizer calls. The rules are those of [calibration](fitting.md) and apply to every adapter:

* every call counts (invalid, infeasible and repeated points included); with `cache=True`, a point whose decoded parameters repeat an earlier one is served from the cache and counted in `n_cache_hits`, not in the budget (integer and categorical spaces);
* constraints `g(params) <= 0` are checked first; an infeasible point is not passed to the objective and gets the invalid value; the total violation is recorded;
* invalid evaluations (objective raises `ValueError` or returns a non-finite value) return `inf` (default), a fixed `penalty` (plus the violation), or re-raise (`invalid="raise"`);
* the call beyond the budget raises `BudgetExhausted`; the best point (or the non-dominated set) is kept by the problem;
* a stochastic objective (`stochastic=True`) is called as `fun(params, rng)`, with evaluation `i` drawing from `SeedSequence(seed, spawn_key=(i,))`: its values do not depend on evaluation order or threads, so `Problem.batch(U, n_jobs=4)` gives the same numbers as a loop.

Rank-based methods (CMA-ES, pymoo, optuna, nevergrad, mealpy) receive an invalid value replaced by one worse than every finite value seen so far; the record keeps the true value. A run whose first points are all invalid gives such a method no information (CMA-ES then stops by its flat-fitness rule).

## Adapters

| name | method | uses `x0` |
|---|---|---|
| `random` | uniform random search (baseline; one or several objectives) | yes |
| `nelder-mead`, `powell`, `l-bfgs-b` | `scipy.optimize.minimize` on the cube (finite differences count) | yes |
| `differential-evolution` | `scipy.optimize.differential_evolution`, `polish=False` | no |
| `cma-es` | `cma` ask and tell, bounds [0, 1], `sigma0=0.3` | yes |
| `pymoo-ga`, `pymoo-de`, `pymoo-pso` | pymoo single-objective algorithms | no |
| `pymoo-nsga2`, `pymoo-nsga3` | pymoo multi-objective algorithms (NSGA-III: Das–Dennis directions, 12 partitions) | no |
| `optuna-tpe`, `optuna-cmaes`, `optuna-gp` | optuna samplers (CMA-ES needs `cmaes`, GP needs `torch`); the first trial is `x0` | yes |
| `nevergrad` | any optimizer of nevergrad's registry (default `NGOpt`, told the budget) | yes |
| `mealpy` | any mealpy optimizer (default `OriginalGWO`, `pop_size=20`) | no |

Native options pass through unchanged and are recorded (`get_optimizer("pymoo-ga", pop_size=20)`). A population larger than the budget only samples: set population sizes to the budget. pymoo seeds numpy's global generator from the run's seed. New adapters are registered in `OPTIMIZERS` (entry points `trajflow.optimizers`) and checked with `check_optimizer`, see [extending](extending.md).

## Runs, comparison and benchmarks

`optimize(problem, optimizer=..., budget=..., seeds=...)` runs once per seed. Each seed spawns three streams: start point, optimizer and objective noise, so every optimizer of a comparison gets the same start point and the same noise for a seed. Start rules: `"random"`, `"center"`, `"defaults"`. The value at the start point is computed outside the budget (it is `f_0` below). `OptimizationResult` keeps every run (best parameters and value, counts, termination, message, wall time, convergence trace or Pareto front) and writes a JSON run record (`record`, `save`).

`compare_optimizers(problem, [...])` uses one set of settings for all optimizers; `differing_settings()` is empty when only the optimizer differs. `benchmark(problems, optimizers, ...)` adds:

* **convergence test** (Moré and Wild 2009): a run solves an instance (problem, seed) after `t` evaluations when `f <= f_L + tau (f_0 - f_L)`, `f_L` the best value of any optimizer on the instance (`reference="best"`) or the known optimum (`"known"`);
* **performance profiles** (Dolan and Moré 2002), share of instances with `t / min_s t <= alpha`;
* **data profiles** (Moré and Wild 2009), share of instances with `t / (n_p + 1) <= kappa`, the budget in simplex gradients;
* **ranks**: average ranks over problems (median over seeds) or instances, Friedman test, pairwise Wilcoxon signed-rank tests with Holm's correction;
* **several objectives**: `hypervolumes(ref)` (exact), and `hypervolume`, `igd`, `igd_plus`, `pareto_mask` as functions.

## Test problems

`TEST_PROBLEMS` (entry points `trajflow.test_problems`, check `check_test_problem`): `sphere`, `rosenbrock`, `rastrigin`, `ackley`, `griewank`, `styblinski-tang` with known minima; `sphere-halfspace` (constrained, minimum `1/d`); `zdt1`, `zdt2`, `zdt3` (two objectives, true fronts). Any real problem becomes a benchmark problem as a `ProblemSpec`; `fitting.calibration_problem(model, episodes, objective, free=..., log=...)` does this for car-following calibration, so optimizers can be benchmarked on real episodes under the same counting rules.

## Users of optim

* `fitting.calibrate` accepts every name of `OPTIMIZERS` (one shared registry and `BudgetExhausted`); its run records are unchanged.
* `ml.Tuner(search=<optimizer name>, params=SearchSpace(...), n_iter=budget)` searches hyperparameters with any adapter on exactly the inner folds of the grid and random searches (nested, grouped resampling); each evaluation is the mean inner-fold measure; the run is kept in `optimization_`.

References: E. D. Dolan and J. J. Moré (2002), Benchmarking optimization software with performance profiles, *Mathematical Programming* 91(2), 201–213. J. J. Moré and S. M. Wild (2009), Benchmarking derivative-free optimization algorithms, *SIAM Journal on Optimization* 20(1), 172–191.
