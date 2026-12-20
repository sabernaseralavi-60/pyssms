# Calibration (`trajflow.fitting`)

Calibration of the car-following models against observed episodes, built for fair comparisons of models and optimizers. Needs scipy for the scipy optimizers: `pip install trajflow[fit]`.

```python
from trajflow.behavior.car_following import IDM
from trajflow.fitting import Objective, calibrate, evaluate

res = calibrate(IDM(), train, objective=Objective("gap", "rmse"),
                optimizer="differential-evolution", budget=2000, seeds=range(10),
                free=["T", "s0", "a", "b"], fixed={"delta": 4.0},
                data={"dataset": "highD", "recording": 1, "split": "unseen vehicles"})
res.summary()                     # variability of the best value over seeds
res.save("runs/idm_de.json")      # run record (no data rows)
evaluate(IDM(), test, res.best.best_params)   # held-out metrics
```

## Objectives

With `e = simulated - observed` and `o` the observed values at the valid samples:

| metric | formula | unit |
|---|---|---|
| `rmse` | sqrt(sum e² / n) | of the measure |
| `nrmse` | sqrt(sum e² / sum o²) | - |
| `mae` | sum abs(e) / n | of the measure |
| `rmspe` | sqrt(sum (e/d)² / n), d = max(abs(o), rel_floor) | - |
| `mape` | sum abs(e/d) / n | - |
| `theil_u` | sqrt(sum e²) / (sqrt(sum s²) + sqrt(sum o²)), s simulated | - |
| `mixed` | sqrt(sum (e²/d) / sum d) | - |
| `nll` | n/2 (1 + log(2 pi sum e² / n)), Gaussian with the variance profiled out | - |

`rel_floor` (default 0.1 in the unit of the measure) keeps standing vehicles and near-zero values from dominating the relative metrics. `nll` treats errors as independent; serially correlated errors make it a pseudo-likelihood.

Measures: `gap` (m, the default and the usual choice; Punzo and Montanino, 2016), `speed` (m/s), `acceleration` (m/s²). `pooling="pooled"` sums over all samples of all episodes (long episodes weigh more); `"episode_mean"` averages per-episode values with equal weights. `collision_penalty` (default 0) adds a penalty per fraction of collided episodes. `Composite` is a weighted sum of objectives; a mix of units is allowed but recorded as `"mixed"`, so prefer `nrmse` terms. `metrics` and `evaluate` report all metrics for evaluation, separately from the calibration objective.

## Budget and counting policy

The primary budget is the number of **objective evaluations**, not iterations. Every call counts, including invalid, repeated and finite-difference evaluations; nothing is cached. An invalid evaluation (parameters rejected by the model, or a non-finite objective) returns `inf` and is counted in `n_invalid`. When the budget is used, the run stops with termination `"budget"`; an optimizer that stops by itself gives `"converged"` with its own message. The best point is tracked by the problem, not taken from the optimizer. Wall time is recorded as additional information.

All optimizers search the unit cube `[0, 1]^d`, mapped linearly to the bounds, so they see the same space. Bounds may be narrowed per parameter but must lie inside the model's bounds.

## Optimizers

| name | library | uses the start point | stochastic |
|---|---|---|---|
| `random` | trajflow | evaluated first | yes |
| `nelder-mead`, `powell`, `l-bfgs-b` | scipy `minimize` | yes | no |
| `differential-evolution` | scipy (`polish=False`, the budget stops it) | no | yes |

Native options are passed through (`get_optimizer("nelder-mead", xatol=1e-6)`) and recorded. The registry is the one of [optim](optim.md): cma, pymoo, optuna, nevergrad and mealpy work here by name (`optimizer="cma-es"`), and any object with `name`, `stochastic`, `settings` and `minimize(fun, dim, x0, rng)` can be passed. To benchmark optimizers on calibration (performance and data profiles, ranks), turn it into an optim problem with `calibration_problem`.

## Seeds and start points

Each seed gives two independent random streams (`SeedSequence(seed).spawn(2)`): one draws the start point, the other drives the optimizer, so results are reproducible. `init="random"` (default) draws the start point uniformly in the bounds; `init="defaults"` starts every seed from the model defaults (a deterministic optimizer then gives identical runs).

## Comparing results

All episodes of one calibration or evaluation must share one time step (see [car-following models](car_following.md#data-sets-with-different-sampling-rates)); the step is recorded as `config["dt"]` and `data["dt"]`. `compare_settings(res_a, res_b)` lists the settings that differ (time step, objective, optimizer and its settings, budget, counting policy, search space, scheme, start rule, seeds, free and fixed parameters, bounds); an empty result means the two were produced under the same rules. Leave out the key that is meant to differ, for example `keys=[k for k in COMPARABLE_KEYS if k != "optimizer"]` when comparing optimizers.

## Run records

`CalibrationResult.record()` extends `provenance.run_record` with the model schema, objective formula, optimizer name, version and settings, bounds, fixed parameters, budget and counting policy, seeds, every run (start, best parameters and value, evaluations, invalid evaluations, collisions at the best point, termination, wall time, convergence trace), a summary over seeds, and the episodes' numbers, sample counts and SHA-256 fingerprint. It never contains data rows, so it can be kept for licensed data.

## Identifiability

`identifiability(model, episodes, params, objective, free=...)` takes the gradient and Hessian of the objective at a point by central differences in coordinates scaled by each parameter's range, and reports the eigenvalues and eigenvectors (`sloppiest()` names the worst-determined combination), the condition number, whether the Hessian is positive definite, a correlation matrix from its (pseudo-)inverse, the parameters whose stencil left the bounds, and, for an `nll` objective only, standard errors in physical units (too small under serially correlated errors). `profile(model, episodes, name, values, ...)` re-calibrates the other parameters at each value of one parameter (same optimizer, budget and seeds) and returns the profile objective with `argmin` and `interval(rel)`. Checked: IDM on a stop-and-go episode is well conditioned; on a free-road start the gap parameters are flagged unidentifiable; the profile of `T` has its minimum at the true value.

## Approaches: global, local, platoon

`calibrate(..., approach=)` and `evaluate(..., approach=)` (Treiber and Kesting, ch. 17):

* `"global"` (default): each follower is simulated over its whole episode against its observed leader; errors accumulate along the trajectory (gap objectives).
* `"local"`: one-step predictions from the observed state `(s_k, v_k, v_l,k)` (`one_step`, `next_speeds`): `v' = max(0, v + a dt)` for acceleration models, `next_speed(...)` for maps that offer it (Van Aerde; Krauss: the expected value over the dawdling); Newell, Wiedemann and other maps with memory are refused. Objectives use `measure="speed"` (default here, next speed) or `"acceleration"` (against the finite difference of observed speeds); the gap measure is empty.
* `"platoon"`: the data are `PlatoonData` (from `PlatoonData.from_platoon` or `platoon_data(pairs, chain, lengths)`, the longest common run of all links); the followers are simulated in a closed loop behind the observed first vehicle with one parameter set. Run records list `n_followers`.

`approach` is part of `config` and of `COMPARABLE_KEYS`.

## Likelihood of one-step transitions

`fit_likelihood(model, episodes, free=..., sigma=None)` maximises the likelihood of the observed next speeds given each observed state. A model with `transition_logpdf` gives its own density (Krauss: uniform dawdling with the clip at zero, convolved with a normal error `sigma`); any other model with a local prediction gets a normal error around it. Starts: the defaults and `screen` random points are evaluated, L-BFGS-B runs from the `starts` best (Krauss' likelihood in `tau` is flat where the safe speed never binds). Reported: estimates, standard errors from the observed information (NaN at a bound or when the Hessian is not positive definite), `nll`, AIC, BIC, evaluations. Steps are treated as independent, so standard errors are too small under serial correlation. Checked: the Krauss density integrates to one (also in the clipped branch); Krauss `eps` and `tau` recovered within four standard errors from a noisy simulated episode; Gaussian `nll` equals the hand formula.

## Recovery studies (measurement and driver errors)

`recovery_study(model, templates, truth_params, free, sigmas=..., approaches=("global", "local", "ml"), human=..., noise=...)` simulates a known driver behind the template leaders (optionally with acceleration noise and the estimation errors and anticipation of `HumanDriver`), observes it with position errors (`measurement_error`: normal errors on both positions, speeds by central differences of the optionally smoothed noisy positions), recalibrates under each approach and summarises bias, relative bias, SD and RMSE per parameter (`Recovery.summary()`). Seeds: one stream per replication for the truth and one for the measurement; models with a `seed` (Krauss) get a fresh one per replication. Calibrations start from the model defaults, so choose true values away from them. Checked: no bias at zero error; with 0.1 m position errors the local approach recovers IDM's `a` worse than the global one.

## What has been checked

Objective formulas against hand computations; the counting policy; reproducibility by seed; recovery of known IDM parameters from simulated episodes by all four scipy methods; runs on highD episodes (opt-in). No calibrated parameter values are claimed. Data splitting (grouped by vehicle, recording, site or dataset) comes with `trajflow.ml` (step D); until then, pass train and test episodes yourself and describe the split in `data`.
