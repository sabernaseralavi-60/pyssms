# Extending trajflow

trajflow is modular and open: a new car-following model, resampling strategy, optimizer, measure or calibration objective is added **without changing trajflow**, works everywhere the built-in ones work (by name, in `calibrate`, `cross_calibrate`, `benchmark`, run records), and is checked by the same contract tests.

| component | write | register in | entry-point group | check |
|---|---|---|---|---|
| car-following model | subclass `CarFollowingModel`: `name`, `reference`, `params` (`Param` with unit, default, bounds, meaning), `_acceleration` (or `update = "map"` and `simulate`) | `behavior.car_following.MODELS` | `trajflow.car_following` | `check_car_following_model`; equilibrium, FD, stability and fact sheet work without extra code (provide `equilibrium_gap`/`equilibrium_speed` methods if the equilibrium acceleration is not monotone in gap and speed) |
| car-following scenario | factory `(dt=0.1) -> Scenario` (name, `LeaderInput`, `x0`, `v0`, description, settings) | `behavior.car_following.SCENARIOS` | `trajflow.cf_scenarios` | `check_cf_scenario` |
| resampling | subclass `ml.Resampling`: `question` (or `label`) and `split(design)` returning `(train, test)` positions | `ml.RESAMPLINGS` | `trajflow.resampling` | `check_resampling` |
| optimizer | object with `name`, `stochastic`, `settings`, `minimize(fun, dim, x0, rng)` on the unit cube; optional `supports_multi`, `describe()` | `optim.OPTIMIZERS` (= `fitting.OPTIMIZERS`; a class or factory) | `trajflow.optimizers` | `check_optimizer` (calibration, sphere, ZDT1 when multi-objective) |
| test problem | factory `(dim=...) -> optim.ProblemSpec` (objective, space, optional `f_opt`, `front`, constraints) | `optim.TEST_PROBLEMS` | `trajflow.test_problems` | `check_test_problem` |
| ML measure | `ml.Measure(name, kind, minimize, proba, unit, fn)` | `ml.MEASURES` | `trajflow.measures` | `check_measure` |
| calibration objective | callable on comparisons with `describe()` (`fitting.ObjectiveFunction`) | none (pass the object) | - | `check_objective` |
| lane-change detector | object with `name`, `settings`, `runs(traj)` (a lane label per row; optional `lanes(traj)`) | `behavior.lane_change.DETECTORS` | `trajflow.lane_change_detectors` | the unit tests' synthetic tracks |
| rule-based lane-change model | class with `params` and `decide(situation)` | `behavior.lane_change.LANE_CHANGE_MODELS` | `trajflow.lane_change_models` | - |
| decision rule | object with `name`, `settings`, `times(events)` (one decision time per lane change, NaN = none) | `behavior.lane_change.DECISION_RULES` | `trajflow.decision_rules` | `check_decision_rule` |
| lateral profile shape | class with `name`, `bounded`, `fraction(z)`, `rate(z)`, `curvature(z)`, `peak_rate`, `peak_curvature`, `settings` | `behavior.lane_change.LATERAL_PROFILES` | `trajflow.lateral_profiles` | `check_lateral_profile` |
| choice model | class with `fit(data)` returning a result with `names`, `coef`, `predict_proba`, `evaluate`, `describe` (built in: `mnl`, `nested_logit`; with the extra `choice`: `biogeme_mnl`, `biogeme_nested_logit`, `biogeme_mixed_logit`, `biogeme_latent_class`) | `behavior.lane_change.CHOICE_MODELS` | `trajflow.choice_models` | `check_choice_model` |
| gap extractor | object with `name`, `settings`, `extract(traj)` returning `GapObservations` | `behavior.gap_acceptance.GAP_EXTRACTORS` | `trajflow.gap_extractors` | `check_gap_extractor` |
| gap estimator | class with `fit(observations)` returning a result with `critical_gap` (s) and `describe()` | `behavior.gap_acceptance.GAP_ESTIMATORS` | `trajflow.gap_estimators` | `check_gap_estimator` |
| distribution (headways, speeds) | `Distribution` subclass: `params` (tuple of `Param`), `logpdf`, `cdf`, `sample`, `fit`; optional `start`, `bounds_for` | `flow.DISTRIBUTIONS` | `trajflow.distributions` | `check_distribution` |
| fundamental diagram | `FDModel` subclass: `params` (tuple of `Param`), `speed(k, params)`; optional closed-form `capacity` | `flow.FD_MODELS` | `trajflow.fd_models` | `check_fd_model` |
| wave-speed estimator | callable `f(field: flow.SpeedField, **options) -> flow.WaveSpeed` | `flow.WAVE_SPEED_ESTIMATORS` | `trajflow.wave_speed_estimators` | `check_wave_speed_estimator` |
| energy or emission model | class with `name`, `quantity`, `unit`, `total_unit`, `rate(v, a, grade)` (per second, broadcasting, NaN where not admissible) and `describe()`; subclass `energy.EnergyModel` | `energy.ENERGY_MODELS` | `trajflow.energy_models` | `check_energy_model` |
| multiverse estimand | callable `f(result, outcome, **options)` on an `experiments.ExperimentResult`, returning an object with `describe()`; must not change the result | `experiments.ESTIMANDS` | `trajflow.estimands` | `check_estimand` |
| ML learner | any scikit-learn compatible estimator or pipeline | none (pass the object) | - | scikit-learn's own `check_estimator` |

## A new model in a script

```python
import numpy as np
from trajflow.behavior.car_following import MODELS, CarFollowingModel, Param, get_model
from trajflow.testing import check_car_following_model

@MODELS.register
class Helly(CarFollowingModel):
    name, reference = "Helly", "Helly (1959)"
    params = (Param("c1", "1/s^2", 0.1, 0.0, 1.0, "gap gain"),
              Param("c2", "1/s", 0.5, 0.0, 2.0, "speed-difference gain"),
              Param("s0", "m", 2.0, 0.0, 10.0, "standstill gap"),
              Param("T", "s", 1.2, 0.2, 3.0, "time headway"))

    def _acceleration(self, gap, v, v_lead, p):
        return np.clip(p["c1"] * (gap - p["s0"] - p["T"] * v) + p["c2"] * (v_lead - v), -9, 4)

check_car_following_model(Helly)      # contract: shapes, bounds, determinism, calibration run
get_model("helly")                    # now usable everywhere by name
```

Registration validates the structure at once (subclass, name, unique parameters with units and `lower <= default <= upper`, the dynamics method, a constructor without arguments). A name already taken is refused unless `overwrite=True`, so a plugin can never silently replace a built-in.

## A new model (or strategy) in an own package

Put the class in an installable package and declare it in that package's `pyproject.toml`:

```toml
[project.entry-points."trajflow.car_following"]
helly = "mypkg.models:Helly"

[project.entry-points."trajflow.resampling"]
every_other = "mypkg.splits:EveryOtherGroup"
```

After `pip install mypkg`, `get_model("helly")` works in every session. Entry points are loaded lazily; a plugin that fails to import gives a `PluginWarning` and is listed in `MODELS.failed`. `MODELS.source("helly")` and `trajflow.registry.registries()` say where each entry comes from (built-in, registered, or entry point with distribution and version); calibration records include the model's class path, so results made with a plugin can be traced to it. Plugins written for pyssms (groups `pyssms.<kind>`) are still loaded; when a plugin registers the same name under both groups, the `trajflow.<kind>` entry is used.

## A new resampling strategy

Car-following data are time series: samples of one trajectory are not independent, so random row splits are refused while a vehicle, track or episode group is protected. A new strategy only says which units go where; sorting, leakage checks, fingerprints and records are inherited.

```python
import numpy as np
from trajflow.ml import RESAMPLINGS, Resampling

class EveryOtherGroup(Resampling):
    question = "unseen {group} (alternating)"

    def __init__(self, group):
        self.group = group

    def split(self, d):
        _, inv = np.unique(d.group(self.group), return_inverse=True)
        odd = inv % 2 == 1
        return [(np.flatnonzero(~odd), np.flatnonzero(odd)),
                (np.flatnonzero(odd), np.flatnonzero(~odd))]

RESAMPLINGS.register("every_other", EveryOtherGroup)
```

Declare what the leakage check must enforce: `time_ordered = True` (with an `embargo` attribute) for strategies whose training must end before the test period; `crossing(design)` returning the groups that the strategy puts on both sides on purpose, for which the check enforces time order inside every group instead (as the built-in `WithinGroupTime` does for within-trajectory forecasting). `check_resampling` refuses a strategy that leaks.

Built-in time-aware choices: `TimeForward` (forward chaining over groups, purging, embargo), `WithinGroupTime` (early part of each trajectory trains, late part tests, embargo), and for single calibration episodes `behavior.car_following.split_in_time(episode, test_share, embargo)`.

## Rules for contributions

* Units and formulas stated; parameters with bounds and meaning; no hidden defaults.
* Deterministic for a given seed; randomness only through the given generator.
* Describe yourself in JSON-serialisable form (it goes into run records). A new result dataclass
  can inherit `trajflow.summary.Describable` to get `describe()` (fields, arrays as shape and range);
  write your own `describe()` where a few derived numbers say more.
* Pass the matching `trajflow.testing` check in your own test suite.
