# Machine learning without leakage (`trajflow.ml`)

A thin, mlr3-like layer over scikit-learn. Learners, pipelines, hyperparameter searches and extra splitters stay scikit-learn objects; trajflow adds what trajectory data need and scikit-learn does not give: column roles, splits that know vehicles, recordings, sites, data sets and time, leakage checks, one set of splits shared by every learner, uncertainty summaries and run records. Learners and benchmarks need `pip install trajflow[ml]`; designs and splits need numpy only, so the same splits also drive model calibration (`fitting.cross_calibrate`).

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from trajflow.ml import GroupCV, LeaveOneGroupOut, Task, Tuner, benchmark, group_key

cols["vehicle"] = group_key(cols["recording"], cols["track"])   # ids repeat across recordings
task = Task.from_columns("headway", cols, target="thw", features=["v", "dv", "acc_l"],
                         groups=["vehicle", "recording", "site"], time="t",
                         question="unseen vehicles and unseen sites")
learners = {"ridge": make_pipeline(StandardScaler(), Ridge()),
            "rf": RandomForestRegressor(random_state=0),
            "ridge_tuned": Tuner(make_pipeline(StandardScaler(), Ridge()),
                                 {"ridge__alpha": [0.1, 1, 10]}, inner=GroupCV("vehicle", 3))}
res = benchmark(task, learners, [GroupCV("vehicle", 5), LeaveOneGroupOut("site")])
res.aggregate(corrected=True)   # mean, SD, SE, 95 % t interval per learner and measure
res.save("runs/headway_benchmark.json")
```

## Roles

`Design` holds the units to split: their number, groups (one identifier per unit and group), start and end times, and the protected groups. `Task` adds features, target, kind and the evaluation question in words. `from_columns` refuses the target as a feature and warns (`LeakageWarning`) when a group or time column is used as a feature. Groups `vehicle`, `track` and `episode` are protected by default: no split may put units of one such group on both sides.

## Resampling

| strategy | question | rule |
|---|---|---|
| `Holdout(group, ratio)` | unseen groups | a random share of groups is tested |
| `GroupCV(group, folds, repeats)` | unseen groups | groups permuted by the seed, then (largest first) each to the fold with the fewest units |
| `LeaveOneGroupOut(group)` | transfer (site, recording, data set) | one fold per group |
| `TimeForward(group, folds, embargo)` | forward in time | groups ordered by first time, `folds + 1` blocks; fold k tests block k+1 and trains on earlier groups that end at or before test start minus the embargo (purging) |
| `WithinGroupTime(group, test_share, embargo)` | within-trajectory forecasting | in each group the last share of units tests; earlier units that end before the test start minus the embargo train; the check enforces this order inside every group |
| `RowCV(folds)` | independent rows | refused while a group is protected; use only with `protect=()` for truly independent rows (e.g. one row per vehicle) |
| `Custom(folds, label)` | as given | explicit folds |
| `FromSklearn(splitter, group, label)` | as given | any scikit-learn splitter (e.g. `StratifiedGroupKFold`) |

The core strategies are written in numpy so that fold assignments do not change with library versions. Each resampling is instantiated once per task; the splits are recorded by a SHA-256 of all positions, the strategy settings and (up to 100 per fold) the test group ids.

New strategies: subclass `Resampling` and register it in `RESAMPLINGS` (see [Extending trajflow](extending.md)).

## Leakage guards

`check_splits` (run by every `instantiate`) refuses overlapping or empty folds, positions out of range, a protected group on both sides (the message suggests `group_key` when ids repeat across recordings), and in time-ordered splits any training unit that ends later than the test start minus the embargo. Learned preprocessing is kept inside the folds by fitting a fresh `clone` of the whole learner on each training set, so put scalers, imputers and feature selection inside a `Pipeline`. `Tuner` gives the search the inner folds of a pyssms resampling instantiated on the outer training rows only (nested resampling); tuning never sees the outer test rows. Besides `search="grid"` and `"random"`, any optimizer of [optim](optim.md) can drive the search (`Tuner(est, SearchSpace([...]), inner, search="optuna-tpe", n_iter=50)`) on the same inner folds.

## Measures

With `e = prediction - observation`: `rmse` sqrt(sum e^2/n), `mae` sum|e|/n, `bias` sum e/n (descriptive, never optimised), `r2` 1 - sum e^2 / sum (y - mean y)^2; `accuracy`, `balanced_accuracy` (mean recall over the classes present), `logloss` (natural log, p clipped at 1e-15), `brier` (multi-class sum of squared probability errors), `auc` (binary, or one-vs-rest macro), `f1_macro`. Classification rows report class counts of train and test sets; the baseline (`DummyRegressor(mean)` or `DummyClassifier(prior)`) runs on the same splits.

## Uncertainty

`aggregate()` gives per task, learner, resampling and measure the number of folds, mean, SD, standard error and a t interval. Fold values share training data, so the plain interval is descriptive; `corrected=True` uses the variance `s^2 (1/k + n_test/n_train)` of Nadeau and Bengio (2003). Do not claim one learner better than another from overlapping fold summaries or from different splits.

## Calibration on the same splits

```python
from trajflow.fitting import cross_calibrate, episode_design
from trajflow.ml import GroupCV, LeaveOneGroupOut

d = episode_design(episodes, recording=rec_of_each_episode, dataset="highD")
cc = cross_calibrate(IDM(), episodes, LeaveOneGroupOut("recording"), d,
                     optimizer="differential-evolution", budget=2000, seeds=range(5))
cc.table(); cc.aggregate(); cc.save("runs/idm_logo.json")
```

`episode_design` makes the follower a protected `vehicle` group (prefixed with data set and recording), so one follower is never calibrated and tested at once; times are the episode's first and last time. Every fold's calibration record carries the split description and fingerprint. The leader is model input, not target: a vehicle that leads in a test episode may follow in a training episode.
