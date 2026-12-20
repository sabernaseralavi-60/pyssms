# Lane changing (`trajflow.behavior.lane_change`)

Separate parts: detecting lane changes in trajectories, building choice situations from them, the rule-based MOBIL decision, discrete lane choice (multinomial logit) on feasible choice sets, and a comparison of rule-based, discrete-choice and ML models on the same splits. Each part is extensible (detectors, decision rules, rule-based models, choice models; see [Extending trajflow](extending.md)).

## Detection

```python
from trajflow import catalog
from trajflow.behavior.lane_change import PRESETS, detect_lane_changes

p = PRESETS["exiD"]
tr = catalog.recording("exiD", 30).read(extra_columns=p["extra_columns"])
ev = detect_lane_changes(tr, **p["detect"])
ev.describe()        # aggregate counts only: events by side, rejected candidates, settings
```

A lane-id change is only a candidate. Candidates are rejected and counted when the track is interrupted between the two lanes (`gap`), when a lane run is shorter than `min_dwell` (noise: `A B A` is no change, `A B C` with a short `B` is one change `A -> C`), when the run before or after is cut by the start or end of the track (`boundary`), or when the lateral shift over `t_cross +- window` is below `min_shift` (`no_shift`: an id change without lateral movement, such as a lane that begins or is renumbered).

Definitions: `t_cross` is the midpoint between the last sample in the old lane and the first in the new one. The lateral coordinate is perpendicular to the travel direction before the maneuver (not to the heading, which turns during the maneuver), or a lane-relative column; `shift` is its change over `t_cross +- window` (positive to the driver's left), `side` its sign. `t_start` and `t_end` are the last time before and the first time after `t_cross` at which the lateral speed is below `v_lat_max`. The handedness of the frame decides left and right: highD's image frame (y down) is left-handed (`DatasetInfo.handedness`).

Data-set notes, checked on the data:

* highD: lane ids per row; the detected side agrees with the lane order in every event of recording 01 (98 events). 
* exiD: lanelet ids also change along the road (recording 00: 13 931 lanelet changes, 543 provider flags), so the provider's `laneChange` flag proposes candidates and `latLaneCenterOffset` gives the lateral coordinate. Its positive direction is left: on straight sections, 95 of 95 events agree with the geometry. The geometry alone is unreliable on curved ramps.
* NGSIM: `lane_id` and the geometry (lane 1 is the leftmost lane).

## Lateral profiles and durations

```python
from trajflow.behavior.lane_change import compare_lateral_profiles, lateral_profiles

ev = detect_lane_changes(tr, **p["detect"], span=8.0)
prof = lateral_profiles(tr, ev)           # the detector's lateral coordinate around each event
cmp = compare_lateral_profiles(prof)      # cosine, quintic, logistic, linear on the same samples
cmp["table"]                              # per shape: converged, median RMSE and AIC, n_best
fits = cmp["fits"]["quintic"]
fits.durations, fits.describe()           # durations of untruncated fits; aggregates only
```

A shape `f` on `z = (t - t_c) / T` gives `e(t) = c + W f(z)` with centre `t_c`, duration `T`, width `W` and offset `c`, fitted by least squares (three starting durations). Bounded shapes run from 0 at `z = -1/2` to 1 at `z = 1/2`; for the logistic shape `T` spans the fractions `q` and `1 - q`. Peak lateral speed and acceleration follow from each shape's derivatives (cosine: `pi/2 W/T`, `pi^2/2 W/T^2`; quintic: `15/8 W/T`, `10/sqrt(3) W/T^2`). Shapes are a registry (`LATERAL_PROFILES`, checked by `testing.check_lateral_profile`). Durations are plain values: fit a distribution with `flow.headways.fit_distribution` or regress them on attributes.

Limitations: the lateral coordinate is the detector's; with the default geometry its reference direction (over `t_cross - span` to `t_cross - span/2`) is tilted when the maneuver has already started there, so take `span` well above half the longest duration, or a lateral column. A maneuver that extends beyond the window is flagged `truncated` and left out of `durations` (on highD recording 01 with `span = 8`, 46 of 97 events, mostly at the section edges). Aborted and double changes are not separated.

## MOBIL

```python
from trajflow.behavior.lane_change import MOBIL, Situation

m = MOBIL("idm", model_params={"T": 1.2}, params={"p": 0.3, "a_th": 0.1, "b_safe": 4.0})
d = m.decide(Situation(v=25, length=4.5, gap_cl=20, v_cl=15, gap_tl=60, v_tl=28,
                       gap_nc=30, v_n=27, gap_oc=15, v_o=24))
d.change, d.safe, d.incentive
```

Safety `ã_n >= -b_safe`; incentive `ã_c - a_c + p((ã_n - a_n) + (ã_o - a_o)) > a_th + a_bias` (Kesting, Treiber and Helbing, 2007). All accelerations come from one acceleration model (IDM, OVM or a registered model). Gaps are bumper to bumper; a missing leader is a free road, a missing follower contributes nothing. `a_bias` expresses keep-right rules per direction.

## Discrete choice (MNL)

```python
from trajflow.behavior.lane_change import MNL, ChoiceData, cross_validate_choice
from trajflow.ml import GroupCV

data = ChoiceData.from_columns(cols, situation="sit", alternative="lane", chosen="chosen",
                               attributes=["gap_lead", "dv_lead"], reference="stay",
                               group="vehicle")
res = MNL().fit(data)
res.table(); res.rho2; res.describe()
cross_validate_choice(MNL(), data, GroupCV("chooser", 5))   # one vehicle's situations together
```

Only available alternatives appear in a situation (left, stay and right are never assumed). Alternative-specific constants for every alternative but the reference (its utility is 0). An attribute constant within every situation (a chooser's own speed entered for all alternatives) is not identified and is refused; enter it alternative-specifically. Estimation by Newton-Raphson with the exact Hessian; standard errors from the observed information and clustered sandwich errors by chooser; diagnostics: convergence, gradient norm, iterations, Hessian condition number, excluded single-alternative situations, null log-likelihood, rho², AIC, BIC. Checked against statsmodels' `ConditionalLogit` (coefficients to 1e-4). Nested, mixed and latent-class logit: through a registered adapter (for instance to biogeme), not built in.

## Nested logit, mixed logit and latent classes

```python
from trajflow.behavior.lane_change import MNL, NestedLogit, likelihood_ratio

nests = {"change": ["left", "right"], "stay": ["stay"]}
nl = NestedLogit(nests).fit(data)          # coefficients, then lambda_change
nl.table()                                 # z of a lambda tests lambda = 1 (column "null")
likelihood_ratio(MNL().fit(data), nl, boundary=True)   # MNL against NL
```

`NestedLogit` is our own closed-form implementation (Train, 2009, ch. 4; scale fixed at the top, so its coefficients are on the MNL scale): within nest *m* the utilities are divided by its log-sum parameter lambda_m, and lambda = 1 for every nest gives the MNL (checked to 1e-8 in the tests, standard errors included). The log-likelihood and its gradient are exact; L-BFGS-B with lambda bounded to (0.05, 1] (consistent with utility maximisation) is followed by Newton steps, and the Hessian is a central difference of the exact gradient. A lambda is identified only by situations in which two alternatives of its nest *and* one outside it are available (for lane changing: a middle lane, with both neighbours); their number is reported (`n_informative`), a nest without any is refused unless its lambda is fixed, and single-alternative nests have lambda = 1. A lambda that ends on the bound 1 means no nesting was found: it is listed in `at_bound`, its standard error is NaN and the other errors are conditional on it. Because the null lambda = 1 is on the boundary, the likelihood-ratio p-value is halved with `boundary=True` (Self and Liang, 1987).

With the optional extra `choice` (`pip install "trajflow[choice]"`, Biogeme 3.3), `BiogemeMNL`, `BiogemeNestedLogit`, `BiogemeMixedLogit` and `BiogemeLatentClass` use Biogeme as an estimation engine behind the same protocol (`fit(ChoiceData)`, `predict_proba`, `evaluate`), so they work with `cross_validate_choice` and `compare_choice_models`; predictions are computed by pyssms from the estimates.

* MNL and NL: the tests require Biogeme and the own implementations to agree (coefficients 1e-5, standard errors 1e-3 relative, log-likelihood 1e-6).
* Mixed logit: normal coefficients for the attributes in `random` (mean `x`, standard deviation `sd_x`), one draw per chooser kept over all its situations (panel: repeated decisions of one driver), simulated maximum likelihood with `draws` draws. Recovers a known spread in the tests.
* Latent class: `n_classes` classes with own coefficients for `class_specific` attributes and constant shares (`gamma_class<c>`, `shares`). The likelihood has local maxima and classes can switch labels; compare several runs.

Predictions are unconditional per situation (they do not use a chooser's other decisions), so held-out choosers are treated as new ones. Sampling weights are passed to Biogeme for MNL and NL and refused for the panel models. Biogeme runs in a temporary folder and writes no files into the user's folders.

## Choice situations from trajectories

```python
from trajflow import catalog
from trajflow.behavior.lane_change import (PRESETS, LaneTopology, choice_situations,
                                         detect_lane_changes)

p = PRESETS["highD"]
tr = catalog.recording("highD", 1).read(extra_columns=p["extra_columns"])
top = LaneTopology.from_highd(tr)             # lanes from the recording's lane markings
cs = choice_situations(tr, detect_lane_changes(tr, **p["detect"]), top,
                       decision="start", stay_interval=2.0, max_range=80.0)
cs.describe()                                 # counts, drops by reason, choice shares, settings
data = cs.choice_data(attributes=("lead_gap", "lead_dv", "lag_gap", "lag_dv"),
                      specific={"v": ["left", "right"]})   # own speed, alternative-specific
```

Lane topology comes from the data set's coding, never from an assumption: highD lane markings (`from_highd`), the NGSIM data dictionaries (`from_ngsim`, `NGSIM_LANES`: US-101 lanes 1-5 and the auxiliary lane 6, I-80 lanes 1-6; ramps and the shoulder excluded, their merges belong to gap acceptance), or `from_lanes` for other data. Lanes are ordered from the driver's left to right by their lateral position; a given coding order is checked against the data. A main lane exists over the whole observed section, an auxiliary lane only where it was occupied. The travel axis is the mean direction of motion, so a straight section is assumed (exiD needs lanelet topology and is not handled yet).

Decision points are a recorded rule (`DECISION_RULES`): the maneuver start `t_start` (`"start"`, default) or a fixed time before the crossing (`"before_cross"`, `lead=3.0`). Stay situations are sampled every `stay_interval` s on a common time grid (not every frame) and never within `exclude = (10, 5)` s around a lane change of the same road user; `stay_fraction < 1` keeps a random share and gives it the weight `1 / stay_fraction` (reported; `choice_data(weights=True)` passes the weights, and `MNL` then maximises the weighted log-likelihood: use the robust errors).

Alternatives: stay always; left or right when the adjacent lane exists at the subject's position. Attributes of each alternative's lane: lead and lag clear gaps (capped at `max_range`; beyond it or none = absent), speed differences, speeds, presence flags and time gaps. A situation is kept only if `max_range` ahead and behind lies inside the observed section, so an absent neighbour is truly absent. Every dropped event or situation is counted by reason (`DROPS`).

Checked on the data: in highD recording 01 the lead and lag vehicles found agree with highD's own neighbour columns in 7 778 of 7 780 alternative rows; in NGSIM US-101 (07:50-08:05) the auxiliary lane 6 is found to exist from 185 m to 397 m of the 646 m section.

## Comparing MOBIL, MNL and ML on the same splits

```python
from trajflow.behavior.lane_change import (MNL, MOBIL_ATTRIBUTES, ClassifierChoice, MOBILChoice,
                                         compare_choice_models)
from trajflow.ml import GroupCV

out = compare_choice_models({
    "mnl": (MNL(), cs.choice_data()),
    "mobil": (MOBILChoice(), cs.choice_data(MOBIL_ATTRIBUTES, constants=False)),
    "ml": (ClassifierChoice(), cs.choice_data()),
}, GroupCV("chooser", 5))
```

All models use the same situations, the same leakage-checked folds (one fingerprint) and the same metrics (`choice_metrics`: hit rate, recall per alternative, balanced accuracy, confusion counts, log-likelihood when defined). `MOBILChoice` picks MOBIL's politeness, threshold, directional biases and safe braking on each training fold by grid search for the largest balanced accuracy; the car-following model is fixed. `ClassifierChoice` fits a scikit-learn classifier on situation-level features and gives unavailable alternatives probability 0. Stays dominate, so the hit rate rewards never changing and the most probable alternative of a calibrated probabilistic model is nearly always stay; compare log-likelihoods and recalls, and remember that predictive scores do not establish behavioural validity.
