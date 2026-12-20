<p align="center">
  <img src="https://raw.githubusercontent.com/sabernaseralavi-60/trajflow/main/docs/figures/readme/banner.svg" alt="trajflow: from vehicle trajectories to traffic science, in Python" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/trajflow/"><img src="https://img.shields.io/pypi/v/trajflow?color=0B6E99&label=PyPI" alt="PyPI"></a>
  <a href="https://github.com/sabernaseralavi-60/trajflow/actions/workflows/ci.yml"><img src="https://github.com/sabernaseralavi-60/trajflow/actions/workflows/ci.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-0B6E99" alt="Python 3.10 to 3.13">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-0B6E99" alt="platforms">
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/license-BSD--3--Clause-2E7D32" alt="BSD-3-Clause"></a>
  <a href="https://doi.org/10.1016/j.softx.2026.103288"><img src="https://img.shields.io/badge/SoftwareX-10.1016%2Fj.softx.2026.103288-E9711C" alt="SoftwareX article"></a>
  <a href="https://doi.org/10.5281/zenodo.24050396"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24050396.svg" alt="DOI (all versions)"></a>
</p>

<p align="center">
  <b>One Python package for the microscopic analysis of road traffic.</b><br>
  From raw drone and video trajectories to fundamental diagrams, stop-and-go waves, calibrated driver models,<br>
  lane-change and gap-acceptance choices, surrogate safety and energy, with every method tested against a known truth.
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-tour">Quick tour</a> ·
  <a href="#whats-inside">What's inside</a> ·
  <a href="docs/index.md">Documentation</a> ·
  <a href="docs/api.md">API reference</a> ·
  <a href="#citing">Cite</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/sabernaseralavi-60/trajflow/main/docs/figures/readme/gallery.png" alt="Six results computed by trajflow: stop-and-go waves on a ring road, a fitted fundamental diagram, the string-unstable densities of IDM, a time-time conflict polygon, a critical gap by maximum likelihood and the energy of an electric car" width="100%">
  <br><sub>Every panel is computed by trajflow on simulated or synthetic data: <code>python tools/readme_figures.py</code>.</sub>
</p>

## Why trajflow

Trajectory data sets such as highD, exiD or NGSIM record every vehicle several times a second. Turning them into
traffic science usually means a dozen scripts, each with its own units, coordinate conventions and silent choices.
trajflow puts the whole chain in one tested package:

* **One data model, many sources.** Readers for highD, inD, rounD, exiD, uniD, NGSIM, SUMO, VISSIM and SSAM give
  trajectories in SI units with stated conventions; a local catalogue, quality reports and smoothing that never
  rewrite your data silently; Lanelet2 maps and road coordinates along curved lanes.
* **Traffic flow, measured.** Virtual detectors, Edie's generalised definitions, cumulative curves, a library of
  fundamental diagrams with fitting and bootstrap, headway and desired-speed distributions, speed fields by adaptive
  smoothing, wave speeds, breakdowns, capacity drop and stochastic capacity.
* **Driver behaviour you can calibrate fairly.** More than a dozen car-following models (IDM, Gipps, Newell, OVM,
  Wiedemann, Krauss, the Human Driver Model, cellular automata, ...) with equilibrium, stability and simulation tools;
  global, local and platoon calibration, likelihood, identifiability and recovery studies; equal-budget comparisons of
  optimisers (scipy, CMA-ES, pymoo, Optuna, Nevergrad, mealpy) with performance profiles; leakage-safe machine learning.
* **Choices and interactions.** Lane-change detection and lateral profiles, MOBIL, multinomial and nested logit
  (Biogeme adapters for mixed and latent-class models); gap acceptance at yield lines, ramp merges, lane drops and
  overtaking, with censoring handled explicitly.
* **Exact surrogate safety.** TTC, Time Advantage, T2 and Time Gap for any approach angle and any convex shape,
  computed exactly on one time-time conflict polygon, plus the ten car-following measures, Delta-V and injury risk.
  This is where the package began (as `pyssms`), and it stays its most thoroughly validated part.
* **Energy and emissions.** Driving resistance, physics-based fuel with engine maps, battery-electric energy with
  recuperation, modal and VSP models, CO2.
* **Built to be trusted and extended.** Over 1,700 tests, many against synthetic data with a known answer, opt-in
  checks on the real data sets, a frozen public API, run records for every result, and registries with entry points
  so that your own model, optimiser or estimator plugs in without changing trajflow. Tested on Linux and Windows,
  Python 3.10 to 3.13.

## Install

```bash
pip install trajflow                       # numpy and pyyaml only
pip install "trajflow[fit,ml,optim]"       # scipy, scikit-learn and the optimiser back ends
pip install "trajflow[choice,plot]"        # Biogeme models, matplotlib
```

Code written for `pyssms` keeps working: `import pyssms` is an alias of `trajflow`.

## Quick tour

**Stop-and-go waves from a car-following model**

```python
from trajflow.behavior.car_following import IDM, simulate_ring
from trajflow.behavior.car_following.analysis import stability_diagram

ring = simulate_ring(IDM, n=40, circumference=1000.0, duration=900, perturbation=1.0, seed=1)
ring.v[-1].min(), ring.v[-1].max()        # 3.2 and 18.4 m/s: a jam has formed
stability_diagram(IDM).unstable_ranges()  # [(0.021, 0.133)] veh/m: where disturbances grow
```

**A fundamental diagram from measurements**

```python
from trajflow.flow import fit_fd
from trajflow.testing import synthetic_fd_points

points = synthetic_fd_points("triangular", noise=0.25, seed=1)  # or FDPoints from detectors, Edie grids, ...
fit = fit_fd(points, "triangular")
fit.capacity * 3600, fit.critical_density * 1000                # 2006 veh/h at 18.6 veh/km
```

**A critical gap with censoring**

```python
from trajflow.behavior.gap_acceptance import MaximumLikelihood
from trajflow.testing import synthetic_gaps

observations, truth = synthetic_gaps(median=4.0, seed=2)        # or offered_gaps(...) from trajectories
estimate = MaximumLikelihood().fit(observations)
estimate.critical_gap, estimate.se                             # 4.03 s (true 4.0), standard error 0.06 s
```

**Exact surrogate safety indicators**

```python
import numpy as np
from trajflow import indicators_rect

# car 1 at (-20, 0) heading east at 10 m/s; car 2 at (0, -30) heading north at 10 m/s; 4.5 x 1.8 m
k = indicators_rect(-20, 0, 0, 10, 0, 4.5, 1.8,  0, -30, np.pi / 2, 0, 10, 4.5, 1.8)
k.state, k.tadv, k.t2   # ['B'], [0.37], [2.685]: a crossing course, 0.37 s from a collision
```

All inputs may be arrays; every result has `describe()`, a small dictionary ready for a report.

## What's inside

| Part | Modules | Guide |
|---|---|---|
| Data and preprocessing | `catalog`, `io`, `trajectories`, `quality`, `preprocessing`, `following` | [Trajectory input](docs/io_and_scenarios.md), [Data notes](docs/data_notes.md) |
| Road context | `maps` (Lanelet2), `context` (road coordinates, lane sets) | [Traffic flow](docs/flow.md) |
| Traffic flow | `flow` (detectors, Edie, counts, fundamental diagrams, headways, lanes, waves) | [Traffic flow](docs/flow.md) |
| Car following | `behavior.car_following` (models, analysis, simulation, scenarios) | [Car-following models](docs/car_following.md) |
| Lane change | `behavior.lane_change` (events, profiles, MOBIL, choice models) | [Lane changing](docs/lane_change.md) |
| Gap acceptance | `behavior.gap_acceptance` (gaps, sites, merges, overtaking, estimators) | [Gap acceptance](docs/gap_acceptance.md) |
| Calibration | `fitting` (objectives, approaches, likelihood, identifiability, recovery) | [Calibration](docs/fitting.md) |
| Optimisation | `optim` (search spaces, adapters, fair comparison, profiles) | [Optimisation](docs/optim.md) |
| Machine learning | `ml` (tasks, grouped resampling, measures, benchmark, tuning) | [Machine learning](docs/ml.md) |
| Surrogate safety | `safety` (`timetime`, `ssm1d`, `severity`, `contact`, `escape`, `process`, ...) | [Methods](docs/methods.md), [Validation](docs/validation.md) |
| Energy | `energy` (fuel, battery-electric, modal and VSP models) | [Energy](docs/energy.md) |
| Experiments | `experiments` (universes of analyst choices, multiverse runs, estimands, reports) | [Experiments](docs/experiments.md) |
| Extension | `registry`, `testing`, `summary`, `provenance` | [Extending trajflow](docs/extending.md), [API reference](docs/api.md) |

## Data

trajflow never ships trajectories. Point it at your own copies of the data sets
(`TRAJFLOW_DATA_HOME`, see `trajflow.catalog.access_guide()`), and it reads them in place. Results that leave your
machine are aggregates; the few that ship with the package carry the terms of their source data
([DATA_NOTICE.md](DATA_NOTICE.md)).

## Citing

If trajflow helps your work, please cite the article on its safety core and, for the version you used, the software
archive ([CITATION.cff](CITATION.cff)):

> Naseralavi, S. S., & Mazaheri, A. (2026). pyssms: one Python package for two-dimensional time-to-collision
> indicators and car-following surrogate safety measures. *SoftwareX*, 36, 103288.
> [doi:10.1016/j.softx.2026.103288](https://doi.org/10.1016/j.softx.2026.103288)

Software archives on Zenodo: all versions [10.5281/zenodo.24050396](https://doi.org/10.5281/zenodo.24050396);
0.2.0 [10.5281/zenodo.25460790](https://doi.org/10.5281/zenodo.25460790); 0.1.0 (as pyssms)
[10.5281/zenodo.24050397](https://doi.org/10.5281/zenodo.24050397).

## Contributing

New models, estimators and data readers are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and
[Extending trajflow](docs/extending.md). Development setup:

```bash
uv venv && uv pip install -e ".[dev]"
pytest
python tools/equivalence.py --n 1000000   # writes docs/equivalence.md
python tools/benchmark.py                 # writes docs/benchmark.md
```

## Licence

Code: BSD-3-Clause ([LICENSE.txt](LICENSE.txt)).

**Data shipped inside the package** (`src/trajflow/data/`): the windows in `conflict_bank_ngsim.npz` come
from the FHWA NGSIM trajectories, licensed by the Federal Highway Administration under a modified
Creative Commons Attribution 2.0 licence (not public domain). Credit FHWA and the Next Generation
Simulation (NGSIM) program; any reuse of those data is subject to that licence
(`NGSIM_LICENSE.txt`, `NGSIM_CC-BY-2.0_legalcode.html`); the data are provided as is. Nothing from the
LevelX data sets (inD, rounD, uniD, exiD, highD) is shipped except aggregated counts and scales
(`summary_levelx.json`), which are **not** under the BSD licence of the code: they may be used for
non-commercial purposes only and must cite the data sets (`LEVELX_NOTICE.txt`). See
[DATA_NOTICE.md](DATA_NOTICE.md) for the terms of every data-derived file.

<details>
<summary><b>The safety core in detail: every measure and how it was verified</b></summary>

### The idea in one paragraph

Give each road user its own predicted arrival time at the conflict. The pairs of arrival times at which the two bodies overlap
form a convex polygon `K` (an affine preimage of the Minkowski difference of the bodies).
Undisturbed motion is the diagonal. TTC is where the diagonal enters `K`; TAdv is the distance
of `K` from the diagonal (the delay that would produce a collision); T2 and TG are the earliest
second arrivals. The 32 corner-side combinations of the 2010 appendix become one polygon, and
parallel paths, standing road users and overlapping bodies need no special cases. See
[docs/methods.md](docs/methods.md).

### Coverage and validation

| Measure | Module | Status |
|---|---|---|
| TTC, TAdv, T2, TG, state A/B/C (Laureshyn et al. 2010), any angle, any convex shape | `timetime` | verified against Appendix A (1e6 encounters) |
| Injury risk curves for pedestrians, cyclists, motorcyclists, car drivers (Lubbe et al. 2022) | `severity` | safe speeds of the paper reproduced within coefficient rounding |
| Disturbance set D, signed margin beta, Time Advantage and lateral margin as its axis readings | `disturbance` | consistent with `timetime` and `margins`; brute-force membership check; scales are inputs |
| Smallest braking that avoids a contact (shape-aware DRAC relative) | `escape` | braking curve vs conflict polygon and vs `stories`; analytic stopping case |
| Delta-V, Extended Delta-V (Laureshyn et al. 2017) | `severity` | 18 of 20 printed Table 1 rows reproduced; 2 documented gaps |
| TTC1, TTC2, TTC3, TTCD, DRAC, MDRAC, DCIA, PSD, MPSD, SDI (Naseralavi et al. 2025), car following | `ssm1d` | tested against simulations of their stories; printed-form differences in `docs/ssm1d_notes.md` |
| Motion stories (constant speed, acceleration, jerk) and first contact on straight paths | `stories` | equals `timetime` for constant speed; brute-force check for braking |
| Time margin (TAdv) and lateral margin | `timetime`, `margins` | lateral margin checked against the independent polygon code |
| Trajectory readers: SSAM `.trj` (read and write), LevelX (inD, rounD, exiD, uniD, highD), SUMO FCD, VISSIM `.fzp`, generic table | `io` | round trips on synthetic files; the LevelX readers were run on real recordings of the five LevelX data sets ([docs/io_and_scenarios.md](docs/io_and_scenarios.md)) |
| Encounter series, observed PET, TET/TIT, braking onset and (TA, v_conf), scale calibration, severity hierarchy, scenario summary and comparison, synthetic scenarios | `process`, `calibration`, `hierarchy`, `scenario`, `datasets` | unit tests on constructed cases; definitions stated in the docstrings; hierarchy and prediction-error scales computed on all recordings of inD, rounD, uniD, exiD and highD (`docs/diamond_*.md`, descriptive, nothing validated); Hyden's (1987) severity zones are approximate (see the docstrings) |
| Which face and corner touch first on a collision course, and which would touch if the road user ahead were delayed by TAdv (crossing course) | `contact` | time-stepped search; the ten corner-side configurations of Jimenez et al. (2013) come out as classes |
| NGSIM reader (US-101, I-80, Lankershim, Peachtree; feet to metres, front centre to body centre) | `io.read_ngsim` | run on all ten periods; units checked against the data set's own columns ([docs/ngsim_notes.md](docs/ngsim_notes.md)) |
| Extra per-row columns kept on request (frame, lane id, leader/follower id, accelerations; `-1` = no neighbour in every layout) | `trajectories`, `io.read_levelx`, `io.read_ngsim` (`extra_columns=`) | synthetic files; NGSIM column positions from the four data dictionaries; off by default, so 0.1.0 behaviour is unchanged |
| Follower-leader observations and episodes from the leader the data set names: clear gap, lateral offset, speeds and accelerations along the follower's heading | `following` | synthetic cases with known answers; on one recording each the gap agrees with highD's `dhw` (median difference 1.3 mm) and exiD's `leadDHW` (6.6 mm) (opt-in test, `pytest -m data`) |
| Run records (versions, git revision, settings, data identifiers; no data) | `provenance` | unit tests |
| Local data catalogue (recordings, metadata, conventions, reader dispatch, access guide) | `catalog` | synthetic data home; recording counts of all six data sets (opt-in) |
| Data-quality reports (report only: missing values, duplicates, sampling, sizes, speeds, accelerations, speed vs positions, dangling neighbour ids) | `quality` | planted problems; first recording of each data set (opt-in) |
| Car-following models IDM, OVM, Gipps, Newell, FVDM, GHR, IIDM, ACC, Krauss, Van Aerde, nonlinear Newell, Wiedemann W-74 and W-99 with one interface, the human-driver extensions (estimation errors, temporal and multi-anticipation; Human Driver Model) for any acceleration model, and the Nagel-Schreckenberg cellular automaton, (parameter schema with units and bounds, simulation against an observed leader, explicit update scheme) | `behavior.car_following` | analytic properties (equilibria, free road, Newell shift, Gipps safe stop), convergence with the step; Van Aerde FD = `flow.fd` Van Aerde; HDM factor = `1/sum 1/j^2`; runs on 20 highD episodes (opt-in); **not calibrated** |
| Analysis and simulation of any car-following model: equilibrium gap and speed, equilibrium fundamental diagram (fit any FD model to it), linear local and string stability with reaction time and stability diagram, simulated string stability, fact sheets, six benchmark scenarios (registry), platoons, ring road and open road with inflow, reaction time and acceleration noise; simulated traffic measured with the same flow tools as observed traffic | `behavior.car_following` | Newell FD = triangular FD; OVM = Bando criterion; linear vs simulated stability (IDM); delayed transfer function vs simulation; open-road traffic on the equilibrium FD (Edie); Gipps engine = native step; **illustrative default parameters, nothing calibrated** |
| Batch simulation over episodes and observed-versus-simulated comparison; calibration with exact objectives (RMSE, NRMSE, MAE, RMSPE, MAPE, Theil's U, mixed, Gaussian likelihood of gap, speed, acceleration; composite), identifiability (Hessian conditioning, correlations, profile objectives), global, local (one-step) and closed-loop platoon calibration, maximum likelihood of one-step transitions (Krauss dawdling, Gaussian errors) with standard errors, recovery studies of measurement and driver estimation errors, an objective-evaluation budget that counts every call, optimizer adapters (random search; scipy Nelder-Mead, Powell, L-BFGS-B, differential evolution; `pip install trajflow[fit]`), multi-seed runs, held-out evaluation and JSON run records; data sets with different sampling rates (NGSIM 10 Hz, LevelX 25 Hz) put on one time grid before any comparison, mixed steps refused | `behavior.car_following`, `fitting` | known parameters of IDM recovered from simulated episodes by all four scipy methods; budget and counting policy; runs on highD episodes (opt-in); **no calibrated parameters are claimed** |
| Leakage-safe machine learning over scikit-learn learners: tasks with group and time roles, splits by vehicle, recording, site, data set and time (purged, with embargo), leakage checks, one set of splits for every learner and a baseline, nested tuning, uncertainty summaries and run records; the same splits drive cross-calibration of car-following models (`pip install trajflow[ml]`) | `ml`, `fitting.cross_calibrate` | fold rules, leakage refusals, measure formulas against scikit-learn, preprocessing fitted on training rows only; runs on two highD recordings (opt-in); **no learned or calibrated results are claimed** |
| Unified optimisation: search spaces (real, log, integer, categorical, conditional) on one unit-cube encoding, an evaluation budget with one counting policy (constraints, invalid values, cache, seeded stochastic objectives, parallel batches), adapters for scipy, CMA-ES, pymoo (GA, DE, PSO, NSGA-II/III), optuna (TPE, CMA-ES, GP), nevergrad and mealpy, multi-seed runs with common start points, performance and data profiles, rank tests, hypervolume and IGD, test problems; used by calibration and ML tuning (`pip install trajflow[optim]`) | `optim` | every adapter passes the same conformance check; known optima and fronts; profiles and indicators against hand-computed values; NSGA-II beats random search on ZDT1 |
| Extension without changing trajflow: registries of car-following models, optimizers, resampling strategies and measures (in a script or by entry points of an own package), custom calibration objectives, and conformance checks for each kind (`docs/extending.md`) | `registry`, `testing` | a model, a strategy, an optimizer, a measure and an objective added from outside in the tests and used by name; plugin failures reported, built-ins never replaced silently |
| Lane changes: detection with explicit noise handling (interruptions, flicker, track boundaries, id changes without lateral movement) and definitions of crossing, side, start and end; MOBIL on any acceleration model; multinomial logit on feasible choice sets with identification checks, robust errors, alternative-specific coefficients, sampling weights and grouped cross-validation; own nested logit (closed form, exact gradient, identification counted) and optional Biogeme adapters (mixed logit with panel draws, latent classes); choice situations from trajectories (lanes from the data set's coding, recorded decision-point rule, stays sampled on a time grid, censoring at the section edges); MOBIL, MNL and a scikit-learn classifier compared on the same splits; lateral profiles (cosine, quintic, logistic, linear) with durations and peak lateral speed and acceleration | `behavior.lane_change` | synthetic maneuvers; highD sides agree with lane order (opt-in); exiD offset sign checked against geometry (opt-in); MNL equal to statsmodels `ConditionalLogit`; MNL and NL equal to Biogeme (optional tests); neighbours agree with highD's own neighbour columns in 7 778 of 7 780 rows (opt-in); **no estimated lane-choice model is claimed** |
| Gap acceptance: lags and gaps from passage times through caller-defined lines, with left, right and size censoring counted; Raff, Greenshields, interval-censored maximum likelihood (log-normal or normal) and binary logit/probit acceptance models with clustered errors; offers as accept/reject choice data for the discrete-choice models; overtaking on two-lane roads (meetings with oncomers, gaps in time and distance, net gap and margin, a share of drivers who never overtake) | `behavior.gap_acceptance` | hand-computed cases; maximum likelihood recovers a known distribution; logit/probit equal statsmodels; **no critical gap from real data yet** |
| Site lines as data from the LevelX Lanelet2 maps (UTM projection, orientation, topology, registration against the trajectories; decision, entry and conflict lines from `right_of_way` elements, JSON round trip; missing successor links repaired from trajectories or geometry; same-direction neighbours and their markings; lane drops with the crossable merge section and target lane) and extractors for yield approaches and ramp merges (adjacent lead/lag gaps, also along a curved target lane from lanelet ids, compared with the provider's neighbour columns) | `maps`, `behavior.gap_acceptance` | synthetic junction and merge with known passages and headways reproduced, also bent onto a curve; hand-built map; projection equal to pyproj; opt-in runs on rounD, inD, NGSIM I-80, exiD (aggregates only) |
| Traffic flow from trajectories: road coordinates (s, d) on straight frames, polylines and Lanelet2 paths, lane sets and lane assignment; virtual detectors (single-vehicle data, aggregation, time- and space-mean speeds, occupancy, Poisson flow intervals); Edie's generalised q, k, v on any convex time-space region, grids, moving observer, snapshots, 2D area quantities; cumulative and oblique counts, trip times, conservation checks; FD points, stationary periods, FD model library (8 models, extensible), least-squares and quantile fits, bootstrap capacity intervals; headway, spacing and speed distributions (10 families incl. Cowan M3, Branston, Buckley; extensible) with bootstrap goodness of fit, arrival-count dispersion, desired speeds with censoring; lane flow distribution, lane use, lane-change rates, overtakings; speed fields by adaptive smoothing, wave speeds (cross-correlation, shear; extensible) and Newell shifts, oscillation periods, breakdowns and capacity drop, stochastic capacity (product limit, censored Weibull/normal), hysteresis loops | `context`, `flow` | exact answers on synthetic platoons and Poisson streams (micro–macro equivalence, moving-observer relation); known wave speeds of synthetic and simulated stop-and-go fields; highD detector and Edie flows within 0.2 % (opt-in) |
| Fuel, energy and emissions from speed profiles: driving resistance and power with overrun cut-off, recuperation and start-stop; physics-based fuel consumption with constant specific consumption or an analytical engine map and best-gear choice; battery-electric energy at the plug or battery with motor limits, recuperation and a motor efficiency map; statistical modal models (polynomial, VT-micro form, VSP modes) with user coefficients; vehicle specific power and its 14 modes; integration over profiles and trajectories; speed-profile cycle factors (RPA, PKE); CO2 from fuel and electricity (extensible) | `energy` | the book's BEV driving patterns (0.182 kWh/km residential, 0.176 and 0.381 kWh/km at 80 and 150 km/h) and idle consumption (0.58 l/h) |
| Causal or centred smoothing of trajectories (moving average, exponential moving average, Savitzky-Golay) and internal-consistency reports of positions, speeds and accelerations | `preprocessing`, `quality` | unit tests (causality, noise reduction, lag, exact on polynomials, Savitzky-Golay = scipy); not tuned to a data set |
| Conflict windows: `extract_conflicts`, and a bank of windows around the most severe encounters of NGSIM that ships with the package (`datasets.load_conflict_bank("ngsim")`), plus counts and scales of the five LevelX data sets (`datasets.load_summary()`) | `bank`, `datasets` | the windows are chosen by the package's own indicators: examples and test material, **not a sample** |
| Plots of the polygon K, the disturbance set D with the signed margin, the indicator profile of an encounter, the hierarchy (needs matplotlib) | `viz` | smoke tests |
| Statistically scaled margin (beta), collision physics beyond point masses, 2-D versions of the ten car-following measures, native Aimsun input | - | **not implemented** |

</details>
