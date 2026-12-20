# trajflow

![trajflow: from vehicle trajectories to traffic science](figures/readme/banner.svg)

Trajectory-based traffic analysis in Python. It began as continuous surrogate safety indicators for road-user encounters (TTC, Time Advantage, T2 and Time Gap for arbitrary approach angles, computed exactly on a time-time conflict polygon) and now also covers traffic flow measurement, driver behaviour models, their calibration, optimisation and energy. Version 0.2.0. Until 0.2.0rc1 the package was called **pyssms**: `import pyssms` and every `pyssms.<module>` still work (aliases of the trajflow modules), and 0.1.0 stays citable under its DOI.

![Six results computed by trajflow on simulated or synthetic data](figures/readme/gallery.png)

## Parts

| Part | Modules | Page |
|---|---|---|
| Surrogate safety indicators | `trajflow.safety` (re-exports `timetime`, `ssm1d`, `severity`, `contact`, `margins`, `stories`, `disturbance`, `escape`, `hierarchy`, `process`, `scenario`, `bank`, `calibration`) | [Methods](methods.md), [Validation](validation.md) |
| Data and preprocessing | `catalog`, `datasets`, `io`, `trajectories`, `quality`, `preprocessing` | [Trajectory input](io_and_scenarios.md), [Data notes](data_notes.md) |
| Road context | `maps` (Lanelet2), `context` (road coordinates, lane sets) | [Traffic flow](flow.md), [Gap acceptance](gap_acceptance.md) |
| Traffic flow | `flow` (detectors, Edie, counts, fundamental diagrams, headways, lanes, waves) | [Traffic flow](flow.md) |
| Car following | `behavior.car_following` (models, analysis, simulation, scenarios) | [Car-following models](car_following.md) |
| Lane change | `behavior.lane_change` (events, profiles, MOBIL, choice models) | [Lane changing](lane_change.md) |
| Gap acceptance | `behavior.gap_acceptance` (gaps, sites, merges, overtaking, estimators) | [Gap acceptance](gap_acceptance.md) |
| Calibration | `fitting` (objectives, approaches, likelihood, identifiability, recovery) | [Calibration](fitting.md) |
| Optimisation | `optim` (search spaces, adapters, fair comparison, profiles) | [Optimisation](optim.md) |
| Machine learning | `ml` (tasks, grouped resampling, measures, benchmark, tuning) | [Machine learning](ml.md) |
| Energy | `energy` (fuel, BEV, modal models, VSP) | [Energy](energy.md) |
| Experiments | `experiments` (universes, multiverse runs, estimands, reports) | [Experiments](experiments.md) |
| Extension points | `registry`, `testing`, `summary`, `provenance` | [Extending](extending.md), [API reference](api.md) |

Every result object has `describe()` (a small JSON-friendly dictionary); every extensible kind has a registry with an entry-point group and a conformance check.

## Install

```
pip install trajflow
```

## Five-minute tour

```python
import numpy as np
from trajflow import indicators_rect

k = indicators_rect(-20, 0, 0, 10, 0, 4.5, 1.8,  0, -30, np.pi / 2, 0, 10, 4.5, 1.8)
k.state, k.tadv, k.t2   # crossing course (B), 0.37 s, 2.685 s
```

## Pages

* [API reference](api.md): every public module and name with its one-line summary.

* [Validation](validation.md): what reproduces and what does not.
* [Data notes](data_notes.md): the pitfalls found while building the package.
* [NGSIM](ngsim_notes.md): source, licence (modified CC BY 2.0, not public domain), reader decisions, checks, the shipped conflict bank, and what the hierarchy counts depend on.
