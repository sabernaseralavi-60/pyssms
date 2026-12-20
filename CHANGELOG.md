# Changelog

## 0.2.0 (2026-12-20): trajflow (formerly pyssms)

* **New name.** The distribution and import name is now `trajflow`. `import pyssms` and every `pyssms.<module>` stay
  working as aliases of the same objects; `pip install pyssms` (0.2.0) installs trajflow and the alias; plugins under the
  old entry-point groups `pyssms.<kind>` are still loaded; `PYSSMS_DATA_HOME` is still read (`TRAJFLOW_DATA_HOME` first).
  Nothing of 0.1.0 was removed; its public API and golden numbers are frozen in the tests.
* `safety`: one namespace for all surrogate-safety modules of 0.1.0.
* Data and preprocessing: `catalog` (local data sets highD, inD, rounD, exiD, uniD, NGSIM), `quality` (reports, consistency),
  smoothing (`sema`, Savitzky-Golay), `following` (leader-follower pairs), `provenance` (run records).
* Road context: `maps` (Lanelet2 maps, UTM, registration, neighbours, lane drops, topology repair), `context` (road
  coordinates along lanes, lane sets).
* `flow`: virtual detectors, Edie's generalised definitions, cumulative counts, fundamental diagrams (model library, fitting,
  bootstrap, stationary periods), headway and desired-speed distributions, lane use, speed fields by adaptive smoothing,
  wave speeds, oscillations, breakdowns and capacity drop, stochastic capacity, hysteresis.
* `behavior.car_following`: IDM, Gipps, Newell, OVM, FVDM, GHR, IIDM, ACC, Krauss, Van Aerde, nonlinear Newell,
  Wiedemann 74/99, Human Driver Model, Nagel-Schreckenberg; equilibrium, fundamental diagram, linear and simulated string
  stability, fact sheets; platoon, ring and open-road simulation; scenarios.
* `behavior.lane_change`: event detection, lateral profiles and durations, MOBIL, choice situations, multinomial and nested
  logit, optional Biogeme adapters (mixed and latent-class logit), comparison with machine-learning classifiers.
* `behavior.gap_acceptance`: offered gaps with censoring at yield lines, ramp merges, lane drops and overtaking; Raff,
  maximum likelihood, logit and probit acceptance models.
* `fitting`: calibration objectives and approaches (global, local, platoon), likelihood for stochastic models,
  identifiability and profiles, cross-calibration, recovery studies.
* `optim`: search spaces, counted problems with budgets, adapters for scipy, CMA-ES, pymoo, Optuna, Nevergrad and
  mealpy, fair comparisons, performance and data profiles, test problems.
* `ml`: leakage-safe tasks, grouped and time-aware resampling, measures, benchmarks and tuning over scikit-learn.
* `energy`: driving resistance, physics-based fuel with engine maps, battery-electric energy, modal and VSP models, CO2.
* Extension points: `registry` (with entry-point groups `trajflow.<kind>`), conformance checks in `testing`, `describe()` on
  every result (`summary`). API reference in `docs/api.md`.
* Data notices: `DATA_NOTICE.md` and `LEVELX_NOTICE.txt`; the LevelX aggregates (non-commercial terms, citations) are not
  under BSD-3-Clause.

## 0.1.0 (2026-11-08): initial release

* `timetime`: one conflict polygon K in the plane of the two predicted arrival times gives TTC (state A), Time Advantage, T2 and Time Gap (state B) and
  the no-overlap state C, for two convex translating bodies at any approach angle; vectorised; 8-row and 12-row forms of K for rectangles.
* `reference.laureshyn2010`: independent implementation of Appendix A of Laureshyn et al. (2010) (32 corner-side combinations); equivalence
  report (`docs/equivalence.md`) and benchmark (`docs/benchmark.md`).
* `ssm1d`: the ten car-following measures of the 2025 framework (TTC1, TTC2, TTC3, TTCD, DRAC, MDRAC, DCIA, PSD, MPSD, SDI), tested against
  simulations of their motion stories.
* `contact`, `escape`, `stories`, `margins`, `disturbance`, `severity` (Delta-V, Extended Delta-V, injury-risk curves).
* Trajectory input and processing: `io` (SSAM, SUMO FCD, VISSIM, LevelX, NGSIM, generic table), `preprocessing`, `process`, `calibration`,
  `hierarchy`, `scenario`, `bank` and `datasets` (synthetic scenarios, a bank of NGSIM conflict windows under the FHWA licence text, aggregated
  counts and scales of the five LevelX data sets; no LevelX trajectories), `viz`.
* Tests: pytest suite in `tests/`; continuous integration on Linux and Windows with Python 3.10 and 3.13.
* Article: `paper_softwarex/` holds the sources, the number-injection scripts and the figures of the accompanying software article.

Everything reported by the tools is descriptive; no indicator is validated against observed outcomes in this release.
