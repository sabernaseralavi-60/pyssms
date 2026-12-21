# P1-highD: first frozen universe on real aggregates

Analyst choices for car-following surrogate safety measures on highD (60 recordings, 6 sites):
7 measures (`trajflow.ssm1d`) x story parameters {(1.0 s, 6 m/s^2), (1.5 s, 4 m/s^2)} x 4
threshold levels = 44 specifications (measures without parameters run once). Outcomes are the
three aggregations of P1 D7: share of pair-frames, critical encounters per vehicle-hour and
critical time per vehicle-hour. Estimands E2-E4 over sites; bootstrap of Kendall's W over
recordings within site. Design: `MAP_sessions/P1_NOVELTY_AND_DESIGN.md`.

1. `make_universe.py` wrote `universe.yaml`; it was committed (bee0c55) before any data run.
2. `run_study.py run k/n` evaluates the cached 1-s samples of `tools/levelx_ssm1d.py`
   (`runs_local/ssm1d/highD`, git-ignored); per-recording cells stay in `runs_local/studies`.
3. `run_study.py report` writes `results/` (per-site aggregates and the run record only).

Scope of this universe (fixed, not varied): provider's leader (`precedingId`), no smoothing,
1-s sampling (encounters shorter than 1 s can be missed), no horizon (no effect for thresholds
<= 3 s). Smoothing (D5), candidate pairs (D6), 2-D indicators and the other data sets need the
raw trajectories and are the next universe. Descriptive only: no crash outcome, so no measure is
validated. Per-measure descriptive statistics of the same samples had been computed before
(`docs/highD_ssm1d_descriptive.md`); the universe was frozen before any multiverse run.
