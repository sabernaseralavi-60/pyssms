# Car-following models

`trajflow.behavior.car_following` gives car-following models one interface (the four below; more in [More models](#more-models-and-the-cellular-automaton)): IDM (Treiber, Hennecke and Helbing, 2000), OVM (Bando et al., 1995), Gipps (1981) and Newell (2002). Each model has a parameter schema (`Param`: unit, illustrative default from the reference, search bounds, meaning), `check` (fills in defaults, rejects unknown names and values outside the bounds), `simulate` against an observed leader, and `describe` (a plain dictionary for run records).

## Conventions

* One lane, one direction, SI units. `x` is the follower's front, `x_rear` the leader's rear, `gap = x_rear - x` (the clear gap of `following` and `ssm1d`), approach rate `v - v_lead`.
* IDM and OVM are integrated with an explicit scheme: `"ballistic"` (default; Treiber and Kanagaraj, 2015) or `"euler"`. Gipps runs on its own step `tau` and Newell is a position map (`update = "map"`, scheme `"native"`).
* Speeds never become negative. A simulated collision does not stop the run: the first time with `gap <= 0` is recorded (`collided`, `t_collision`).

## From observed episodes to simulations

```python
from trajflow import catalog
from trajflow.following import following_pairs, episode_table
from trajflow.behavior.car_following import IDM, episode_data, simulate_episodes, compare

tr = catalog.recording("highD", 1).read(extra_columns=("precedingId",))
pairs = following_pairs(tr, max_step=0.05).longer_than(10.0)
episodes = [episode_data(pairs, int(e)) for e in episode_table(pairs)["episode"]]
sims = simulate_episodes(IDM(), episodes, {"T": 1.2})
comparisons = [compare(e, s) for e, s in zip(episodes, sims)]
comparisons[0].error("gap")      # simulated - observed, valid samples only
```

`episode_data` places the follower at the trapezoidal integral of its observed speed and the leader's rear at that position plus the observed gap, so the observed gap is reproduced exactly. Episodes must lie on a regular time grid.

`compare` aligns `gap`, `speed` and `acceleration`. A sample where either value is not finite (for instance a missing observed acceleration) is excluded, never filled, and counted by `n_valid`.

## Data sets with different sampling rates

NGSIM is sampled at 10 Hz (0.1 s), highD, inD, rounD, exiD and uniD at 25 Hz (0.04 s); the catalogue reports each recording's `frame_rate`. The time step matters twice: it is the simulation step of IDM and OVM (the result of an explicit scheme depends on it), and pooled objectives count samples, so a 25 Hz episode would weigh 2.5 times a 10 Hz episode of the same duration. The ratio 2.5 is not an integer, so taking every n-th sample is not possible.

Rule: models are compared on one time grid. `fitting.calibrate` and `fitting.evaluate` refuse episodes with different steps (`grid_step`), and `common_grid` puts several sets on one step (by default the coarsest, 0.1 s):

```python
from trajflow.behavior.car_following import common_grid
ngsim_eps, highd_eps = common_grid(ngsim_eps, highd_eps)          # both on 0.1 s
```

`resample(episode, dt, method="mean")` averages the samples of each window `[t_k - dt/2, t_k + dt/2)` (a box filter, which also acts against aliasing) and keeps complete windows only, because a window cut by the end of the episode would average one side only and shift the value in time; an episode already on the target step is returned unchanged. `method="linear"` interpolates and can also refine the step. Missing values are ignored inside a window. The follower position is re-integrated from the resampled speed and the leader's rear is `x + gap`, so the resampled gap is reproduced exactly.

A common grid removes the effect of the sampling rate only. Other differences between data sets remain and must be reported with any comparison: measurement noise and the provider's own smoothing (NGSIM speeds and accelerations are known to be inconsistent with its positions, see `docs/ngsim_notes.md`), how accelerations were obtained, vehicle reference points (handled by the readers), and the minimum episode duration, which should be set in seconds (`longer_than(10.0)`), not in samples.

## Equilibrium and the fundamental diagram of any model

`analysis` works on every registered model through the model interface. `equilibrium_gap(model, v)` is the gap `s_e(v)` at which a follower at `v` behind a leader at `v` does not accelerate, `equilibrium_speed(model, s)` its inverse `V_e(s)`; the model's own closed forms are used where it has them (IDM, Newell), otherwise the equation `a(s, v, v) = 0` is solved by bisection on the acceleration form (assumption, true for the built-in models: the equilibrium acceleration increases with the gap and decreases with the speed). `s_e(v) = inf` at and above the desired speed.

`equilibrium_fd(model, params, length=5.0)` gives the micro-macro coupling `k = 1/(s + L)`, `q = k V_e(s)`, with `capacity`, `jam_density`, `free_speed` and `points()`, which returns `flow.FDPoints` so that any model of `flow.FD_MODELS` can be fitted to it:

```python
from trajflow.behavior.car_following import equilibrium_fd
from trajflow.flow.fd import fit_fd

fd = equilibrium_fd("idm", {"T": 1.2}, length=4.5)
fd.capacity                                   # (k_c veh/m, q_c veh/s)
fit_fd(fd.points(), "van_aerde", target="flow").params
```

Checked: the generic bisection reproduces the IDM closed form to 1e-10; Newell's FD equals the triangular FD with `vf = v_free`, `w = (delta + L)/tau`, `kj = 1/(delta + L)`, and fitting the triangular model to it recovers these values; simulated open-road traffic measured with Edie's definitions lies on the equilibrium FD (speed within 0.1 %).

## Stability

`linear_stability(model, v, reaction_time=0)` linearises the acceleration form at the equilibrium (central differences `f_s`, `f_v`, `f_l`) and reports local stability (for `T_r = 0`: `f_s > 0`, `f_v < 0`; with a reaction time the roots of `lambda^2 e^{lambda T_r} - f_v lambda + f_s` are counted by the argument principle), the long-wave coefficient `f_v^2 - f_l^2 - 2 f_s` and the largest gain of the transfer function `G(i omega)` on a frequency grid; string stable means locally stable and `|G| <= 1` everywhere. `stability_diagram` repeats it along the equilibrium curve (`unstable_ranges()` in density, speed or flow) and `transfer_function` gives `G` itself.

The analysis is in continuous time and needs an acceleration form; for Gipps it concerns the continuous approximation of its step. `platoon_response(model, v)` decides by simulation for any model, also Newell (neutral: growth exactly 1): 30 followers in equilibrium, a smooth speed dip of the leader, and the mean amplification per vehicle over the second half of the platoon (the first followers filter out the decaying frequencies). Checked: OVM string stability equals Bando's criterion `V'(s) <= 1/(2 tau)` at every speed; linear and simulated verdicts agree for IDM (unstable at 8 m/s, stable at 28 m/s with the default parameters); the delayed transfer function matches simulated amplitude ratios within 1 %; the local-stability verdict with delay matches simulation (OVM at 31 m/s: stable at `T_r = 0.6 s`, unstable at 1.0 s). Weak instabilities can need more vehicles than the simulated platoon has; the simulated verdict for Gipps near its desired speed differs from the continuous approximation.

## Simulation: platoons, ring road, open road

* `simulate_platoon(model, leader, n)`: followers behind an observed or synthetic `LeaderInput`, each with the model's own `simulate` (every model), or with the common engine when a reaction time or noise is given. Parameters can differ per follower.
* `simulate_ring(model, n, circumference, duration=...)`: vehicles equally spaced at equilibrium, one moved back by `perturbation`; unwrapped positions.
* `simulate_road(model, road_length, duration=..., inflow=... | arrivals=...)`: entry from a FIFO point queue when `V_e(gap) >= min_entry_speed`, at `min(v_entry, V_e(gap))`; exit at `road_length`; an optional `downstream` leader (slow vehicle, obstacle); constant or Poisson arrivals.
* Engine: simultaneous explicit update (`"ballistic"` or `"euler"`), a reaction time `T_r` (all inputs delayed, interpolated between steps), additive acceleration noise `Noise(sigma, tau_c)` (Ornstein-Uhlenbeck, seeded), gaps floored at `GAP_FLOOR`, collisions recorded. Models without an acceleration form are refused; Gipps with `dt = tau` reproduces its native step exactly (checked).
* Every result has `to_trajectories()` (column `s`), so `flow.edie`, detectors and counts measure simulated traffic as they measure observed traffic.

## Benchmark scenarios and fact sheets

`SCENARIOS` (registry, entry-point group `trajflow.cf_scenarios`) holds factories `(dt=0.1) -> Scenario` (synthetic leader and initial state): `free_start`, `start`, `stop`, `approach`, `cut_in`, `stop_and_go`. `run_scenarios(models)` runs every model in every scenario on the same grid and returns rows of `scenario_metrics` (collision, smallest gap and TTC, largest acceleration, braking and jerk, final gap and speed). `fact_sheet(model)` collects the desired speed, jam gap and density, time gap `(s_e(v_ref) - s_e(0))/v_ref` at half the desired speed, capacity and critical density, maximum acceleration and time to 90 % of the desired speed from `free_start`, maximum braking and stopping gap from `approach`, whether all scenarios are collision-free, and the string-stable speed ranges. With the default (illustrative) parameters OVM collides in `approach`, a known property of the model, not of the code.

## More models and the cellular automaton

`library` adds five models, registered in `MODELS` and used by every tool above: `FVDM` (Jiang, Wu and Zhu, 2001; OVM plus `lam (v_l - v)`; its string-stability condition `V'(s) <= 1/(2 tau) + lam` is checked against `linear_stability`), `GHR` (Gazis, Herman and Rothery, 1961; `c v^m (v_l - v) / s^l`, with `m = l = 0` the linear model of Chandler, Herman and Montroll, 1958; clipped to `[-b_max, a_max]`, which is not part of the original; it has no unique equilibrium, so `equilibrium_gap` and `fact_sheet` refuse it), `IIDM` (Treiber and Kesting, 2013; equilibrium gap `s0 + vT`), `ACC` (Kesting, Treiber and Helbing, 2010; IDM blended with the constant-acceleration heuristic, coolness `c`; the interface has no leader acceleration, so the heuristic assumes a leader that does not accelerate) and `Krauss` (1998; safe-speed map with dawdling `eps`, seeded per instance, `eps = 0` deterministic; equilibrium of the deterministic part). Each has a fact sheet (`fact_sheet`, GHR excepted). `library` also has `VanAerde` (Van Aerde, 1995; Rakha and Crowther, 2002; speed map `v' = min(V_e(s), v + a_max dt)` on Van Aerde's steady state, parameterised by `vf`, `rc = vc/vf`, `c3`, the clear jam gap and the leader length so that every point of the search box is valid; `fd_params()` gives the matching `flow.fd.VanAerde` parameters, and the two fundamental diagrams agree in the tests) and `NewellNonlinear` (Newell, 1961; `v(t + T) = v0 [1 - exp(-lam (s(t) - d) / v0)]` as a delay map, closed-form equilibria; not the 2002 `Newell`).

`wiedemann` has the deterministic action-point models `Wiedemann74` and `Wiedemann99` in the consistent formulation of Treiber and Kesting (2025, Sect. 13.9): regime boundaries AX, ABX, SDX, SDV, CLDV, OPDV (`boundaries()`), regimes `free`, `approaching`, `closing_in`, `following`, `braking`, `collision` (`classify()`, `regimes()`), the recommended consistent accelerations (also W-74's free acceleration for W-99, so `CC9` is not used) and the action-point memory of the following regime (`+b0` when entered from free driving, `-b0` from approaching or braking). They have no unique equilibrium (refused), so platoons need explicit gaps; the multi-vehicle engine (ring, open road) needs an acceleration form and refuses them.

`human` adds the human-driver extensions of Treiber and Kesting (2025, Sect. 13.3-13.5) to any acceleration model in `simulate_platoon` and `simulate_ring` (`human=HumanDriver(...)`): estimation errors of the gap (log-normal, `V_s`) and of the leader speed (`sigma_r`, the error of the inverse TTC), both Ornstein-Uhlenbeck with persistence `tau_e`; temporal anticipation with the reaction time (constant acceleration for the own vehicle, constant speeds for the others); multi-anticipation over `n_a` vehicles with the factor `c(v)` that keeps the fundamental diagram (tabulated for any model; `1/sum 1/j^2` for the IDM, checked in the tests). `hdm()` gives the Human Driver Model's settings (Table 13.1): `simulate_platoon("idm", leader, n, **hdm(), seed=1)`. The open road does not take `human` yet.

`nagel_schreckenberg(n_cells, n_vehicles, steps=..., v_max=5, p=0.25, cell_length=7.5, dt=1.0)` runs the Nagel-Schreckenberg automaton on a ring (parallel update; random, uniform or compact start; warm-up; seed) and returns a `CASimulation` with flow, density, mean speed and `to_trajectories()` for `trajflow.flow`. With `p = 0` the stationary flow equals `min(rho v_max, 1 - rho)` (tested at five densities).

## What has been checked

Analytic properties (IDM and OVM equilibria, free road, Newell's shift, Gipps' safe stop; see also the checks listed in the sections above), convergence with the step, simulations that reproduce themselves, and runs on observed highD episodes (opt-in tests, `pytest -m data`). The defaults are illustrative values from the references, not calibrated values; calibration is in [fitting](fitting.md).
