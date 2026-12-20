# Traffic flow from trajectories (`context`, `flow`)

Measurement of macroscopic traffic quantities from microscopic trajectories, with the
definitions stated and every choice recorded in the results' `settings`. Units are SI
(s, m, veh); `describe()` adds veh/h and veh/km.

## Road coordinates (`trajflow.context`)

* `RoadCoordinates`: a reference polyline with travel from its first to its last point.
  `project(x, y)` gives the arc length `s` and the offset `d` (positive to the driver's left;
  `handedness="left"` for left-handed frames such as highD), `to_xy`, `tangent`, and
  `annotate(traj)` adds the columns `s`, `d`, `v_s`, `v_d` (recorded as derived). Built from
  points, a straight axis (`from_axis`: `s = p . u`, as `LaneTopology`), or a Lanelet2 path
  (`from_lanelets`, topology checked).
* `LaneSet`: lanes with centre lines, order (left to right), kinds and extents, from a
  `LaneTopology` (highD markings, NGSIM coding) or from lanelet sequences; `assign(traj)` gives
  the nearest lane among those the row travels along. On highD recording 1 it reproduces the
  provider's `laneId` in 99.7 % of rows (opt-in test).

## Virtual detectors (`trajflow.flow.detectors`)

`passages(traj, VirtualDetector.across(road, s))` gives single-vehicle data (passage time,
spot speed, lane, length, headway, net time gap, occupancy time, spacing estimate `v h`),
interpolated linearly between samples (Treiber and Kesting 2025, ch. 5; Hoogendoorn, ch. 2).
`aggregate(T)` gives per lane and interval: count, flow, time-mean and harmonic-mean speed,
spot-speed variance, occupancy, densities `q / v_h` and `O / mean(L)`, the space-mean speed
variance `v_t v_h - v_h^2` implied by stationarity (Leutzbach's relation), and a Poisson score
interval for the flow (Daganzo 1997, ch. 6); `describe()` reports the dispersion index of the
counts, which says whether the Poisson interval is appropriate.

Crossing direction: `+1` counts passages for which `b - a` points to the right of the motion
(right-handed drawing); `VirtualDetector.across` builds the line so that travel along
increasing `s` is `+1`. A sample lying on the line belongs to one side only, so a passage is
never counted twice.

## Generalised definitions (`trajflow.flow.edie`)

On a convex region `A` of the `(t, s)` plane, `q = sum d_i / |A|`, `k = sum t_i / |A|`,
`v = q / k` (Edie; Daganzo 1997, ch. 4; Treiber and Kesting 2025, ch. 2; Ni 2026, ch. 2–3).
Trajectories are linear between samples, so the parts inside the region are exact (Cyrus–Beck
clipping).

* `Region.rectangle` (fixed section and interval), `Region.moving` (moving observer), any
  convex polygon; `edie`, `edie_grid` (cells; additive: the cells sum to the whole), per lane
  through a lane column (a segment belongs to the lane of its first sample);
* `moving_observer`: passings minus overtakings; `net / T = q - k v_obs` in stationary flow;
* `snapshot`: instantaneous density, space-mean speed and variance at one time;
* `edie_area`: two-dimensional density (veh/m²), flow vector and mean velocity on a convex area
  (Treiber and Kesting 2025, sec. 2.5), for intersections and mixed traffic.

## Cumulative counts (`flow.counts`)

`cumulative_counts(traj, stations, road=...)` gives `N_j(t)` at increasing stations `s_j`: net
passages (a passage back, e.g. noise at standstill, subtracts one) after a reference time `t0`,
labelled so that `N_0 - N_j` is the number of users between the stations (Daganzo 1997, ch. 2;
Hoogendoorn, ch. 2). From it: `oblique` (reduced curves `N - q_0 (t - t_ref)`),
`accumulation`, `total_time` (exact integral of the accumulation, veh s), `trip_times` (from
the curves at equal vehicle numbers, first-in-first-out, or `by_user=True` from each user's
passages; optional delay against a free speed) and `count_trajectories` (level curves
`N(t, s) = n`). `conservation` compares the accumulation with the users observed between the
stations: users entering inside (ramps, tracks starting in the field of view, a lane filter)
show up there, and they also shift the curve labels, so check it before using curve-based trip
times.

## Fundamental diagrams (`flow.fd`)

* Points: `FDPoints.from_grid` (Edie cells, optional time weights), `from_regions` (e.g.
  stationary periods), `from_aggregates` (detectors, `k = q / v_h` or from occupancy),
  `from_arrays`, `concat`, `per_lane` (model bounds are per lane).
* Stationary periods: `stationary_periods(counts, T, window=...)` grows periods block by block
  while the interval counts at all stations pass a Poisson dispersion test (constant and equal
  slopes of the cumulative curves); the rule is recorded in `settings`.
* Models (`FD_MODELS`, entry-point group `trajflow.fd_models`): Greenshields, Greenberg,
  Underwood, Northwestern (Drake), Pipes–Munjal, Newell (exponential), triangular, Van Aerde;
  each with a `Param` schema (SI units, bounds), `speed`, `flow`, `capacity`, `jam_density`.
  Exponential forms with a jam wave speed (Del Castillo–Benítez exponential) equal `newell`.
* Fitting: `fit_fd` (residuals in speed or flow; bounded multi-start least squares or the
  pinball loss of a quantile; `weights="density_bins"` gives each density bin equal weight;
  fixed parameters), `stochastic_fd` (several quantiles: percentile curves, Ni 2026, ch. 26),
  `bootstrap_fd` (percentile intervals of parameters, capacity and critical density; resampling
  groups, e.g. time intervals, or points). Needs scipy (extra `fit`).

## Headways and speeds (`flow.headways`)

* Families (`DISTRIBUTIONS`, entry-point group `trajflow.distributions`): exponential, shifted
  exponential, Erlang, gamma, Pearson III (shifted gamma, shape >= 1), log-normal, normal (speeds),
  and the composite models of Hoogendoorn, ch. 3: Cowan M3 (one empty zone `h0`), Branston (free
  headway = empty zone + exponential) and Buckley (free headway exponential and longer than the
  empty zone), both with a log-normal empty zone. Each has a `Param` schema, `logpdf`, `cdf`,
  `sample`, `fit` (closed-form ML where it exists, else bounded multi-start numerical ML).
  Cowan M3 has a point mass: it is fitted by the tail method above a threshold `h*` (default
  4 s, recorded) and has no AIC.
* `fit_distribution` (AIC, BIC, fixed parameters, exclusions counted), `goodness_of_fit` (KS and
  Anderson–Darling with parametric-bootstrap p-values, refitted per replicate; chi-square on
  equal-count bins), `compare_distributions`.
* `count_dispersion`: dispersion index of arrival counts per interval with both one-sided tests;
  suggests Poisson, binomial (regular) or negative binomial (platoons) with moment estimates.
* `space_headways`: spacing and net gap to the user ahead in the same lane at given times.
* `desired_speeds`: product-limit (Kaplan–Meier) estimate with constrained drivers (time
  headway below a threshold, recorded) as right-censored observations, optional censored
  parametric fit. Assumes non-informative censoring (the leader's speed does not depend on the
  follower's desired speed).
* `headway_dependence`: Spearman correlation of consecutive headways (renewal assumption) and of
  headway with speed.

## Lane use (`flow.lanes`)

* `lane_flow_distribution(aggregates, order=...)`: flow and share per lane and interval;
  `binned()` gives the mean shares against the total flow.
* `lane_use(svd, edges)`: passages per lane by speed class (or any per-passage value).
* `lane_change_rates(traj, events, regions)`: lane changes located at the crossing into the new
  lane, per region of the `(t, s)` plane, per km·h and per vehicle-km, with the region's Edie
  `q`, `k`, `v` (Treiber and Kesting 2025, sec. 17.3).
* `overtakings(traj, s0, s1)`: net overtakings, i.e. pairs whose crossing order at `s0` and `s1`
  differs (Fenwick tree, `O(n log n)`), per user and per vehicle-km.

## Waves, breakdowns and capacity (`flow.waves`)

* `SpeedObservations` (from arrays, trajectories, Edie grids or `(s, DetectorAggregates)` pairs)
  and `adaptive_smoothing(obs, t, s, sigma=..., tau=...)`: the adaptive smoothing method
  (Treiber and Helbing 2002; Treiber and Kesting 2025, sec. 6.2) with the exponential kernel
  sheared along `c_free` and `c_cong`, the congestion weight `w = (1 + tanh((V_thr -
  min(V_free, V_cong)) / dV)) / 2` and the defaults of Table 6.1 (`ASM_DEFAULTS`: 60 km/h,
  -16 km/h, 50 km/h, 10 km/h). `sigma` and `tau` have no default (about half the detector
  spacing and half the aggregation interval). Result: `SpeedField` (also `from_grid`, `series`)
  with the congestion weight and all parameters in `settings`.
* `wave_speed(field, method)` with `WAVE_SPEED_ESTIMATORS` (entry-point group
  `trajflow.wave_speed_estimators`): `"cross_correlation"` (lag of the best correlation per section
  pair, pooled by correlation-weighted least squares of lags on distances) and `"shear"`
  (slowness maximising the mean pairwise correlation). Negative speeds move upstream. For
  periodic waves restrict `max_distance` below `|c| P / 2`.
* `newell_shift(t, x_l, x_f)` and `newell_shifts(pairs, lengths=...)`: Newell's (2002) time and
  space shifts per follower by least squares over a grid of `tau`; the summary gives the
  arithmetic mean of `delta` and the harmonic mean of the wave speeds (Chiabaut, Leclercq and
  Buisson 2010). Positions are rebuilt from the leader speed and the gap.
* `oscillations(t, v)`: dominant period of the Hann-windowed periodogram; cycles, periods and
  amplitudes from a hysteresis threshold (`band`, default half the standard deviation).
* `breakdowns(t, flow, speed)`: breakdown when the speed (just upstream of the bottleneck) falls
  below 70 km/h for at least `min_intervals`, end after `min_recovery` recovered intervals;
  flow before, pre-queue maximum, queue discharge flow and capacity drop per event (Hoogendoorn,
  sec. 6.8); the B/F/C classification of Brilon, Geistefeldt and Regler (2005).
* `stochastic_capacity(flow, is_capacity)`: product-limit (Kaplan-Meier) capacity distribution
  with the risk set of all observations at or above each capacity value, and a Weibull or
  normal fit by censored maximum likelihood (Hoogendoorn, sec. 6.9.1). Mikolasek (2020,
  arXiv:2003.05355) questions the lifetime analogy behind the product-limit method; results are
  a convention to be compared across sites, not a validated capacity law.
* `hysteresis_loop(speed, spacing)` and `hysteresis_loops(pairs)`: signed loop area in the
  (speed, spacing) plane (positive counter-clockwise), orientation, and the mean spacing
  difference between acceleration and deceleration branches at equal speeds (Hoogendoorn,
  sec. 5.2). Larger spacings when accelerating give clockwise loops.

## What is tested

Exact answers on synthetic streams (`trajflow.testing.synthetic_stream`): Edie on a periodic
platoon (`q = 1/h`, `k = 1/(v h)` to 1e-9), region independence in stationary flow (rectangle,
moving and triangular regions), the moving-observer relation, grid additivity and lanes, 2D
quantities on two lanes, single-vehicle data and aggregates (headway, gap, occupancy, both
densities), and, on a Poisson stream with mixed speeds, the micro–macro equivalence: Edie's
speed equals the harmonic mean of the detector speeds exactly when every vehicle crosses the
region, and the snapshot speed variance matches the Leutzbach-implied variance. Opt-in
(`pytest -m data`): on highD recording 1 (lower carriageway) detector and Edie flows are
1783 and 1780 veh/h and the speeds 30.43 and 30.48 m/s; NGSIM US-101 detector flows are
plausible per lane.

Counts and FD (session 13): platoon trip times and level curves exact, offsets give zero
conservation error, totals of curve and per-user trip times and the accumulation integral agree
to 1e-9 with overtaking, backward passages subtract, an entry inside the section is reported.
Every FD model passes `check_fd_model` (monotone speed, capacity is the maximum flow, recovery
from noise-free points); noisy recovery (3 %), quantile curves cover their share of points
(±3 %), bootstrap intervals contain the true capacity, Edie points of exact stationary streams
recover Greenshields to 1e-4, and stationary periods split a Poisson demand change at 900 s.
Opt-in on highD recording 1: 7 users enter between the stations after `t0` (conservation
error 7), which makes curve-based trip times about 9 s too short; the triangular fit (jam
density fixed at 0.13 veh/m per lane) gives `vf` ≈ 30.9 m/s, while `w` is not identified in
this uncongested recording.

Headways and lanes (session 14): every family passes `check_distribution` (draws follow the cdf,
the density integrates to it, the fit recovers the defaults); closed forms recover known
parameters, the Erlang profile finds the integer shape, Cowan M3's tail method recovers `phi`
and `lam`, Branston's parameters are recovered and preferred by AIC on Branston data; the
bootstrap KS/AD tests accept the true family and reject a wrong one; Poisson, regular and
platooned arrivals are told apart; platoon spacings are exact; censored desired speeds remove the
bias of the naive estimate; lane shares, lane-change rates and overtakings (against brute force)
are exact on synthetic streams. Opt-in on highD recording 1 (lower carriageway, 450 passages at
mid-section): Branston and Buckley fit the left-lane headways best by AIC (exponential worst),
counts are over-dispersed in the left lane (index 2.7) and under-dispersed in the right (0.4);
lane shares 57/43 %; product-limit median desired speed 40.9 m/s (116 free, 332 constrained at
5 s); 226 net overtakings on 332 m (1.6 per vehicle-km); 41 lane changes, about 480 per km·h.

Waves (session 20): the ASM reconstructs a congested travelling wave from detectors 1 km apart
(60 s averages) with an RMSE of about 1 m/s between the detectors where isotropic smoothing has
more than 3 m/s, and gives back -16 km/h from the reconstructed field; both wave-speed
estimators pass `check_wave_speed_estimator` (congested and free waves with noise, 5 %); on an
IDM ring with stop-and-go waves the wave moves upstream (-5 to -25 km/h), the two estimators
agree within 5 % and the dominant period at a fixed point equals the circumference over the
wave speed (10 %); Newell shifts of a Newell platoon are recovered (`tau` within 0.11 s, `delta`
within 0.4 m); periods and amplitudes of a sine with trend; breakdown events, flows, capacity
drop and B/F/C classes on a constructed series; the product limit on a hand example; Weibull
and normal censored fits recover the median capacity of simulated censored data (2 %); loop
areas and orientations of ellipses.
