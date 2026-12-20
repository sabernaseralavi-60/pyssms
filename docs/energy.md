# Fuel, energy and emissions (`trajflow.energy`)

Microscopic (modal) consumption and energy models evaluated on speed profiles from trajectory
data or simulations. Source: Treiber and Kesting (2025), *Traffic Flow Dynamics*, 2nd ed.,
chapter 23. Units are SI; grades are rise over run (0.05 = 5 %); rates are per second.

## Driving resistance and power

* `driving_resistance(v, a, grade, vehicle)`:
  `F = m_dyn a + m g (mu cos phi + sin phi) + cd rho A v^2 / 2` with `phi = arctan(grade)`
  (eq. 23.5; the book uses the small-angle form `(mu + phi) m g`, which differs by less than
  0.2 % at 5 %).
* `power_demand(..., mode=...)`: `P0 + v F` with overrun fuel cut-off `max(P0 + vF, 0)`
  (`"cutoff"`, eq. 23.7, default), `P0 + max(vF, 0)` (`"no_cutoff"`, eq. 23.8) or ideal
  recuperation `P0 + vF` (`"recuperation"`, eq. 23.9); `start_stop=True` sets the power to zero
  while standing (`v < stop_speed` and `a <= 0`).
* `Vehicle` and `VEHICLES`: `car_ice` (Table 23.2: 1500 kg, dynamic mass 1650 kg, `mu` 0.01,
  `cd` 0.3, 2 m^2, `P0` 2 kW) and `car_bev` (Table 23.3: 2000 kg, 2100 kg, 0.01, 0.3, 2.3 m^2,
  1 kW); air density 1.3 kg/m^3.

## Models (registry `ENERGY_MODELS`)

Every model is a class with `name`, `quantity`, `unit` (of the rate), `total_unit`,
`rate(v, a, grade)` (broadcasting; NaN where the operating point is not admissible) and
`describe()`. `energy_model(name, **options)` makes one.

| name | class | rate | source |
|---|---|---|---|
| `physics_fuel` | `PhysicsFuel` | l/s | sec. 23.3.4 |
| `bev` | `BEVEnergy` | W (negative when recuperating) | sec. 23.4 |
| `polynomial` | `PolynomialFuel` | user unit | eq. 23.2 |
| `vt_micro` | `VTMicroForm` | user unit | form of eq. 23.3 |
| `vsp_modal` | `VSPModal` | user unit | Frey, Zhang and Rouphail (2008) |

**`PhysicsFuel`.** With a constant specific consumption (default 290 ml/kWh) the rate is
`C_spec P` (eq. 23.15); at idle with `P0` = 2 kW this is 0.58 l/h (the book: about 0.6 l/h).
With an `EngineMap` (eq. 23.18, `eta = M / M_i [1 - (1 + M_i / M_bar)^-delta]`,
`M_i = M + (mu0 + mu1 f + mu2 f^2) M_max`; defaults: the 180 kW Diesel of Fig. 23.4) and a
`Gearbox` (ratios, tyre radius and effective-mass ratios of Table 23.2), each gear is evaluated
(engine speed `i v / (2 pi r)`, eq. 23.16, torque `P / (2 pi f)`) and the admissible gear with
the lowest consumption is used. Choices: below the idling speed the engine runs at idling speed
(slipping clutch); standing vehicles idle; operating points above the torque, power or engine
speed limits are not admissible (NaN). The exponential efficiency decrease near the limits
mentioned in the text is not modelled. `operating_point` returns gear, engine speed, torque and
efficiency. The map defaults pair a Diesel engine with the gearbox of a gasoline car (both from
the book); give your own for real vehicles.

**`BEVEnergy`.** `P = P0 + vF` without cut-off. At the plug (eq. 23.29):
`P / (eta_mot eta_batt^2)` when `P >= 0`, `P eta_mot` otherwise; at the battery (eq. 23.26):
`P / (eta_batt eta_mot)` and `P eta_batt eta_mot`. The motor (single gear `i = 4`, tyre radius
0.311 m, 600 Nm, 180 kW, 140 rev/s; Table 23.3) delivers at most
`P_m = min(P_max, 2 pi f M_max)`: higher demand is not admissible, stronger braking is
recuperated only down to `-P_m` (the rest is friction braking, reported). `motor_efficiency` is a
constant (default 0.9) or a `MotorMap` (eqs. 23.23-23.25, symmetric generator regime). Checked
against the book's driving patterns: residential area 0.182 kWh per km (acceleration 0.154,
braking -0.081, cruising 0.109 kWh), rural road 0.176 and freeway 0.381 kWh/km.

**Statistical models** need coefficients from the user: trajflow ships no emission-factor tables
(none has been verified and licensed for redistribution). `speed_scale` and
`acceleration_scale` convert SI inputs to the units of a published table (3.6 for km/h and
km/h/s).

**Vehicle specific power.** `vsp(v, a, grade)` = `v (1.1 a + g sin(arctan grade) + 0.132)
+ 0.000302 v^3` (kW/t; SI form of the coefficients used by Frey, Zhang and Rouphail 2008;
concept: Jimenez et al. 1999). `vsp_modes` bins it into the 14 modes `FREY_VSP_EDGES`
(`< -2`, `[-2, 0)`, `[0, 1)`, `[1, 4)`, ..., `>= 39` kW/t).

## Integration

* `energy_profile(model, t, v, a=None, grade=0)`: trapezoid integral, running total, distance,
  per-kilometre value and the number of samples that are not admissible. Without `a` the
  acceleration is `np.gradient(v, t)`; smooth noisy speeds first (`preprocessing`) and check
  them (`quality.consistency`), because the power is clipped (cut-off, limits) and noise in the
  acceleration does not average out. `on_infeasible`: `"nan"` (default), `"ignore"` (biased
  low; the count is reported) or `"raise"`.
* `trajectory_energy(traj, model, grade=..., acceleration=...)`: per road user of a
  `Trajectories` (speed `|v|`; grade and acceleration constants or extra columns); also works on
  `to_trajectories()` of the car-following simulators, so consumption under different models or
  scenarios uses one code path.
* `cycle_factors(t, v, grade=None)`: the speed-profile factors of Table 23.1 (time in speed
  classes, standing time, speed standard deviation, mean and standard deviation of accelerations
  and decelerations, acceleration-deceleration cycles, steep uphill time) plus the relative
  positive acceleration `RPA = sum v dv+ / x` and positive kinetic energy
  `PKE = sum d(v^2)+ / x`, computed on intervals (exact for piecewise-linear profiles).
* `co2_from_fuel` (2.39 kg/l gasoline, 2.69 kg/l Diesel; sec. 23.1.3) and
  `co2_from_electricity(joules, intensity)` (the user states the grid's kg/kWh).

Not implemented: the macroscopic aggregation (eq. 23.22) over a speed field, measured
(tabulated) engine maps, hybrid powertrain management, cold starts.

## References

* Treiber, M., Kesting, A. (2025). *Traffic Flow Dynamics: Data, Models and Simulation*, 2nd
  ed., ch. 23. Springer.
* Frey, H. C., Zhang, K., Rouphail, N. M. (2008). Fuel use and emissions comparisons for
  alternative routes, time of day, road grade, and vehicles based on in-use measurements.
  *Environmental Science & Technology* 42, 2483-2489.
* Jimenez, J. L., McLintock, P. M., McRae, G. J., Nelson, D. D., Zahniser, M. S. (1999).
  Vehicle specific power: a useful parameter for remote sensing and emission studies. Ninth CRC
  On-Road Vehicle Emissions Workshop, San Diego.
