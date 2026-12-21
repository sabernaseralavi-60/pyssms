# Experiment report: p1-highd-ssm1d

* rows: 264
* specifications: 44
* units: 6
* full_size: 56
* exclusions: 1
* fingerprint: ccfd6444ca3884ec
* frozen: matches the frozen universe
* seed: None
* trajflow: 0.3.0
* python: 3.10.12
* created_utc: 2026-12-21T07:29:40+00:00

| dimension | options |
|---|---|
| indicator | ttc1, ttc2, ttcd, drac, mdrac, psd, mpsd |
| params | p1, p2 |
| threshold | L1, L2, L3, L4 |

## Undefined values

* none

## Outcome `share`

| unit | defined | min | max | max/min | q75/q25 | exceeding |
|---|---|---|---|---|---|---|
| highD-L1 | 44 | 5.38e-06 | 0.987 | 1.83e+05 | 1.09e+04 | None |
| highD-L2 | 44 | 0 | 0.985 | None | 7.24e+03 | None |
| highD-L3 | 44 | 0 | 0.98 | None | 2.49e+03 | None |
| highD-L4 | 44 | 0 | 0.985 | None | 3.93e+03 | None |
| highD-L5 | 44 | 0 | 0.988 | None | 4.61e+03 | None |
| highD-L6 | 44 | 0 | 0.981 | None | 3.62e+03 | None |

Ranking over 44 specifications (0 left out): Kendall's W 0.148, top unit highD-L3 first in 0.341 of them, pairwise reversal rate 0.355.

Variance shares (log scale, 246 rows; model R² 0.998):

| term | share |
|---|---|
| indicator | 0.833 |
| indicator:threshold | 0.059 |
| threshold | 0.0495 |
| indicator:unit | 0.0062 |
| indicator:params | 0.00519 |
| unit | 0.00257 |
| threshold:unit | 0.000135 |
| params:threshold | 0.00013 |
| params:unit | 4.74e-05 |
| params | 2.49e-05 |

## Outcome `events_per_veh_h`

| unit | defined | min | max | max/min | q75/q25 | exceeding |
|---|---|---|---|---|---|---|
| highD-L1 | 44 | 0.0157 | 290 | 1.85e+04 | 1.26e+03 | None |
| highD-L2 | 44 | 0 | 273 | None | 828 | None |
| highD-L3 | 44 | 0 | 276 | None | 372 | None |
| highD-L4 | 44 | 0 | 305 | None | 558 | None |
| highD-L5 | 44 | 0 | 283 | None | 546 | None |
| highD-L6 | 44 | 0 | 298 | None | 441 | None |

Ranking over 44 specifications (0 left out): Kendall's W 0.16, top unit highD-L4 first in 0.364 of them, pairwise reversal rate 0.367.

Variance shares (log scale, 246 rows; model R² 0.997):

| term | share |
|---|---|
| indicator | 0.818 |
| indicator:threshold | 0.0609 |
| threshold | 0.0573 |
| indicator:unit | 0.00746 |
| indicator:params | 0.00592 |
| unit | 0.0032 |
| threshold:unit | 0.000274 |
| params | 0.000162 |
| params:threshold | 9.66e-05 |
| params:unit | 5.32e-05 |

## Outcome `tet_s_per_veh_h`

| unit | defined | min | max | max/min | q75/q25 | exceeding |
|---|---|---|---|---|---|---|
| highD-L1 | 44 | 0.0157 | 2.8e+03 | 1.78e+05 | 1.09e+04 | None |
| highD-L2 | 44 | 0 | 2.47e+03 | None | 7.3e+03 | None |
| highD-L3 | 44 | 0 | 2.1e+03 | None | 2.48e+03 | None |
| highD-L4 | 44 | 0 | 2.24e+03 | None | 3.98e+03 | None |
| highD-L5 | 44 | 0 | 2.6e+03 | None | 4.76e+03 | None |
| highD-L6 | 44 | 0 | 2.45e+03 | None | 3.59e+03 | None |

Ranking over 44 specifications (0 left out): Kendall's W 0.189, top unit highD-L1 first in 0.568 of them, pairwise reversal rate 0.333.

Variance shares (log scale, 246 rows; model R² 0.998):

| term | share |
|---|---|
| indicator | 0.836 |
| indicator:threshold | 0.0592 |
| threshold | 0.0494 |
| indicator:unit | 0.00638 |
| indicator:params | 0.00517 |
| unit | 0.00129 |
| threshold:unit | 0.000145 |
| params:threshold | 0.000124 |
| params:unit | 4.52e-05 |
| params | 2.3e-05 |

## Recordings per site and bootstrap of Kendall's W

* highD-L1: 37 recordings
* highD-L2: 3 recordings
* highD-L3: 3 recordings
* highD-L4: 4 recordings
* highD-L5: 10 recordings
* highD-L6: 3 recordings

| outcome | W (sites, multiverse) | 95 % bootstrap interval (recordings within site) |
|---|---|---|
| share | 0.148 | 0.053 - 0.325 |
| events_per_veh_h | 0.160 | 0.079 - 0.340 |
| tet_s_per_veh_h | 0.189 | 0.090 - 0.384 |
