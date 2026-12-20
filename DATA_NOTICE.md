# Licences of the data files in this repository

The **code** of trajflow (formerly pyssms) is licensed under BSD-3-Clause (`LICENSE.txt`). That licence does **not**
cover the data-derived files listed below; each carries the terms of the data it was derived from.
Nothing here grants rights to the underlying data sets.

| File(s) | Derived from | Terms |
|---|---|---|
| `src/trajflow/data/conflict_bank_ngsim.npz` | FHWA NGSIM vehicle trajectories (US-101, I-80, Lankershim, Peachtree) | modified Creative Commons Attribution 2.0, licensor FHWA: credit FHWA and the NGSIM program; reuse is subject to that licence (`src/trajflow/data/NGSIM_LICENSE.txt`, `NGSIM_CC-BY-2.0_legalcode.html`) |
| `src/trajflow/data/summary_levelx.json` | LevelX drone data sets highD, inD, rounD, exiD, uniD (leveLXData) | **non-commercial use only**; cite the data sets; abstract aggregates only (`src/trajflow/data/LEVELX_NOTICE.txt`) |
| `docs/diamond_{inD,rounD,uniD,exiD,highD}.{json,md}`, `docs/{highd,exid}_ssm1d_descriptive.{json,md}` | the same LevelX data sets | as the row above |
| `docs/diamond_NGSIM*.{json,md}`, `docs/ngsim_*.{json,md}` | NGSIM | as the first row |

The trajectories themselves are never distributed with trajflow; obtain them from the providers.
