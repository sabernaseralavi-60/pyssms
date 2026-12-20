r"""Multi-seed calibration runner, held-out evaluation and run records.

:func:`calibrate` runs one optimizer once per seed on the same :class:`~.problem.Problem`
settings (same episodes, objective, bounds, budget and initialisation rule) and returns a
:class:`CalibrationResult` holding every run, never only the best one. Each seed gives two
independent random streams (``numpy.random.SeedSequence(seed).spawn(2)``): one draws the start
point, the other drives the optimizer.

Start point (``init``):

* ``"random"`` (default): uniform in the search bounds, from the seed;
* ``"defaults"``: the model's defaults clipped into the bounds (the same for every seed, so a
  deterministic optimizer then gives identical runs).

Termination reasons: ``"budget"`` (the evaluation budget was used up) or ``"converged"`` (the
optimizer stopped by itself; its message is kept). :meth:`CalibrationResult.record` gives a
JSON-serialisable run record (:func:`trajflow.provenance.run_record`) with the fields of MAP 10.3;
episodes are identified by their numbers, sample counts and a SHA-256 fingerprint of the observed
arrays, never by copies of the data.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import CarFollowingModel
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.fitting.objectives import Objective, ObjectiveFunction, metrics
from trajflow.fitting.optimizers import get_optimizer
from trajflow.fitting.problem import BudgetExhausted, Problem
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = [
    "COMPARABLE_KEYS",
    "INITS",
    "CalibrationResult",
    "Run",
    "calibrate",
    "compare_settings",
    "episodes_fingerprint",
    "evaluate",
]

#: Start-point rules.
INITS = ("random", "defaults")
#: Settings that must agree for results to be compared (see :func:`compare_settings`).
COMPARABLE_KEYS = ("dt", "objective", "optimizer", "budget", "counting", "search_space", "scheme",
                   "init", "seeds", "free", "fixed", "bounds", "approach")  # fmt: skip


@dataclass(frozen=True)
class Run(Describable):
    """One optimizer run (one seed).

    Attributes:
        seed: Seed of the run.
        start: Start parameters (free ones only).
        best_params: Best complete parameter set found.
        best_value: Its objective value (``inf`` if every evaluation was invalid).
        n_evals: Evaluations used (``<= budget``).
        n_invalid: Invalid evaluations among them.
        n_collided: Collided episodes at the best parameters.
        termination: ``"budget"`` or ``"converged"``.
        message: The optimizer's own message (empty when stopped by the budget).
        wall_time_s: Wall time of the run (s; additional information, not the budget).
        trace: Best value so far after each evaluation.
    """

    seed: int
    start: dict[str, float]
    best_params: dict[str, float]
    best_value: float
    n_evals: int
    n_invalid: int
    n_collided: int
    termination: str
    message: str
    wall_time_s: float
    trace: FloatArray = field(repr=False)

    def as_dict(self, with_trace: bool = True) -> dict[str, Any]:
        """Plain dictionary (``trace`` as a list)."""
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "trace"}
        if with_trace:
            d["trace"] = [float(v) for v in self.trace]
        return d


@dataclass(frozen=True)
class CalibrationResult(Describable):
    """All runs of one calibration, with the settings that produced them.

    Attributes:
        config: Model, objective, optimizer, budget, free and fixed parameters, bounds, scheme,
            init and seeds (JSON-serialisable).
        data: Episode identifiers and fingerprint, plus the caller's data description.
        runs: One :class:`Run` per seed, in seed order.
    """

    config: dict[str, Any]
    data: dict[str, Any]
    runs: tuple[Run, ...]

    @property
    def best(self) -> Run:
        """Run with the smallest best value (first one on ties)."""
        return min(self.runs, key=lambda r: r.best_value)

    def summary(self) -> dict[str, Any]:
        """Variability of the best value over seeds, and evaluation counts."""
        v = np.array([r.best_value for r in self.runs], dtype=float)
        fin = v[np.isfinite(v)]

        def stat(f: Any) -> float:
            return float(f(fin)) if fin.size else float("nan")

        return {
            "n_runs": len(self.runs), "n_finite": int(fin.size),
            "best_value_min": stat(np.min), "best_value_median": stat(np.median),
            "best_value_mean": stat(np.mean),
            "best_value_sd": float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan"),
            "best_value_max": stat(np.max),
            "n_evals_total": int(sum(r.n_evals for r in self.runs)),
            "terminations": {t: sum(r.termination == t for r in self.runs)
                             for t in sorted({r.termination for r in self.runs})},
            "wall_time_s_total": float(sum(r.wall_time_s for r in self.runs)),
        }  # fmt: skip

    def record(self, repo: str | Path | None = None, note: str = "",
               with_trace: bool = True) -> dict[str, Any]:  # fmt: skip
        """Run record (:func:`trajflow.provenance.run_record`) with runs and summary."""
        from trajflow.provenance import DEFAULT_PACKAGES, run_record

        pk = tuple(dict.fromkeys((*DEFAULT_PACKAGES, "scipy")))
        rec = run_record(config=self.config, seed=None, data=self.data, packages=pk, repo=repo,
                         note=note)  # fmt: skip
        rec["kind"] = "calibration"
        rec["seeds"] = [r.seed for r in self.runs]
        rec["hardware"] = {"cpu_count": os.cpu_count(), "n_jobs": 1}
        rec["runs"] = [r.as_dict(with_trace) for r in self.runs]
        rec["summary"] = self.summary()
        rec["best"] = {"seed": self.best.seed, "params": self.best.best_params,
                       "value": self.best.best_value}  # fmt: skip
        return rec

    def save(self, path: str | Path, overwrite: bool = False, **kw: Any) -> Path:
        """Write :meth:`record` as JSON (:func:`trajflow.provenance.write_record`)."""
        from trajflow.provenance import write_record

        return write_record(self.record(**kw), path, overwrite=overwrite)


def episodes_fingerprint(episodes: Sequence[Any]) -> dict[str, Any]:
    """Identifiers of ``episodes`` (or platoons) without their data: numbers, counts, SHA-256.

    For :class:`~.platoon.PlatoonData` the hash covers the leader and every follower's observed
    gaps and speeds, and ``n_followers`` is added.
    """
    from trajflow.fitting.platoon import PlatoonData

    h = hashlib.sha256()
    for e in episodes:
        h.update(np.int64(e.episode).tobytes())
        for arr in (e.leader.t, e.gap, e.v, e.leader.v):
            h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    extra = ({"n_followers": [int(e.n) for e in episodes]}
             if episodes and all(isinstance(e, PlatoonData) for e in episodes) else {})
    steps = sorted({round(float(e.dt), 9) for e in episodes})
    return {
        "n_episodes": len(episodes), "episodes": [int(e.episode) for e in episodes],
        "dt": steps[0] if len(steps) == 1 else steps,
        "n_samples": int(sum(e.leader.t.size for e in episodes)),
        "sha256": h.hexdigest(), **extra,
    }  # fmt: skip


def _optimizer(opt: Any) -> tuple[Any, dict[str, Any]]:
    o = get_optimizer(opt) if isinstance(opt, str) else opt
    desc = o.describe() if hasattr(o, "describe") else {"name": o.name, "settings": o.settings}
    return o, {**desc, "stochastic": bool(o.stochastic)}


def calibrate(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    objective: ObjectiveFunction | None = None,
    optimizer: Any = "nelder-mead",
    budget: int = 500,
    seeds: Sequence[int] = (0,),
    free: Sequence[str] | None = None,
    fixed: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    scheme: str | None = None,
    init: str = "random",
    data: Mapping[str, Any] | None = None,
    approach: str = "global",
) -> CalibrationResult:
    """Calibrate ``model`` on ``episodes``, once per seed (see the module docstring).

    Args:
        model: Car-following model.
        episodes: Training episodes (keep held-out episodes for :func:`evaluate`).
        objective: Default ``Objective()`` (pooled RMSE of the gap, m).
        optimizer: A name of :data:`~.optimizers.OPTIMIZERS` or an adapter object.
        budget: Objective evaluations per run (the primary budget).
        seeds: One run per seed.
        free: Parameters to calibrate (see :class:`~.problem.Problem`).
        fixed: Parameters held fixed.
        bounds: Search bounds of free parameters.
        scheme: Update scheme (``None``: the model's default).
        init: ``"random"`` or ``"defaults"``.
        data: Description of the data (recording ids, split, preprocessing); JSON-serialisable,
            never data rows.
        approach: ``"global"`` (default), ``"local"`` or ``"platoon"``
            (:class:`~.problem.Problem`); for ``"local"`` the default objective is the pooled
            RMSE of the next speed (m/s).
    """
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}")
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty sequence of distinct integers")
    obj = objective if objective is not None else (
        Objective(measure="speed") if approach == "local" else Objective())
    opt, opt_desc = _optimizer(optimizer)
    runs = []
    probe = Problem(model, episodes, obj, budget, free, fixed, bounds, scheme, approach)
    for seed in seeds:
        prob = Problem(model, episodes, obj, budget, free, fixed, bounds, scheme, approach)
        s_init, s_opt = np.random.SeedSequence(seed).spawn(2)
        if init == "random":
            x0 = np.random.default_rng(s_init).uniform(size=prob.dim)
        else:
            x0 = prob.to_unit(model.defaults())
        start = {n: prob.to_params(x0)[n] for n in prob.names}
        t0 = time.perf_counter()
        try:
            msg, term = opt.minimize(prob, prob.dim, x0, np.random.default_rng(s_opt)), "converged"
        except BudgetExhausted:
            msg, term = "", "budget"
        wall = time.perf_counter() - t0
        best = prob.to_params(prob.best_u) if prob.best_u is not None else prob.to_params(x0)
        runs.append(Run(seed, start, best, prob.best_value, prob.n_evals, prob.n_invalid,
                        prob.best_collided, term, str(msg), wall, prob.trace))  # fmt: skip
    config = {
        "dt": probe.dt, "dt_unit": "s (simulation step and objective grid)",
        "model": model.describe(), "objective": obj.describe(), "optimizer": opt_desc,
        "budget": int(budget), "budget_unit": "objective evaluations",
        "counting": "every call counts (invalid, repeated, finite-difference); no cache",
        "free": list(probe.names), "fixed": probe.fixed,
        "bounds": {n: [float(lo), float(hi)]
                   for n, lo, hi in zip(probe.names, probe.lower, probe.upper, strict=True)},
        "search_space": "unit cube, linear map to bounds", "scheme": scheme or "model default",
        "init": init, "seeds": seeds, "approach": approach,
    }  # fmt: skip
    return CalibrationResult(config, {**episodes_fingerprint(episodes), **dict(data or {})},
                             tuple(runs))  # fmt: skip


def evaluate(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    params: Mapping[str, float] | None = None,
    objective: ObjectiveFunction | None = None,
    measures: Sequence[str] = ("gap", "speed"),
    scheme: str | None = None,
    approach: str = "global",
) -> dict[str, Any]:
    """Metrics of ``model`` with ``params`` on ``episodes`` (for instance held-out ones).

    The episodes must share one time step; to compare data sets with different rates, evaluate
    every set on the same step (:func:`~trajflow.behavior.car_following.common_grid`).

    ``approach`` as in :func:`calibrate` (``"local"`` reports one-step errors; use
    ``measures=("speed", "acceleration")`` there). Returns :func:`~.objectives.metrics` plus,
    when ``objective`` is given, its value under ``"objective"``, and the episodes' fingerprint
    under ``"data"``.
    """
    from trajflow.fitting.problem import comparisons, data_step

    data_step(episodes, approach)  # one time step, as in calibration
    comps = comparisons(model, episodes, model.check(params), scheme, approach)
    out: dict[str, Any] = dict(metrics(comps, measures))
    if objective is not None:
        out["objective"] = objective(comps)
    out["data"] = episodes_fingerprint(episodes)
    return out


def compare_settings(
    *results: CalibrationResult, keys: Sequence[str] = COMPARABLE_KEYS
) -> dict[str, list[Any]]:
    """Settings that differ between ``results``, ``{key: [value of each result]}``.

    An empty dictionary means the results were produced under the same ``keys`` (by default
    :data:`COMPARABLE_KEYS`: time step, objective, optimizer and its settings, budget, counting
    policy, search space, scheme, start rule, seeds, free and fixed parameters, bounds). Leave out
    the key that is meant to differ, for instance ``"optimizer"`` when comparing optimizers;
    ``"free"``, ``"fixed"`` and ``"bounds"`` differ by nature between different models. The data
    are not compared here: comparing models across data sets is the point of such a check.
    """
    if len(results) < 2:
        raise ValueError("give at least two results")
    out: dict[str, list[Any]] = {}
    for k in keys:
        vals = [r.config.get(k) for r in results]
        if any(v != vals[0] for v in vals[1:]):
            out[k] = vals
    return out
