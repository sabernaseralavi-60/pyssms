r"""Multi-seed optimisation, fair comparison of optimizers and benchmarks over problems.

:func:`optimize` runs one optimizer once per seed on the same problem settings (space, budget,
counting, constraints, start rule). Each seed gives three independent streams
(``numpy.random.SeedSequence(seed).spawn(3)``): the start point, the optimizer and a stochastic
objective. So, for a given seed, **every optimizer gets the same start point and the same noise
stream** (fair comparison, MAP 10.2); optimizers that do not use a start point say so
(``uses_x0`` in their description).

Start point (``init``): ``"random"`` (uniform on the cube, from the seed), ``"center"`` or
``"defaults"`` (the dimensions' defaults). The value at the start point, ``start_value``, is
computed outside the budget (it is ``f_0`` of the convergence test in :mod:`.profiles`).

:func:`compare_optimizers` runs several optimizers on one problem and checks that only the
optimizer differs; :func:`benchmark` runs them on several problems and gives performance and
data profiles, ranks and, for several objectives, hypervolumes.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.geometry import FloatArray
from trajflow.optim.adapters import get_optimizer
from trajflow.optim.functions import ProblemSpec
from trajflow.optim.problem import BudgetExhausted, Problem
from trajflow.optim.profiles import (
    average_ranks,
    data_profile,
    evaluations_to_target,
    friedman_test,
    hypervolume,
    pairwise_wilcoxon,
    performance_profile,
)
from trajflow.optim.space import SearchSpace
from trajflow.summary import Describable

__all__ = [
    "INITS",
    "Benchmark",
    "Comparison",
    "OptimRun",
    "OptimizationResult",
    "benchmark",
    "compare_optimizers",
    "optimize",
]

INITS = ("random", "center", "defaults")


def _j(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


@dataclass(frozen=True)
class OptimRun(Describable):
    """One optimizer run (one seed).

    Attributes:
        seed: Seed.
        start: Start parameters.
        start_value: Objective at the start point (outside the budget; list for several).
        best_params: Best parameters (one objective; ``None`` if nothing valid was found).
        best_value: Best value (``inf`` if nothing valid).
        n_evals, n_invalid, n_infeasible, n_cache_hits: Counts (see :class:`~.problem.Problem`).
        termination: ``"budget"`` or ``"converged"``.
        message: The optimizer's message (empty when stopped by the budget).
        wall_time_s: Wall time (additional information, not the budget).
        trace: Best value after each evaluation (one objective; empty otherwise).
        front: Non-dominated values (several objectives; empty otherwise).
        front_params: Their parameters.
    """

    seed: int
    start: dict[str, Any]
    start_value: Any
    best_params: dict[str, Any] | None
    best_value: float
    n_evals: int
    n_invalid: int
    n_infeasible: int
    n_cache_hits: int
    termination: str
    message: str
    wall_time_s: float
    trace: FloatArray = field(repr=False)
    front: FloatArray = field(repr=False)
    front_params: list[dict[str, Any]] = field(repr=False)

    def as_dict(self, with_trace: bool = True) -> dict[str, Any]:
        """Plain dictionary."""
        skip = {"trace", "front", "front_params"}
        d = {k: _j(getattr(self, k)) for k in self.__dataclass_fields__ if k not in skip}
        if with_trace:
            d["trace"] = [float(v) for v in self.trace]
        if self.front.size:
            d["front"] = self.front.tolist()
            d["front_params"] = self.front_params
        return d


@dataclass(frozen=True)
class OptimizationResult(Describable):
    """All runs of one optimizer on one problem, with the settings.

    Attributes:
        config: Problem, space, optimizer, budget, counting, init and seeds.
        runs: One :class:`OptimRun` per seed, in seed order.
    """

    config: dict[str, Any]
    runs: tuple[OptimRun, ...]

    @property
    def best(self) -> OptimRun:
        """Run with the smallest best value (one objective)."""
        return min(self.runs, key=lambda r: r.best_value)

    def traces(self) -> FloatArray:
        """Best-so-far values, seeds x budget (padded with each run's last value)."""
        b = int(self.config["budget"])
        out = np.full((len(self.runs), b), np.inf)
        for i, r in enumerate(self.runs):
            if r.trace.size:
                out[i, : r.trace.size] = r.trace
                out[i, r.trace.size :] = r.trace[-1]
        return out

    def summary(self) -> dict[str, Any]:
        """Variability of the best value over seeds and evaluation counts."""
        v = np.array([r.best_value for r in self.runs], dtype=float)
        fin = v[np.isfinite(v)]

        def st(f: Callable[[FloatArray], Any]) -> float:
            return float(f(fin)) if fin.size else float("nan")

        return {"n_runs": len(self.runs), "n_finite": int(fin.size),
                "best_value_min": st(np.min), "best_value_median": st(np.median),
                "best_value_mean": st(np.mean),
                "best_value_sd": float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan"),
                "best_value_max": st(np.max),
                "n_evals_total": int(sum(r.n_evals for r in self.runs)),
                "terminations": {t: sum(r.termination == t for r in self.runs)
                                 for t in sorted({r.termination for r in self.runs})},
                "wall_time_s_total": float(sum(r.wall_time_s for r in self.runs))}  # fmt: skip

    def record(self, repo: str | Path | None = None, note: str = "",
               with_trace: bool = True) -> dict[str, Any]:  # fmt: skip
        """Run record (:func:`trajflow.provenance.run_record`) with runs and summary."""
        from trajflow.provenance import DEFAULT_PACKAGES, run_record

        lib = self.config["optimizer"].get("library")
        pk = tuple(dict.fromkeys((*DEFAULT_PACKAGES, "scipy", *([lib] if lib else []))))
        rec = run_record(config=self.config, seed=None, data={"problem": self.config["problem"]},
                         packages=pk, repo=repo, note=note)  # fmt: skip
        rec["kind"] = "optimization"
        rec["seeds"] = [r.seed for r in self.runs]
        rec["hardware"] = {"cpu_count": os.cpu_count(), "n_jobs": 1}
        rec["runs"] = [r.as_dict(with_trace) for r in self.runs]
        rec["summary"] = self.summary()
        return rec

    def save(self, path: str | Path, overwrite: bool = False, **kw: Any) -> Path:
        """Write :meth:`record` as JSON."""
        from trajflow.provenance import write_record

        return write_record(self.record(**kw), path, overwrite=overwrite)


def _spec(problem: ProblemSpec | Callable[..., Any], space: SearchSpace | None,
          n_objectives: int, constraints: Sequence[Any],
          stochastic: bool) -> ProblemSpec:  # fmt: skip
    if isinstance(problem, ProblemSpec):
        if space is not None:
            raise ValueError("give the space either in the ProblemSpec or as space=")
        return problem
    if space is None:
        raise ValueError("a plain objective needs space=")
    return ProblemSpec(getattr(problem, "__name__", "objective"), problem, space,
                       int(n_objectives), constraints=tuple(constraints),
                       stochastic=stochastic)  # fmt: skip


def _optimizer(opt: Any) -> tuple[Any, dict[str, Any]]:
    o = get_optimizer(opt) if isinstance(opt, str) else opt
    desc = o.describe() if hasattr(o, "describe") else {"name": o.name, "settings": o.settings}
    return o, {**desc, "stochastic": bool(o.stochastic)}


def optimize(
    problem: ProblemSpec | Callable[..., Any],
    space: SearchSpace | None = None,
    optimizer: Any = "random",
    budget: int = 100,
    seeds: Sequence[int] = (0,),
    init: str = "random",
    n_objectives: int = 1,
    constraints: Sequence[Callable[[dict[str, Any]], float]] = (),
    invalid: str = "inf",
    penalty: float | None = None,
    cache: bool = False,
    stochastic: bool = False,
) -> OptimizationResult:
    """Minimise ``problem`` with ``optimizer``, once per seed (see the module docstring).

    Args:
        problem: A :class:`~.functions.ProblemSpec` or ``fun(params)`` (then give ``space``,
            and ``n_objectives``, ``constraints``, ``stochastic`` as needed).
        space: Search space of a plain objective.
        optimizer: Name in :data:`~.adapters.OPTIMIZERS` or an adapter object.
        budget: Counted evaluations per run.
        seeds: One run per seed (distinct integers).
        init: ``"random"``, ``"center"`` or ``"defaults"``.
        n_objectives: Objectives of a plain objective.
        constraints: Constraints of a plain objective.
        invalid: Invalid-evaluation policy (see :class:`~.problem.Problem`).
        penalty: Value for ``invalid="penalty"``.
        cache: Serve exact repeats from a cache.
        stochastic: A plain objective takes a generator.
    """
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}")
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty sequence of distinct integers")
    spec = _spec(problem, space, n_objectives, constraints, stochastic)
    opt, desc = _optimizer(optimizer)
    if spec.n_objectives > 1 and not getattr(opt, "supports_multi", False):
        raise ValueError(f"optimizer {opt.name!r} does not support several objectives")
    runs = []
    for seed in seeds:
        s_init, s_opt, s_fun = np.random.SeedSequence(seed).spawn(3)
        fseed = int(s_fun.generate_state(1)[0])
        pargs = (spec.n_objectives, spec.constraints, invalid, penalty, cache, spec.stochastic,
                 fseed)  # fmt: skip
        prob = Problem(spec.fun, spec.space, budget, *pargs)
        if init == "random":
            x0 = np.random.default_rng(s_init).uniform(size=prob.dim)
        elif init == "center":
            x0 = np.full(prob.dim, 0.5)
        else:
            x0 = spec.space.defaults()
        probe = Problem(spec.fun, spec.space, 1, *pargs)
        sv = probe(x0)
        t0 = time.perf_counter()
        try:
            msg, term = opt.minimize(prob, prob.dim, x0, np.random.default_rng(s_opt)), "converged"
        except BudgetExhausted:
            msg, term = "", "budget"
        wall = time.perf_counter() - t0
        trace: FloatArray
        front: FloatArray
        fparams: list[dict[str, Any]]
        if spec.n_objectives == 1:
            trace, front, fparams = prob.trace, np.empty((0, 1)), []
        else:
            front, fparams = prob.front()
            trace = np.empty(0)
        runs.append(OptimRun(seed, spec.space.decode(x0), _j(sv), prob.best_params,
                             prob.best_value, prob.n_evals, prob.n_invalid, prob.n_infeasible,
                             prob.n_cache_hits, term, str(msg), wall, trace, front,
                             fparams))  # fmt: skip
    config = {"problem": spec.describe(), "optimizer": desc, "budget": int(budget),
              "budget_unit": "objective evaluations",
              "counting": ("every call counts (invalid, infeasible, repeated); "
                           + ("exact repeats cached, not counted" if cache else "no cache")),
              "invalid": invalid, "penalty": penalty, "init": init, "seeds": seeds,
              "start_value": "evaluated outside the budget"}  # fmt: skip
    return OptimizationResult(config, tuple(runs))


def _labelled(optimizers: Sequence[Any] | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(optimizers, Mapping):
        items = list(optimizers.items())
    else:
        items = []
        for o in optimizers:
            name = o if isinstance(o, str) else getattr(o, "name", type(o).__name__)
            items.append((str(name), o))
    labels = [k for k, _ in items]
    if len(set(labels)) != len(labels):
        raise ValueError(f"optimizer labels must be distinct (use a mapping): {labels}")
    return dict(items)


@dataclass(frozen=True)
class Comparison(Describable):
    """Several optimizers on one problem under the same settings.

    Attributes:
        results: ``{label: OptimizationResult}``.
    """

    results: dict[str, OptimizationResult]

    def table(self) -> list[dict[str, Any]]:
        """One row per optimizer: summary of the best values over seeds."""
        return [{"optimizer": k, **r.summary()} for k, r in self.results.items()]

    def differing_settings(self) -> dict[str, list[Any]]:
        """Settings other than the optimizer that differ between results (should be empty)."""
        keys = ("problem", "budget", "counting", "invalid", "penalty", "init", "seeds")
        rs = list(self.results.values())
        out: dict[str, list[Any]] = {}
        for k in keys:
            vals = [r.config.get(k) for r in rs]
            if any(v != vals[0] for v in vals[1:]):
                out[k] = vals
        return out


def compare_optimizers(problem: ProblemSpec | Callable[..., Any],
                       optimizers: Sequence[Any] | Mapping[str, Any],
                       **kw: Any) -> Comparison:  # fmt: skip
    """Run every optimizer with :func:`optimize` and the same keyword arguments ``kw``."""
    out = {k: optimize(problem, optimizer=o, **kw) for k, o in _labelled(optimizers).items()}
    return Comparison(out)


@dataclass(frozen=True)
class Benchmark(Describable):
    """Optimizers on several problems (same budget, seeds and start rule).

    Attributes:
        results: ``{problem name: {optimizer label: OptimizationResult}}``.
        specs: The problems.
    """

    results: dict[str, dict[str, OptimizationResult]]
    specs: dict[str, ProblemSpec] = field(repr=False)

    @property
    def labels(self) -> list[str]:
        """Optimizer labels."""
        return list(next(iter(self.results.values())))

    def final_values(self) -> tuple[FloatArray, list[tuple[str, int]]]:
        """Best values, instances (problem, seed) x optimizers, and the instance keys."""
        rows, keys = [], []
        for p, res in self.results.items():
            seeds = next(iter(res.values())).config["seeds"]
            for i, s in enumerate(seeds):
                rows.append([res[k].runs[i].best_value for k in self.labels])
                keys.append((p, int(s)))
        return np.array(rows, dtype=float), keys

    def evaluations(self, tau: float = 1e-3, reference: str = "best") -> FloatArray:
        """``t_{p,s}`` for every instance (problem, seed) x optimizer.

        Args:
            tau: Tolerance of the convergence test.
            reference: ``"best"`` (``f_L`` = best value of any optimizer on the instance) or
                ``"known"`` (the problem's ``f_opt``, else the best value).
        """
        if reference not in ("best", "known"):
            raise ValueError("reference must be 'best' or 'known'")
        out = []
        for p, res in self.results.items():
            rs = [res[k] for k in self.labels]
            for i in range(len(rs[0].runs)):
                runs = [r.runs[i] for r in rs]
                f_low = min(r.best_value for r in runs)
                fo = self.specs[p].f_opt
                if reference == "known" and fo is not None:
                    f_low = min(f_low, fo)
                f0 = float(runs[0].start_value)
                out.append([evaluations_to_target(r.trace, f0, f_low, tau) for r in runs])
        return np.array(out, dtype=float)

    def performance_profile(self, alphas: Sequence[float], tau: float = 1e-3,
                            reference: str = "best") -> FloatArray:  # fmt: skip
        """Performance profile, alphas x optimizers."""
        return performance_profile(self.evaluations(tau, reference), alphas)

    def data_profile(self, kappas: Sequence[float], tau: float = 1e-3,
                     reference: str = "best") -> FloatArray:  # fmt: skip
        """Data profile (budget in units of ``n_p + 1`` evaluations), kappas x optimizers."""
        n = [self.specs[p].space.dim for p, _ in self.final_values()[1]]
        return data_profile(self.evaluations(tau, reference), n, kappas)

    def ranks(self, block: str = "problem") -> dict[str, Any]:
        """Average ranks, Friedman test (>= 3 optimizers) and pairwise Wilcoxon tests.

        Args:
            block: ``"problem"`` (median over seeds per problem) or ``"instance"``.
        """
        v, keys = self.final_values()
        if block == "problem":
            names = list(dict.fromkeys(p for p, _ in keys))
            v = np.array([np.median(v[[k[0] == n for k in keys]], axis=0) for n in names])
        elif block != "instance":
            raise ValueError("block must be 'problem' or 'instance'")
        out: dict[str, Any] = {"labels": self.labels, "block": block, "n_blocks": v.shape[0],
                               "average_ranks": average_ranks(v).tolist()}  # fmt: skip
        if v.shape[1] >= 3 and v.shape[0] >= 2:
            out["friedman"] = friedman_test(v)
        if v.shape[0] >= 2:
            out["pairwise"] = pairwise_wilcoxon(v, self.labels)
        return out

    def hypervolumes(self, ref: Sequence[float]) -> dict[str, dict[str, list[float]]]:
        """Hypervolume of each run's front, ``{problem: {optimizer: [per seed]}}``."""
        return {p: {k: [hypervolume(r.front, ref) for r in res[k].runs] for k in self.labels}
                for p, res in self.results.items()}  # fmt: skip


def benchmark(problems: Sequence[ProblemSpec], optimizers: Sequence[Any] | Mapping[str, Any],
              **kw: Any) -> Benchmark:  # fmt: skip
    """Run every optimizer on every problem with :func:`optimize` and the same ``kw``."""
    names = [p.name for p in problems]
    if len(set(names)) != len(names):
        raise ValueError(f"problem names must be distinct: {names}")
    labelled = _labelled(optimizers)
    res = {p.name: {k: optimize(p, optimizer=o, **kw) for k, o in labelled.items()}
           for p in problems}  # fmt: skip
    return Benchmark(res, {p.name: p for p in problems})
