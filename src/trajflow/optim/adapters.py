r"""Thin optimizer adapters on the unit cube (registry :data:`OPTIMIZERS`).

Every adapter has ``name``, ``stochastic``, ``settings`` and
``minimize(fun, dim, x0, rng) -> message``: it minimises ``fun`` over ``[0, 1]^dim`` until it
stops by itself (the message says why) or ``fun`` raises
:class:`~.problem.BudgetExhausted`. Adapters never report a best point: the problem keeps it.
Optional members: ``supports_multi`` (``fun`` returns one value per objective), ``describe()``.
An adapter may read ``getattr(fun, "budget", None)`` to configure a budget-aware method
(nevergrad's portfolio); it never gets more evaluations than the budget.

Rank-based methods (CMA-ES, pymoo, optuna, nevergrad, mealpy) receive a non-finite value
(invalid or infeasible point) replaced by a value worse than every finite value seen so far in
the run, which keeps the ranking; the problem's record keeps the true value.

Built in: ``random`` (no dependency); scipy ``nelder-mead``, ``powell``, ``l-bfgs-b``,
``differential-evolution`` (extra ``fit``); ``cma-es`` (cma); ``pymoo-ga``, ``pymoo-de``,
``pymoo-pso``, ``pymoo-nsga2``, ``pymoo-nsga3`` (pymoo); ``optuna-tpe``, ``optuna-cmaes``,
``optuna-gp`` (optuna; CMA-ES needs ``cmaes``, GP needs ``torch``); ``nevergrad`` (any
optimizer of nevergrad's registry, default ``NGOpt``); ``mealpy`` (any mealpy optimizer, default
``OriginalGWO``). Native options are passed through unchanged and recorded. Extra ``optim``
installs scipy, cma, pymoo, optuna, cmaes and nevergrad; mealpy is installed separately (its
releases pin an old numpy).
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable, Mapping
from typing import Any, Protocol, cast

import numpy as np

from trajflow.geometry import FloatArray
from trajflow.registry import Registry

__all__ = [
    "OPTIMIZERS",
    "CMAES",
    "DifferentialEvolution",
    "Mealpy",
    "Nevergrad",
    "Optimizer",
    "Optuna",
    "Pymoo",
    "RandomSearch",
    "ScipyMinimize",
    "get_optimizer",
]

Fun = Callable[[FloatArray], Any]


class Optimizer(Protocol):
    """What the runners need from an optimizer."""

    name: str
    stochastic: bool
    settings: Mapping[str, Any]

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Minimise ``fun`` on the unit cube; return a termination message."""
        ...


def _lib(module: str, extra: str = "optim") -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as err:  # pragma: no cover - depends on the environment
        top = module.split(".")[0]
        raise ImportError(f"this optimizer needs {top}: pip install trajflow[{extra}]") from err


def _version(dist: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:  # pragma: no cover
        return None


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(1, 2**31 - 1))


class _Finite:
    """Replace non-finite values by a value worse than every finite one seen (per objective)."""

    def __init__(self, fun: Fun) -> None:
        self.fun = fun
        self.worst: FloatArray | None = None

    def __call__(self, x: Any) -> Any:
        f = np.atleast_1d(np.asarray(self.fun(np.asarray(x, dtype=float)), dtype=float)).copy()
        fin = np.isfinite(f)
        if fin.any():
            cur = np.where(fin, f, -np.inf)
            self.worst = cur if self.worst is None else np.maximum(self.worst, cur)
        if not fin.all():
            w = np.zeros_like(f) if self.worst is None else self.worst
            w = np.where(np.isfinite(w), w, 0.0)
            f[~fin] = w[~fin] + 1.0 + np.abs(w[~fin])
        return f


def _desc(o: Any, library: str, uses_x0: bool) -> dict[str, Any]:
    return {"name": o.name, "library": library, "version": _version(library),
            "settings": o.settings, "uses_x0": uses_x0,
            "supports_multi": bool(getattr(o, "supports_multi", False))}  # fmt: skip


class RandomSearch:
    """Uniform random search on the cube, until the budget is used (``x0`` is evaluated first)."""

    name = "random"
    stochastic = True
    supports_multi = True

    def __init__(self) -> None:
        """No settings."""
        self.settings: dict[str, Any] = {}

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Evaluate ``x0``, then uniform points, until :class:`BudgetExhausted`."""
        fun(x0)
        while True:
            fun(rng.uniform(size=dim))

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return {**_desc(self, "trajflow", True), "version": None}


class ScipyMinimize:
    """:func:`scipy.optimize.minimize` with bounds on the cube, from ``x0``.

    Args:
        method: ``"Nelder-Mead"``, ``"Powell"`` or ``"L-BFGS-B"`` (any bounded method works;
            finite-difference evaluations count against the budget).
        **options: Passed as ``options=`` to scipy unchanged.
    """

    stochastic = False

    def __init__(self, method: str = "Nelder-Mead", **options: Any) -> None:
        """Store the method and native options."""
        self.method = method
        self.name = method.lower()
        self.settings: dict[str, Any] = {"method": method, "options": dict(options)}

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Run scipy from ``x0``; return scipy's message."""
        so = _lib("scipy.optimize", "fit")
        opts = dict(self.settings["options"])
        res = so.minimize(fun, np.asarray(x0, float), method=self.method,
                          bounds=[(0.0, 1.0)] * dim, options=opts)  # fmt: skip
        return str(res.message)

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "scipy", True)


class DifferentialEvolution:
    """:func:`scipy.optimize.differential_evolution` on the cube.

    Args:
        **settings: Native keyword arguments (``popsize``, ``mutation``, ``strategy``, ...);
            defaults here: ``polish=False``, ``maxiter=100000`` (the budget stops it first),
            ``tol=0``.
    """

    name = "differential-evolution"
    stochastic = True

    def __init__(self, **settings: Any) -> None:
        """Store the native settings."""
        self.settings: dict[str, Any] = {"polish": False, "maxiter": 100000, "tol": 0.0,
                                         **settings}  # fmt: skip

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Run DE seeded from ``rng`` (``x0`` is not used: the population is initialised)."""
        so = _lib("scipy.optimize", "fit")
        seed = int(rng.integers(2**32 - 1))
        res = so.differential_evolution(fun, [(0.0, 1.0)] * dim, seed=seed, **self.settings)
        return str(res.message)

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "scipy", False)


class CMAES:
    """CMA-ES of the ``cma`` package (ask and tell), bounds ``[0, 1]``, from ``x0``.

    Args:
        sigma0: Initial step size on the cube (default 0.3).
        **options: Native ``cma`` options (``popsize``, ``tolfun``, ...), recorded.
    """

    name = "cma-es"
    stochastic = True

    def __init__(self, sigma0: float = 0.3, **options: Any) -> None:
        """Store the settings."""
        self.settings: dict[str, Any] = {"sigma0": float(sigma0), "options": dict(options)}

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Ask and tell until cma stops or the budget is used."""
        cma = _lib("cma")
        opts = {"bounds": [0.0, 1.0], "seed": _seed(rng), "verbose": -9,
                **self.settings["options"]}  # fmt: skip
        es = cma.CMAEvolutionStrategy(np.asarray(x0, float), self.settings["sigma0"], opts)
        f = _Finite(fun)
        while not es.stop():
            xs = es.ask()
            es.tell(xs, [float(f(x)[0]) for x in xs])
        return str(dict(es.stop()))

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "cma", True)


_PYMOO = {
    "ga": "pymoo.algorithms.soo.nonconvex.ga:GA",
    "de": "pymoo.algorithms.soo.nonconvex.de:DE",
    "pso": "pymoo.algorithms.soo.nonconvex.pso:PSO",
    "nsga2": "pymoo.algorithms.moo.nsga2:NSGA2",
    "nsga3": "pymoo.algorithms.moo.nsga3:NSGA3",
}


class Pymoo:
    """A pymoo algorithm on the cube (``x0`` not used: pymoo samples its population).

    Args:
        algorithm: ``"ga"``, ``"de"``, ``"pso"``, ``"nsga2"`` or ``"nsga3"``.
        n_partitions: Das–Dennis partitions of NSGA-III's reference directions (default 12).
        **settings: Native keyword arguments of the algorithm (``pop_size``, ...).

    Note: pymoo seeds numpy's global generator from the run's seed.
    """

    stochastic = True

    def __init__(self, algorithm: str = "ga", n_partitions: int = 12, **settings: Any) -> None:
        """Store the settings."""
        if algorithm not in _PYMOO:
            raise ValueError(f"algorithm must be one of {sorted(_PYMOO)}")
        self.algorithm = algorithm
        self.name = f"pymoo-{algorithm}"
        self.supports_multi = algorithm in ("nsga2", "nsga3")
        self.settings: dict[str, Any] = dict(settings)
        if algorithm == "nsga3":
            self.settings["n_partitions"] = int(n_partitions)

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Run ``pymoo.optimize.minimize`` until the budget is used."""
        core = _lib("pymoo.core.problem")
        mod, cls = _PYMOO[self.algorithm].split(":")
        algo_cls = getattr(_lib(mod), cls)
        f = _Finite(fun)
        n_obj = int(getattr(fun, "n_objectives", 1))
        kw = dict(self.settings)
        if self.algorithm == "nsga3":
            util = _lib("pymoo.util.ref_dirs")
            kw["ref_dirs"] = util.get_reference_directions(
                "das-dennis", n_obj, n_partitions=kw.pop("n_partitions")
            )
        if n_obj > 1 and not self.supports_multi:
            raise ValueError(f"{self.name} is single-objective")

        class P(core.ElementwiseProblem):  # type: ignore[misc,name-defined]
            def __init__(self) -> None:
                super().__init__(n_var=dim, n_obj=n_obj, xl=0.0, xu=1.0)

            def _evaluate(self, x: Any, out: dict[str, Any], *a: Any, **k: Any) -> None:
                out["F"] = f(x)

        opt = _lib("pymoo.optimize")
        res = opt.minimize(P(), algo_cls(**kw), ("n_gen", 10**9), seed=_seed(rng),
                           verbose=False)  # fmt: skip
        return f"pymoo stopped after {res.algorithm.n_gen} generations"

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "pymoo", False)


_OPTUNA = {"tpe": "TPESampler", "cmaes": "CmaEsSampler", "gp": "GPSampler"}


class Optuna:
    """An optuna sampler on the cube; the first trial is ``x0`` (``enqueue_x0=True``).

    Args:
        sampler: ``"tpe"``, ``"cmaes"`` or ``"gp"``.
        enqueue_x0: Evaluate the common start point first.
        **settings: Native keyword arguments of the sampler (``n_startup_trials``, ...).
    """

    stochastic = True

    def __init__(self, sampler: str = "tpe", enqueue_x0: bool = True, **settings: Any) -> None:
        """Store the settings."""
        if sampler not in _OPTUNA:
            raise ValueError(f"sampler must be one of {sorted(_OPTUNA)}")
        self.sampler, self.name = sampler, f"optuna-{sampler}"
        self.settings: dict[str, Any] = {"enqueue_x0": bool(enqueue_x0), **settings}

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Run ``study.optimize`` until the budget is used."""
        optuna = _lib("optuna")
        if self.sampler == "gp":
            _lib("torch")
        elif self.sampler == "cmaes":
            _lib("cmaes")
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        kw = {k: v for k, v in self.settings.items() if k != "enqueue_x0"}
        sampler = getattr(optuna.samplers, _OPTUNA[self.sampler])(seed=_seed(rng), **kw)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        if self.settings["enqueue_x0"]:
            study.enqueue_trial({f"u{i}": float(v) for i, v in enumerate(np.asarray(x0))})
        f = _Finite(fun)

        def objective(trial: Any) -> float:
            u = np.array([trial.suggest_float(f"u{i}", 0.0, 1.0) for i in range(dim)])
            return float(f(u)[0])

        study.optimize(objective, n_trials=10**9, gc_after_trial=False)
        return "optuna stopped"  # pragma: no cover - the budget stops it first

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "optuna", bool(self.settings["enqueue_x0"]))


class Nevergrad:
    """An optimizer of nevergrad's registry (ask and tell), initialised at ``x0``.

    Args:
        optimizer: Name in ``nevergrad.optimizers.registry`` (default ``"NGOpt"``).
        **settings: Native keyword arguments of the optimizer.

    The problem's budget (``fun.budget``) is passed as nevergrad's ``budget``.
    """

    stochastic = True

    def __init__(self, optimizer: str = "NGOpt", **settings: Any) -> None:
        """Store the settings."""
        self.name = "nevergrad"
        self.settings: dict[str, Any] = {"optimizer": optimizer, **settings}

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Ask and tell until the budget is used."""
        ng = _lib("nevergrad")
        param = ng.p.Array(init=np.clip(np.asarray(x0, float), 0, 1), lower=0.0, upper=1.0)
        param.random_state = np.random.RandomState(_seed(rng))
        kw = {k: v for k, v in self.settings.items() if k != "optimizer"}
        budget = int(getattr(fun, "budget", 1000))
        opt = ng.optimizers.registry[self.settings["optimizer"]](
            parametrization=param, budget=budget, **kw
        )
        f = _Finite(fun)
        while True:
            cand = opt.ask()
            opt.tell(cand, float(f(cand.value)[0]))

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "nevergrad", True)


class Mealpy:
    """A mealpy optimizer on the cube (``x0`` not used: mealpy samples its population).

    Args:
        algorithm: Class name in mealpy (default ``"OriginalGWO"``).
        pop_size: Population size (default 20).
        **settings: Native keyword arguments of the algorithm.
    """

    stochastic = True

    def __init__(self, algorithm: str = "OriginalGWO", pop_size: int = 20,
                 **settings: Any) -> None:  # fmt: skip
        """Store the settings."""
        self.name = "mealpy"
        self.settings: dict[str, Any] = {"algorithm": algorithm, "pop_size": int(pop_size),
                                         **settings}  # fmt: skip

    def minimize(self, fun: Fun, dim: int, x0: FloatArray, rng: np.random.Generator) -> str:
        """Solve until the budget is used."""
        mp = _lib("mealpy")
        f = _Finite(fun)
        problem = {"obj_func": lambda x: float(f(x)[0]),
                   "bounds": mp.FloatVar(lb=(0.0,) * dim, ub=(1.0,) * dim),
                   "minmax": "min", "log_to": None}  # fmt: skip
        kw = {k: v for k, v in self.settings.items() if k != "algorithm"}
        algos = mp.get_all_optimizers(verbose=False)
        name = self.settings["algorithm"]
        if name not in algos:
            raise ValueError(f"unknown mealpy optimizer {name!r}")
        model = algos[name](epoch=100000, **kw)
        model.solve(problem, seed=_seed(rng))
        return "mealpy stopped"  # pragma: no cover - the budget stops it first

    def describe(self) -> dict[str, Any]:
        """Name, settings and version."""
        return _desc(self, "mealpy", False)


def _validate_factory(f: Any) -> None:
    if not callable(f):
        raise TypeError("an optimizer entry must be a class or factory returning an optimizer")


#: Optimizer factories by name (case-insensitive); extend with ``OPTIMIZERS.register`` or the
#: entry-point group ``trajflow.optimizers`` (see :mod:`trajflow.registry`). A factory takes the
#: native settings as keyword arguments and returns an object with the :class:`Optimizer`
#: members.
OPTIMIZERS: Registry[Callable[..., Any]] = Registry("optimizer", "trajflow.optimizers",
                                                    _validate_factory)  # fmt: skip
for _name, _f in (
    ("random", RandomSearch),
    ("nelder-mead", lambda **o: ScipyMinimize("Nelder-Mead", **o)),
    ("powell", lambda **o: ScipyMinimize("Powell", **o)),
    ("l-bfgs-b", lambda **o: ScipyMinimize("L-BFGS-B", **o)),
    ("differential-evolution", DifferentialEvolution),
    ("cma-es", CMAES),
    *((f"pymoo-{a}", functools.partial(Pymoo, a)) for a in _PYMOO),
    *((f"optuna-{s}", functools.partial(Optuna, s)) for s in _OPTUNA),
    ("nevergrad", Nevergrad),
    ("mealpy", Mealpy),
):
    OPTIMIZERS._builtin(_name, cast(Callable[..., Any], _f))


def get_optimizer(name: str, **settings: Any) -> Any:
    """Optimizer by name (case-insensitive) with native ``settings``.

    Raises:
        KeyError: Unknown name.
        TypeError: The factory did not return an object with the :class:`Optimizer` members.
    """
    opt = OPTIMIZERS[name](**settings)
    missing = [m for m in ("name", "stochastic", "settings", "minimize") if not hasattr(opt, m)]
    if missing:
        raise TypeError(f"optimizer {name!r} lacks {missing}")
    return opt
