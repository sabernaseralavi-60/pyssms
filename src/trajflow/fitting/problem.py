r"""A calibration problem on the unit cube, with an objective-evaluation budget.

:class:`Problem` is the function an optimizer minimises. It maps a point ``u`` of the unit cube
``[0, 1]^d`` to the free parameters (``lower + u (upper - lower)``, so every optimizer sees the
same scaled search space), fills in the fixed parameters, simulates every episode and returns the
objective.

Counting policy (fair comparison of optimizers, MAP 10.2):

* **every call counts** as one evaluation: invalid, repeated and finite-difference points
  included; nothing is cached;
* a point outside the cube is clipped to it before evaluation (and still counts);
* an evaluation is **invalid** when the model rejects the parameters or the objective is not
  finite; it returns ``inf`` and is counted in ``n_invalid``;
* once ``budget`` evaluations have been made, the next call raises :class:`BudgetExhausted`, which
  the runner treats as the termination reason ``"budget"``;
* the best point is tracked by the problem itself, so the result never depends on what an
  optimizer chooses to return.

All episodes must share one time step (:func:`~trajflow.behavior.car_following.grid_step`): the
step is the simulation step and pooled objectives count samples, so a 25 Hz episode would weigh
2.5 times a 10 Hz one of the same duration. Put episodes from data sets with different rates on
one grid first (:func:`~trajflow.behavior.car_following.common_grid`).

Calibration approaches (``approach``, :data:`APPROACHES`; Treiber and Kesting, ch. 17):

* ``"global"`` (default): each follower simulated over its whole episode against its observed
  leader (errors accumulate; gap objectives);
* ``"local"``: one-step predictions from the observed state (:mod:`.local`; speed or
  acceleration objectives; acceleration models and maps with ``next_speed``);
* ``"platoon"``: ``episodes`` are :class:`~.platoon.PlatoonData`; the followers of each platoon
  are simulated in a closed loop behind its observed leader with one parameter set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import CarFollowingModel
from trajflow.behavior.car_following.compare import compare, simulate_episodes
from trajflow.behavior.car_following.episodes import EpisodeData, grid_step
from trajflow.fitting.objectives import ObjectiveFunction
from trajflow.geometry import FloatArray
from trajflow.optim.functions import ProblemSpec
from trajflow.optim.problem import BudgetExhausted
from trajflow.optim.space import Real, SearchSpace

__all__ = ["APPROACHES", "BudgetExhausted", "Problem", "calibration_problem", "comparisons",
           "data_step"]

#: Calibration approaches (see the module docstring).
APPROACHES = ("global", "local", "platoon")


def data_step(data: Sequence[Any], approach: str = "global") -> float:
    """The one time step of ``data`` (episodes, or platoons for ``"platoon"``).

    Raises:
        ValueError: Unknown approach, wrong data type, no data or several time steps.
    """
    from trajflow.fitting.platoon import PlatoonData

    if approach not in APPROACHES:
        raise ValueError(f"approach must be one of {APPROACHES}")
    if approach != "platoon":
        if any(isinstance(d, PlatoonData) for d in data):
            raise ValueError("platoon data need approach='platoon'")
        return grid_step(data)
    if not data or not all(isinstance(d, PlatoonData) for d in data):
        raise ValueError("approach 'platoon' needs a non-empty sequence of PlatoonData")
    steps = sorted({round(float(d.dt), 9) for d in data})
    if len(steps) != 1:
        raise ValueError(f"platoons have different time steps {steps}; resample them first")
    return float(data[0].dt)


def comparisons(model: CarFollowingModel, data: Sequence[Any], params: Mapping[str, float],
                scheme: str | None = None, approach: str = "global") -> list[Any]:  # fmt: skip
    """Comparisons of ``params`` on ``data`` under ``approach`` (see the module docstring)."""
    if approach == "local":
        from trajflow.fitting.local import one_step

        return [one_step(model, e, params) for e in data]
    if approach == "platoon":
        from trajflow.fitting.platoon import platoon_comparisons

        return [c for d in data for c in platoon_comparisons(model, d, params, scheme)]
    sims = simulate_episodes(model, data, params, scheme)
    return [compare(e, s) for e, s in zip(data, sims, strict=True)]


class Problem:
    """Objective of one model on fixed episodes, as a function of the unit cube.

    Args:
        model: Car-following model.
        episodes: Observed episodes the objective is computed on, all on one time step.
        objective: :class:`~.objectives.Objective`, :class:`~.objectives.Composite` or any
            :class:`~.objectives.ObjectiveFunction`.
        budget: Maximum number of evaluations (``>= 1``).
        free: Names of the parameters to calibrate (default: all, in schema order).
        fixed: Values of parameters held fixed (others not free take their defaults).
        bounds: Search bounds of free parameters, ``{name: (lower, upper)}``; must lie inside the
            model's bounds (default: the model's bounds).
        scheme: Update scheme (``None``: the model's default).
        approach: ``"global"`` (default), ``"local"`` or ``"platoon"`` (module docstring).
    """

    def __init__(
        self,
        model: CarFollowingModel,
        episodes: Sequence[EpisodeData],
        objective: ObjectiveFunction,
        budget: int,
        free: Sequence[str] | None = None,
        fixed: Mapping[str, float] | None = None,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        scheme: str | None = None,
        approach: str = "global",
    ) -> None:
        """Check the settings (see the class docstring)."""
        self.dt = data_step(episodes, approach)  # one step for all data (module docstring)
        if approach == "local":
            from trajflow.fitting.local import supports_local

            if not supports_local(model):
                raise ValueError(f"{model.name} supports no local calibration (no acceleration "
                                 "form or next_speed map)")  # fmt: skip
        self.approach = approach
        if int(budget) < 1:
            raise ValueError("budget must be >= 1")
        names = tuple(free) if free is not None else model.param_names()
        unknown = sorted(set(names) - set(model.param_names()))
        if unknown or not names or len(set(names)) != len(names):
            raise ValueError(f"free must be distinct parameter names of {model.name}; {unknown}")
        fixed = dict(fixed or {})
        both = sorted(set(names) & set(fixed))
        if both:
            raise ValueError(f"parameters both free and fixed: {both}")
        self.fixed = {k: v for k, v in model.check(fixed).items() if k not in names}
        mb = model.bounds()
        user = dict(bounds or {})
        extra = sorted(set(user) - set(names))
        if extra:
            raise ValueError(f"bounds given for parameters that are not free: {extra}")
        lo, hi = [], []
        for n in names:
            lb, ub = (float(b) for b in user.get(n, mb[n]))
            if not (mb[n][0] <= lb < ub <= mb[n][1]):
                raise ValueError(f"bounds of {n} must satisfy {mb[n][0]} <= lower < upper <= "
                                 f"{mb[n][1]}")  # fmt: skip
            lo.append(lb)
            hi.append(ub)
        self.model, self.episodes, self.objective = model, list(episodes), objective
        self.budget, self.names, self.scheme = int(budget), names, scheme
        self.lower, self.upper = np.array(lo), np.array(hi)
        self.n_evals = self.n_invalid = 0
        self.values: list[float] = []
        self.best_value = float("inf")
        self.best_u: FloatArray | None = None
        self.best_collided = 0

    @property
    def dim(self) -> int:
        """Number of free parameters."""
        return len(self.names)

    @property
    def space(self) -> SearchSpace:
        """The search space as :class:`~trajflow.optim.SearchSpace` (linear real dimensions)."""
        units = {p.name: p.unit for p in self.model.params}
        dflt = self.model.defaults()
        return SearchSpace([Real(n, lo, hi, unit=units.get(n, ""),
                                 default=min(max(dflt[n], lo), hi))
                            for n, lo, hi in zip(self.names, self.lower, self.upper,
                                                 strict=True)])  # fmt: skip

    def to_params(self, u: ArrayLike) -> dict[str, float]:
        """Complete parameter set of the point ``u`` (clipped to the cube)."""
        uu = np.clip(np.asarray(u, dtype=float).reshape(-1), 0.0, 1.0)
        if uu.size != self.dim:
            raise ValueError(f"expected {self.dim} coordinates, got {uu.size}")
        x = self.lower + uu * (self.upper - self.lower)
        free = {n: float(v) for n, v in zip(self.names, x, strict=True)}
        return {**self.fixed, **free}

    def to_unit(self, params: Mapping[str, float]) -> FloatArray:
        """Point of the cube for the free values in ``params`` (clipped to the bounds)."""
        x = np.array([float(params[n]) for n in self.names])
        out: FloatArray = np.clip((x - self.lower) / (self.upper - self.lower), 0.0, 1.0)
        return out

    def evaluate_params(self, params: Mapping[str, float]) -> tuple[float, int]:
        """Objective and number of collided episodes, outside the budget (not counted)."""
        comps = comparisons(self.model, self.episodes, params, self.scheme, self.approach)
        return float(self.objective(comps)), sum(c.collided for c in comps)

    def __call__(self, u: ArrayLike) -> float:
        """One counted evaluation at ``u`` (see the module docstring)."""
        if self.n_evals >= self.budget:
            raise BudgetExhausted(f"budget of {self.budget} evaluations used")
        self.n_evals += 1
        uu = np.clip(np.asarray(u, dtype=float).reshape(-1), 0.0, 1.0)
        try:
            val, hit = self.evaluate_params(self.to_params(uu))
        except ValueError:
            val, hit = float("inf"), 0
        if not np.isfinite(val):
            val = float("inf")
            self.n_invalid += 1
        self.values.append(val)
        if val < self.best_value:
            self.best_value, self.best_u, self.best_collided = val, uu.copy(), hit
        return val

    @property
    def trace(self) -> FloatArray:
        """Best value so far after each evaluation (the convergence history)."""
        out: FloatArray = np.minimum.accumulate(np.array(self.values, dtype=float))
        return out


def calibration_problem(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    objective: ObjectiveFunction,
    free: Sequence[str] | None = None,
    fixed: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    scheme: str | None = None,
    name: str | None = None,
    log: Sequence[str] = (),
    approach: str = "global",
) -> ProblemSpec:
    """The calibration objective as a :class:`~trajflow.optim.ProblemSpec`.

    For :func:`trajflow.optim.optimize`, :func:`~trajflow.optim.compare_optimizers` and
    :func:`~trajflow.optim.benchmark` (for instance a fair benchmark of optimizers on real
    episodes). The objective takes the free parameters, completes them with ``fixed`` and the
    defaults, simulates every episode and returns the objective; a parameter set the model
    rejects raises ``ValueError`` (an invalid evaluation). ``log`` names free parameters searched
    on a log scale. Same checks as :class:`Problem` (``approach`` as there).
    """
    p = Problem(model, episodes, objective, 1, free, fixed, bounds, scheme, approach)
    units = {q.name: q.unit for q in model.params}
    dflt = model.defaults()
    space = SearchSpace([Real(n, lo, hi, n in set(log), units.get(n, ""),
                              min(max(dflt[n], lo), hi))
                         for n, lo, hi in zip(p.names, p.lower, p.upper, strict=True)])  # fmt: skip

    def fun(params: Mapping[str, float]) -> float:
        return p.evaluate_params({**p.fixed, **dict(params)})[0]

    return ProblemSpec(name or f"{model.name} calibration", fun, space,
                       description=f"{objective.describe()}; {len(p.episodes)} episodes; "
                                   f"approach {approach}")
