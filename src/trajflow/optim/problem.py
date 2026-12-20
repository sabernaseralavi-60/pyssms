r"""An optimisation problem on the unit cube with an evaluation budget.

:class:`Problem` is the function an optimizer minimises: it decodes a point ``u`` of the cube
with its :class:`~.space.SearchSpace`, checks the constraints, calls the objective and records
the result. The counting policy is the same as in :mod:`trajflow.fitting` (MAP 10.2):

* **every call counts** as one evaluation (invalid, infeasible and repeated points included),
  unless ``cache=True``: then a point whose decoded parameters equal an earlier point's returns
  the stored value and is counted in ``n_cache_hits``, not in ``n_evals``;
* a point outside the cube is clipped to it (and still counts);
* constraints ``g(params) <= 0`` are checked first; an infeasible point is not passed to the
  objective, counts, and gets the invalid value; its total violation is recorded;
* an evaluation is **invalid** when the objective raises ``ValueError``, ``FloatingPointError``
  or ``ArithmeticError``, or returns a non-finite value; ``invalid="inf"`` (default) returns
  ``inf``, ``invalid="penalty"`` returns ``penalty`` (plus the violation for infeasible points),
  ``invalid="raise"`` re-raises;
* the call that would exceed ``budget`` raises :class:`BudgetExhausted`;
* the best point (single objective) or the non-dominated set (several objectives) is kept by
  the problem, never taken from the optimizer.

A stochastic objective (``stochastic=True``) is called as ``fun(params, rng)``; evaluation ``i``
gets ``numpy.random.default_rng(SeedSequence(seed, spawn_key=(i,)))``, so values do not depend on
the order or the thread in which points are evaluated (:meth:`Problem.batch`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike

from trajflow.geometry import FloatArray
from trajflow.optim.space import SearchSpace

__all__ = ["INVALID_POLICIES", "BudgetExhausted", "Problem", "pareto_mask"]

INVALID_POLICIES = ("inf", "penalty", "raise")


class BudgetExhausted(Exception):
    """Raised by a problem when a call would exceed its evaluation budget."""


def pareto_mask(values: ArrayLike) -> npt.NDArray[np.bool_]:
    """Rows of ``values`` (``n x m``, minimised) not dominated by any other row.

    Duplicated rows are all kept. Rows with a non-finite entry are never in the set.
    """
    f = np.atleast_2d(np.asarray(values, dtype=float))
    ok = np.all(np.isfinite(f), axis=1)
    mask = np.zeros(f.shape[0], dtype=bool)
    rows = np.flatnonzero(ok)
    if rows.size == 0:
        return mask
    g = f[rows]
    if g.shape[1] == 2:
        order = np.lexsort((g[:, 1], g[:, 0]))
        best, i, n = np.inf, 0, order.size
        while i < n:
            j = i
            while j < n and g[order[j], 0] == g[order[i], 0]:
                j += 1
            grp = order[i:j]
            gmin = g[grp[0], 1]
            mask[rows[grp]] = (g[grp, 1] == gmin) & (best > gmin)
            best = min(best, gmin)
            i = j
        return mask
    for k in range(g.shape[0]):
        dom = np.all(g <= g[k], axis=1) & np.any(g < g[k], axis=1)
        mask[rows[k]] = not dom.any()
    return mask


def _key(params: dict[str, Any]) -> str:
    return repr(sorted(params.items()))


class Problem:
    """Objective on a search space, called on points of the unit cube.

    Args:
        fun: ``fun(params) -> float`` (one objective) or a sequence of ``n_objectives``
            floats; ``fun(params, rng)`` when ``stochastic``.
        space: Search space.
        budget: Maximum number of counted evaluations (``>= 1``).
        n_objectives: Number of objectives (all minimised).
        constraints: Callables ``g(params) -> float``, feasible when ``<= 0``.
        invalid: ``"inf"``, ``"penalty"`` or ``"raise"`` (see the module docstring).
        penalty: Value of invalid evaluations with ``invalid="penalty"``.
        cache: Serve exact repeats from a cache (not counted).
        stochastic: Pass a per-evaluation generator to ``fun``.
        seed: Seed of the per-evaluation generators.
    """

    def __init__(
        self,
        fun: Callable[..., Any],
        space: SearchSpace,
        budget: int,
        n_objectives: int = 1,
        constraints: Sequence[Callable[[dict[str, Any]], float]] = (),
        invalid: str = "inf",
        penalty: float | None = None,
        cache: bool = False,
        stochastic: bool = False,
        seed: int = 0,
    ) -> None:
        """Check the settings."""
        if int(budget) < 1:
            raise ValueError("budget must be >= 1")
        if int(n_objectives) < 1:
            raise ValueError("n_objectives must be >= 1")
        if invalid not in INVALID_POLICIES:
            raise ValueError(f"invalid must be one of {INVALID_POLICIES}")
        if invalid == "penalty" and (penalty is None or not np.isfinite(penalty)):
            raise ValueError("invalid='penalty' needs a finite penalty")
        self.fun, self.space, self.budget = fun, space, int(budget)
        self.n_objectives, self.constraints = int(n_objectives), tuple(constraints)
        self.invalid, self.penalty = invalid, penalty
        self.cache, self.stochastic, self.seed = bool(cache), bool(stochastic), int(seed)
        self.n_evals = self.n_invalid = self.n_infeasible = self.n_cache_hits = 0
        self.U: list[FloatArray] = []
        self.params: list[dict[str, Any]] = []
        self.F: list[FloatArray] = []
        self.violation: list[float] = []
        self.valid: list[bool] = []
        self._memo: dict[str, FloatArray] = {}
        self.best_value = float("inf")
        self.best_u: FloatArray | None = None
        self.best_params: dict[str, Any] | None = None

    @property
    def dim(self) -> int:
        """Number of cube coordinates."""
        return self.space.dim

    @property
    def remaining(self) -> int:
        """Evaluations left in the budget."""
        return self.budget - self.n_evals

    def _bad(self, viol: float) -> FloatArray:
        if self.invalid == "penalty":
            return np.full(self.n_objectives, float(self.penalty) + viol)  # type: ignore[arg-type]
        return np.full(self.n_objectives, np.inf)

    def _compute(self, i: int, params: dict[str, Any]) -> tuple[FloatArray, float, bool]:
        viol = float(sum(max(float(g(params)), 0.0) for g in self.constraints))
        if viol > 0:
            return self._bad(viol), viol, False
        try:
            if self.stochastic:
                ss = np.random.SeedSequence(self.seed, spawn_key=(i,))
                raw = self.fun(params, np.random.default_rng(ss))
            else:
                raw = self.fun(params)
            f = np.asarray(raw, dtype=float).reshape(-1)
        except (ValueError, FloatingPointError, ArithmeticError):
            if self.invalid == "raise":
                raise
            return self._bad(0.0), 0.0, False
        if f.size != self.n_objectives:
            raise ValueError(f"the objective returned {f.size} values, expected "
                             f"{self.n_objectives}")  # fmt: skip
        if not np.all(np.isfinite(f)):
            if self.invalid == "raise":
                raise ValueError(f"non-finite objective value {f} at {params}")
            return self._bad(0.0), 0.0, False
        return f, 0.0, True

    def _record(self, uu: FloatArray, params: dict[str, Any], f: FloatArray, viol: float,
                ok: bool) -> None:  # fmt: skip
        self.U.append(uu)
        self.params.append(params)
        self.F.append(f)
        self.violation.append(viol)
        self.valid.append(ok)
        if viol > 0:
            self.n_infeasible += 1
        elif not ok:
            self.n_invalid += 1
        if self.cache:
            self._memo[_key(params)] = f
        if self.n_objectives == 1 and ok and f[0] < self.best_value:
            self.best_value, self.best_u, self.best_params = float(f[0]), uu.copy(), params

    def _out(self, f: FloatArray) -> Any:
        return float(f[0]) if self.n_objectives == 1 else f.copy()

    def __call__(self, u: ArrayLike) -> Any:
        """One evaluation at ``u``: a float (one objective) or an array."""
        uu = np.clip(np.asarray(u, dtype=float).reshape(-1), 0.0, 1.0)
        params = self.space.decode(uu)
        if self.cache and _key(params) in self._memo:
            self.n_cache_hits += 1
            return self._out(self._memo[_key(params)])
        if self.n_evals >= self.budget:
            raise BudgetExhausted(f"budget of {self.budget} evaluations used")
        i = self.n_evals
        self.n_evals += 1
        f, viol, ok = self._compute(i, params)
        self._record(uu, params, f, viol, ok)
        return self._out(f)

    def batch(self, U: ArrayLike, n_jobs: int = 1) -> list[Any]:
        """Evaluate the rows of ``U``, in parallel threads when ``n_jobs > 1``.

        Points are counted in row order; when the budget does not cover all rows, the covered
        ones are evaluated and recorded, then :class:`BudgetExhausted` is raised. ``fun`` must
        be thread-safe for ``n_jobs > 1``. Cached repeats are served in order as by ``__call__``.
        """
        rows = np.clip(np.atleast_2d(np.asarray(U, dtype=float)), 0.0, 1.0)
        if n_jobs <= 1 or self.cache:
            return [self(r) for r in rows]
        k = min(len(rows), self.remaining)
        start = self.n_evals
        plist = [self.space.decode(r) for r in rows[:k]]
        with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
            res = list(
                ex.map(
                    lambda a: self._compute(*a), zip(range(start, start + k), plist, strict=True)
                )
            )
        out = []
        for r, p, (f, viol, ok) in zip(rows[:k], plist, res, strict=True):
            self.n_evals += 1
            self._record(r.copy(), p, f, viol, ok)
            out.append(self._out(f))
        if k < len(rows):
            raise BudgetExhausted(f"budget of {self.budget} evaluations used")
        return out

    @property
    def values(self) -> FloatArray:
        """Objective values of the counted evaluations (``n_evals x n_objectives``)."""
        return np.array(self.F, dtype=float).reshape(-1, self.n_objectives)

    @property
    def trace(self) -> FloatArray:
        """Best value so far after each evaluation (one objective only)."""
        if self.n_objectives != 1:
            raise ValueError("trace is defined for one objective; use front()")
        v = self.values[:, 0].copy()
        v[~np.array(self.valid, dtype=bool)] = np.inf
        out: FloatArray = np.minimum.accumulate(v) if v.size else v
        return out

    def front(self) -> tuple[FloatArray, list[dict[str, Any]]]:
        """Non-dominated valid values and their parameters."""
        if not self.F:
            return np.empty((0, self.n_objectives)), []
        f = self.values.copy()
        f[~np.array(self.valid, dtype=bool)] = np.inf
        m = pareto_mask(f)
        return f[m], [p for p, k in zip(self.params, m, strict=True) if k]
