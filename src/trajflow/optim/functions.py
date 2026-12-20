r"""Test problems with known optima (registry :data:`TEST_PROBLEMS`).

A :class:`ProblemSpec` bundles an objective with its search space and, where known, the
optimal value ``f_opt`` or the Pareto front. Built in (``dim`` coordinates):

* single objective, minimum 0 unless stated: ``sphere`` ``[-5, 5]``, ``rosenbrock``
  ``[-5, 10]``, ``rastrigin`` ``[-5.12, 5.12]``, ``ackley`` ``[-32.768, 32.768]``, ``griewank``
  ``[-600, 600]``, ``styblinski-tang`` ``[-5, 5]`` (minimum ``-39.16616570377142 dim`` at
  ``x_i = -2.903534``);
* constrained: ``sphere-halfspace``, ``sum x_i^2`` on ``[0, 1]^dim`` with ``sum x_i >= 1``
  (minimum ``1/dim`` at ``x_i = 1/dim``);
* two objectives on ``[0, 1]^dim`` (``dim >= 2``): ``zdt1`` (front ``f2 = 1 - sqrt(f1)``),
  ``zdt2`` (``1 - f1^2``), ``zdt3`` (non-dominated part of ``1 - sqrt(f1) - f1 sin(10 pi f1)``).

The formulas are the standard definitions (Zitzler, Deb and Thiele 2000 for ZDT).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trajflow.geometry import FloatArray
from trajflow.optim.problem import pareto_mask
from trajflow.optim.space import Real, SearchSpace
from trajflow.registry import Registry

__all__ = ["TEST_PROBLEMS", "ProblemSpec", "get_test_problem"]


@dataclass(frozen=True)
class ProblemSpec:
    """An objective with its search space and known solution.

    Attributes:
        name: Problem name.
        fun: ``fun(params) -> float`` or a sequence of floats (``fun(params, rng)`` when
            ``stochastic``).
        space: Search space.
        n_objectives: Number of objectives.
        f_opt: Known optimal value (single objective) or ``None``.
        front: ``front(n) -> (k x m)`` points of the true Pareto front, or ``None``.
        constraints: Constraints ``g(params) <= 0``.
        stochastic: ``fun`` takes a generator.
        description: Free text (formula, source).
    """

    name: str
    fun: Callable[..., Any]
    space: SearchSpace
    n_objectives: int = 1
    f_opt: float | None = None
    front: Callable[[int], FloatArray] | None = field(default=None, repr=False)
    constraints: Sequence[Callable[[dict[str, Any]], float]] = ()
    stochastic: bool = False
    description: str = ""

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {"name": self.name, "n_objectives": self.n_objectives, "f_opt": self.f_opt,
                "n_constraints": len(self.constraints), "stochastic": self.stochastic,
                "space": self.space.describe(), "description": self.description}  # fmt: skip


def _vec(params: dict[str, Any], d: int) -> FloatArray:
    return np.array([params[f"x{i}"] for i in range(d)], dtype=float)


def _box(d: int, lo: float, hi: float) -> SearchSpace:
    return SearchSpace([Real(f"x{i}", lo, hi) for i in range(d)])


def _single(name: str, lo: float, hi: float, f: Callable[[FloatArray], float],
            f_opt: Callable[[int], float], text: str) -> Callable[..., ProblemSpec]:  # fmt: skip
    def make(dim: int = 2) -> ProblemSpec:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        return ProblemSpec(name, lambda p: f(_vec(p, dim)), _box(dim, lo, hi), 1, f_opt(dim),
                           description=text)  # fmt: skip

    return make


def _rastrigin(x: FloatArray) -> float:
    return float(10 * x.size + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def _ackley(x: FloatArray) -> float:
    n = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)  # fmt: skip


def _griewank(x: FloatArray) -> float:
    i = np.arange(1, x.size + 1)
    return float(1 + np.sum(x**2) / 4000 - np.prod(np.cos(x / np.sqrt(i))))


def _zdt(kind: int) -> Callable[..., ProblemSpec]:
    def make(dim: int = 2) -> ProblemSpec:
        if dim < 2:
            raise ValueError("ZDT problems need dim >= 2")

        def fun(p: dict[str, Any]) -> FloatArray:
            x = _vec(p, dim)
            f1 = x[0]
            g = 1 + 9 * np.sum(x[1:]) / (dim - 1)
            h = {1: 1 - np.sqrt(f1 / g), 2: 1 - (f1 / g) ** 2,
                 3: 1 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1)}[kind]  # fmt: skip
            return np.array([f1, g * h])

        def front(n: int = 200) -> FloatArray:
            if kind == 3:
                f1 = np.linspace(0, 1, 50 * n)
                pts = np.c_[f1, 1 - np.sqrt(f1) - f1 * np.sin(10 * np.pi * f1)]
                pts = pts[pareto_mask(pts)]
                out: FloatArray = pts[np.linspace(0, len(pts) - 1, min(n, len(pts))).astype(int)]
                return out
            f1 = np.linspace(0, 1, n)
            res: FloatArray = np.c_[f1, 1 - np.sqrt(f1) if kind == 1 else 1 - f1**2]
            return res

        return ProblemSpec(f"zdt{kind}", fun, _box(dim, 0.0, 1.0), 2, None, front,
                           description=f"ZDT{kind} (Zitzler, Deb and Thiele 2000)")  # fmt: skip

    return make


def _halfspace(dim: int = 2) -> ProblemSpec:
    if dim < 1:
        raise ValueError("dim must be >= 1")
    return ProblemSpec("sphere-halfspace", lambda p: float(np.sum(_vec(p, dim) ** 2)),
                       _box(dim, 0.0, 1.0), 1, 1.0 / dim,
                       constraints=(lambda p: 1.0 - float(np.sum(_vec(p, dim))),),
                       description="sum x^2 subject to sum x >= 1")  # fmt: skip


def _validate(f: Any) -> None:
    if not callable(f):
        raise TypeError("a test problem entry must be a factory returning a ProblemSpec")


#: Test-problem factories ``factory(dim=...) -> ProblemSpec``; entry points
#: ``trajflow.test_problems``.
TEST_PROBLEMS: Registry[Callable[..., ProblemSpec]] = Registry(
    "test problem", "trajflow.test_problems", _validate
)
for _n, _fac in (
    ("sphere", _single("sphere", -5, 5, lambda x: float(np.sum(x**2)), lambda d: 0.0, "sum x^2")),
    (
        "rosenbrock",
        _single(
            "rosenbrock",
            -5,
            10,
            lambda x: float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)),
            lambda d: 0.0,
            "sum 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2",
        ),
    ),
    (
        "rastrigin",
        _single(
            "rastrigin", -5.12, 5.12, _rastrigin, lambda d: 0.0, "10 d + sum x^2 - 10 cos(2 pi x)"
        ),
    ),
    ("ackley", _single("ackley", -32.768, 32.768, _ackley, lambda d: 0.0, "Ackley (a=20, b=0.2)")),
    ("griewank", _single("griewank", -600, 600, _griewank, lambda d: 0.0, "Griewank")),
    (
        "styblinski-tang",
        _single(
            "styblinski-tang",
            -5,
            5,
            lambda x: float(0.5 * np.sum(x**4 - 16 * x**2 + 5 * x)),
            lambda d: -39.16616570377142 * d,
            "0.5 sum x^4 - 16 x^2 + 5 x",
        ),
    ),
    ("sphere-halfspace", _halfspace),
    ("zdt1", _zdt(1)),
    ("zdt2", _zdt(2)),
    ("zdt3", _zdt(3)),
):
    TEST_PROBLEMS._builtin(_n, _fac)


def get_test_problem(name: str, dim: int = 2) -> ProblemSpec:
    """Test problem by name with ``dim`` coordinates."""
    spec = TEST_PROBLEMS[name](dim=dim)
    if not isinstance(spec, ProblemSpec):
        raise TypeError(f"test problem {name!r} did not return a ProblemSpec")
    return spec
