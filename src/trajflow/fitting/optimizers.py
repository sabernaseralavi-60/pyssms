r"""Optimizer adapters (moved to :mod:`trajflow.optim.adapters`; this module re-exports them).

The registry :data:`OPTIMIZERS` is the same object as :data:`trajflow.optim.OPTIMIZERS`, so every
optimizer registered there (cma, pymoo, optuna, nevergrad, mealpy, plugins) works in
:func:`~trajflow.fitting.calibrate` by name. scipy adapters need the extra ``fit``.
"""

from trajflow.optim.adapters import (
    OPTIMIZERS,
    DifferentialEvolution,
    Optimizer,
    RandomSearch,
    ScipyMinimize,
    get_optimizer,
)

__all__ = [
    "OPTIMIZERS",
    "DifferentialEvolution",
    "Optimizer",
    "RandomSearch",
    "ScipyMinimize",
    "get_optimizer",
]
