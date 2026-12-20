r"""Identifiability of calibrated parameters: local curvature and profile objectives.

**Local analysis** (:func:`identifiability`). At a parameter point (usually a calibrated optimum)
the objective's gradient and Hessian are taken by central differences in *scaled* coordinates
``u_i = (theta_i - lower_i) / (upper_i - lower_i)`` (the unit cube of :class:`~.problem.Problem`,
so parameters with different units are comparable), with step ``h`` (default 1e-3 of each
range). Reported:

* eigenvalues and eigenvectors of the scaled Hessian, and its condition number
  ``max |lambda| / min |lambda|``: a large number (or a non-positive eigenvalue) means that some
  combination of parameters barely changes the fit (sloppy or unidentifiable directions; the
  eigenvector of the smallest eigenvalue names it);
* the "correlation" matrix of the inverse Hessian (pseudo-inverse when singular): entries near
  ``+-1`` mean two parameters compensate each other;
* standard errors ``sqrt(diag(H_theta^{-1}))`` in physical units **only for** a negative
  log-likelihood objective (``metric = "nll"``), where the Hessian is the observed information;
  serially correlated errors make them too small, which the record says.

Every evaluation is uncounted (:meth:`~.problem.Problem.evaluate_params`); a stencil point
outside the model's bounds makes the row NaN and the parameter is listed in ``at_bound``.

**Profile objective** (:func:`profile`): for each value of one parameter on a grid the other free
parameters are re-calibrated (:func:`~.runner.calibrate`, same optimizer, budget and seeds at
every value), giving the best objective as a function of that parameter. A flat profile means
the data do not determine the parameter; :meth:`Profile.interval` gives the range within a
relative tolerance of the minimum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import CarFollowingModel
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.fitting.objectives import Objective, ObjectiveFunction
from trajflow.fitting.problem import Problem
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

_SE_NOTE = "observed information of the nll; too small under serially correlated errors"

__all__ = ["Identifiability", "Profile", "identifiability", "profile"]


@dataclass(frozen=True)
class Identifiability(Describable):
    """Local identifiability at a point (see the module docstring).

    Attributes:
        names: Free parameters, in order.
        params: Complete parameter set of the point.
        value: Objective at the point.
        gradient: Gradient in scaled coordinates.
        hessian: Hessian in scaled coordinates.
        widths: Range ``upper - lower`` of each free parameter (scale of the coordinates).
        eigenvalues: Of ``hessian``, ascending.
        eigenvectors: Columns matching ``eigenvalues``.
        condition_number: ``max |lambda| / min |lambda|`` (``inf`` if singular, NaN if any row
            is NaN).
        positive_definite: All eigenvalues ``> 0``.
        correlation: From the (pseudo-)inverse Hessian; NaN where a diagonal entry is ``<= 0``.
        std_errors: Physical-unit standard errors (``nll`` objectives only), else ``None``.
        at_bound: Parameters whose stencil left the model's bounds.
        settings: Step, objective description, notes.
    """

    names: tuple[str, ...]
    params: dict[str, float]
    value: float
    gradient: FloatArray
    hessian: FloatArray
    widths: FloatArray
    eigenvalues: FloatArray
    eigenvectors: FloatArray
    condition_number: float
    positive_definite: bool
    correlation: FloatArray
    std_errors: dict[str, float] | None
    at_bound: tuple[str, ...]
    settings: dict[str, Any] = field(default_factory=dict)

    def sloppiest(self) -> dict[str, float]:
        """Eigenvector of the smallest eigenvalue, by parameter name."""
        return {n: float(c) for n, c in zip(self.names, self.eigenvectors[:, 0], strict=True)}

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (JSON-serialisable, NaN kept as float)."""
        return {
            "names": list(self.names), "params": dict(self.params), "value": self.value,
            "gradient": self.gradient.tolist(), "hessian": self.hessian.tolist(),
            "widths": self.widths.tolist(), "eigenvalues": self.eigenvalues.tolist(),
            "eigenvectors": self.eigenvectors.tolist(),
            "condition_number": self.condition_number,
            "positive_definite": self.positive_definite,
            "correlation": self.correlation.tolist(), "std_errors": self.std_errors,
            "at_bound": list(self.at_bound), "settings": dict(self.settings),
        }  # fmt: skip


def identifiability(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    params: Mapping[str, float],
    objective: ObjectiveFunction | None = None,
    *,
    free: Sequence[str] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    step: float = 1e-3,
    scheme: str | None = None,
) -> Identifiability:
    """Gradient, Hessian, conditioning and correlations at ``params`` (see the module docstring).

    Args:
        model: Car-following model.
        episodes: Episodes of the objective (all on one time step).
        params: The point (free values taken from it, the rest are fixed there).
        objective: Default ``Objective()`` (pooled gap RMSE).
        free: Parameters to analyse (default all).
        bounds: Ranges that scale the coordinates (default the model's bounds).
        step: ``h`` in scaled coordinates (``0 < h < 0.1``).
        scheme: Update scheme.
    """
    if not 0 < step < 0.1:
        raise ValueError("step must be in (0, 0.1)")
    obj = objective if objective is not None else Objective()
    point = model.check(params)
    names = tuple(free) if free is not None else model.param_names()
    fixed = {k: v for k, v in point.items() if k not in names}
    prob = Problem(model, episodes, obj, 1, names, fixed, bounds, scheme)
    w = prob.upper - prob.lower
    x0 = np.array([point[n] for n in names])
    d = len(names)

    def f(delta: FloatArray) -> float:
        x = x0 + delta * w
        try:
            val = prob.evaluate_params({**fixed, **dict(zip(names, map(float, x), strict=True))})[0]
        except ValueError:
            return float("nan")
        return val if np.isfinite(val) else float("nan")

    f0 = f(np.zeros(d))
    e = np.eye(d) * step
    fp = np.array([f(e[i]) for i in range(d)])
    fm = np.array([f(-e[i]) for i in range(d)])
    grad = (fp - fm) / (2 * step)
    hess = np.empty((d, d))
    for i in range(d):
        hess[i, i] = (fp[i] - 2 * f0 + fm[i]) / step**2
        for j in range(i + 1, d):
            v = (f(e[i] + e[j]) - f(e[i] - e[j]) - f(-e[i] + e[j]) + f(-e[i] - e[j]))
            hess[i, j] = hess[j, i] = v / (4 * step**2)
    bad = ~np.isfinite(fp) | ~np.isfinite(fm)
    at_bound = tuple(n for n, b in zip(names, bad, strict=True) if b)
    if np.isfinite(hess).all():
        lam, vec = np.linalg.eigh(hess)
        amax, amin = np.abs(lam).max(), np.abs(lam).min()
        cond = float(amax / amin) if amin > 0 else float("inf")
        inv = np.linalg.pinv(hess)
        dg = np.diag(inv)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(np.outer(dg > 0, dg > 0), inv / np.sqrt(np.outer(dg, dg)), np.nan)
        pd = bool((lam > 0).all())
    else:
        lam, vec = np.full(d, np.nan), np.full((d, d), np.nan)
        cond, corr, pd, inv = float("nan"), np.full((d, d), np.nan), False, None
    se = None
    desc = obj.describe()
    if desc.get("metric") == "nll" and inv is not None and pd:
        var = np.diag(inv) * w * w  # back to physical units
        se = {n: float(np.sqrt(v)) for n, v in zip(names, var, strict=True)}
    settings = {"step": step, "coordinates": "scaled by the ranges (unit cube)",
                "objective": desc, "evaluations": "uncounted (evaluate_params)",
                "std_errors": _SE_NOTE if se is not None else "only for nll"}  # fmt: skip
    return Identifiability(names, point, float(f0), grad, hess, w, lam, vec, cond, pd, corr, se,
                           at_bound, settings)  # fmt: skip


@dataclass(frozen=True)
class Profile(Describable):
    """Profile objective of one parameter (see :func:`profile`).

    Attributes:
        name: Profiled parameter.
        values: Grid of its values.
        objective: Best objective at each value.
        best_params: Best complete parameter set at each value.
        n_evals: Evaluations used at each value (all seeds).
        settings: Optimizer, budget, seeds, free parameters, objective.
    """

    name: str
    values: FloatArray
    objective: FloatArray
    best_params: list[dict[str, float]]
    n_evals: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def argmin(self) -> float:
        """Grid value with the smallest objective."""
        return float(self.values[int(np.nanargmin(self.objective))])

    def interval(self, rel: float = 0.05) -> tuple[float, float]:
        """Smallest and largest grid value with ``objective <= (1 + rel) * min`` (``rel >= 0``).

        For a negative minimum (likelihood objectives) use the absolute form ``min + |min| rel``.
        """
        if rel < 0:
            raise ValueError("rel must be >= 0")
        lo = float(np.nanmin(self.objective))
        ok = self.objective <= lo + abs(lo) * rel
        return float(self.values[ok].min()), float(self.values[ok].max())


def profile(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    name: str,
    values: Sequence[float],
    objective: ObjectiveFunction | None = None,
    *,
    optimizer: Any = "nelder-mead",
    budget: int = 200,
    seeds: Sequence[int] = (0,),
    free: Sequence[str] | None = None,
    fixed: Mapping[str, float] | None = None,
    scheme: str | None = None,
    init: str = "defaults",
) -> Profile:
    """Profile objective of ``name`` over ``values`` (see the module docstring).

    ``free`` are the other parameters re-calibrated at each value (default: all others);
    ``fixed`` holds further parameters fixed.
    """
    from trajflow.fitting.runner import calibrate

    if name not in model.param_names():
        raise ValueError(f"{name!r} is not a parameter of {model.name}")
    grid = np.asarray(values, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("values must be a 1-D grid of >= 2 values")
    others = [n for n in (free if free is not None else model.param_names())
              if n != name and n not in (fixed or {})]  # fmt: skip
    if not others:
        raise ValueError("no parameter left to re-calibrate")
    obj = objective if objective is not None else Objective()
    best, ne, rows = [], [], []
    for val in grid:
        res = calibrate(model, episodes, obj, optimizer, budget, seeds, others,
                        {**dict(fixed or {}), name: float(val)}, None, scheme, init)  # fmt: skip
        b = res.best
        best.append(b.best_value)
        ne.append(sum(r.n_evals for r in res.runs))
        rows.append(dict(b.best_params))
    settings = {"optimizer": res.config["optimizer"], "budget": int(budget),
                "seeds": [int(s) for s in seeds], "free": others, "fixed": dict(fixed or {}),
                "objective": obj.describe(), "init": init}  # fmt: skip
    return Profile(name, grid, np.array(best, dtype=float), rows, np.array(ne, dtype=float),
                   settings)  # fmt: skip
