r"""Goodness-of-fit objectives for car-following calibration, with exact formulas.

An objective maps the :class:`~trajflow.behavior.car_following.Comparison` of every episode to one
number to be minimised. For one measure ``m`` (``gap``, ``speed`` or ``acceleration``), with
``e = simulated - observed`` and ``o`` the observed values at the *valid* samples (both values
finite; missing samples are excluded, never filled):

* ``rmse``: :math:`\sqrt{\sum e^2 / n}` (unit of ``m``);
* ``nrmse``: :math:`\sqrt{\sum e^2 / \sum o^2}` (dimensionless; the normalised RMSE used by
  Ossen and Hoogendoorn, 2008, and Punzo and Montanino, 2016);
* ``mae``: :math:`\sum |e| / n` (unit of ``m``);
* ``rmspe``: :math:`\sqrt{\sum (e/d)^2 / n}` and ``mape``: :math:`\sum |e/d| / n`, relative
  errors with ``d = max(|o|, rel_floor)`` (dimensionless; the floor, default 0.1 in the unit of
  ``m``, keeps samples near zero, for instance standing vehicles, from dominating);
* ``theil_u``: Theil's inequality coefficient
  :math:`\sqrt{\sum e^2} / (\sqrt{\sum s^2} + \sqrt{\sum o^2})` with ``s`` the simulated values
  (dimensionless, in ``[0, 1]``);
* ``mixed``: :math:`\sqrt{\sum (e^2/d) / \sum d}`, between absolute and relative errors
  (dimensionless; small gaps weigh more than in ``nrmse``, less than in ``rmspe``);
* ``nll``: Gaussian negative log-likelihood with the error variance profiled out,
  :math:`\tfrac{n}{2}\,[1 + \log(2\pi \sum e^2 / n)]` (errors treated as independent; serial
  correlation makes it a pseudo-likelihood, so use it for ranking and information criteria with
  care).

Pooling over episodes:

* ``"pooled"`` (default): the sums run over all valid samples of all episodes, so longer episodes
  weigh more;
* ``"episode_mean"``: the metric is computed per episode and averaged with equal weights
  (episodes without a valid sample are left out).

``collision_penalty`` adds ``penalty x (collided episodes / episodes)``; the default 0 leaves the
objective a pure goodness-of-fit (collisions are still counted by the calibration runner).
:class:`Composite` is a weighted sum of objectives; mixing units in it is the user's choice and is
recorded, so prefer ``nrmse`` terms. Calibration objectives and evaluation metrics are kept apart:
:func:`metrics` reports all metrics of a fitted model on any (for instance held-out) episodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from trajflow.behavior.car_following.compare import MEASURES, Comparison

__all__ = [
    "DIMENSIONLESS", "METRICS", "POOLING", "Composite", "Objective", "ObjectiveFunction", "metrics",
]


@runtime_checkable
class ObjectiveFunction(Protocol):
    """What calibration needs from an objective; :class:`Objective` and :class:`Composite` are
    built in, and any object with these two members can be used (check it with
    :func:`trajflow.testing.check_objective`).
    """  # noqa: D205

    def __call__(self, comparisons: Sequence[Comparison]) -> float:
        """Value to minimise."""
        ...

    def describe(self) -> dict[str, Any]:
        """Settings and formula for run records."""
        ...


#: Goodness-of-fit metrics.
METRICS = ("rmse", "nrmse", "mae", "rmspe", "mape", "theil_u", "mixed", "nll")
#: Metrics without unit.
DIMENSIONLESS = ("nrmse", "rmspe", "mape", "theil_u", "mixed", "nll")
#: Ways of pooling episodes.
POOLING = ("pooled", "episode_mean")

_FORMULA = {
    "rmse": "sqrt(sum(e^2) / n)",
    "nrmse": "sqrt(sum(e^2) / sum(o^2))",
    "mae": "sum(|e|) / n",
    "rmspe": "sqrt(sum((e/d)^2) / n), d = max(|o|, rel_floor)",
    "mape": "sum(|e/d|) / n, d = max(|o|, rel_floor)",
    "theil_u": "sqrt(sum(e^2)) / (sqrt(sum(s^2)) + sqrt(sum(o^2)))",
    "mixed": "sqrt(sum(e^2/d) / sum(d)), d = max(|o|, rel_floor)",
    "nll": "n/2 * (1 + log(2 pi sum(e^2) / n))",
}

_KEYS = ("se", "ae", "so", "ss", "sre", "are", "mix", "sd", "n")


def _parts(c: Comparison, measure: str, rel_floor: float) -> dict[str, float]:
    m = c.valid(measure)
    sim, o = c.simulated[measure][m], c.observed[measure][m]
    e = sim - o
    d = np.maximum(np.abs(o), rel_floor)
    r = e / d
    return {"se": float(e @ e), "ae": float(np.abs(e).sum()), "so": float(o @ o),
            "ss": float(sim @ sim), "sre": float(r @ r), "are": float(np.abs(r).sum()),
            "mix": float((e * e / d).sum()), "sd": float(d.sum()), "n": float(m.sum())}  # fmt: skip


def _combine(metric: str, q: dict[str, float]) -> float:
    n = q["n"]
    if metric == "rmse":
        return float(np.sqrt(q["se"] / n))
    if metric == "mae":
        return q["ae"] / n
    if metric == "nrmse":
        return float(np.sqrt(q["se"] / q["so"])) if q["so"] > 0 else float("nan")
    if metric == "rmspe":
        return float(np.sqrt(q["sre"] / n))
    if metric == "mape":
        return q["are"] / n
    if metric == "theil_u":
        den = np.sqrt(q["ss"]) + np.sqrt(q["so"])
        return float(np.sqrt(q["se"]) / den) if den > 0 else float("nan")
    if metric == "mixed":
        return float(np.sqrt(q["mix"] / q["sd"])) if q["sd"] > 0 else float("nan")
    if q["se"] <= 0:
        return float("-inf")
    return float(0.5 * n * (1.0 + np.log(2.0 * np.pi * q["se"] / n)))


@dataclass(frozen=True)
class Objective:
    """One goodness-of-fit term (see the module docstring).

    Attributes:
        measure: ``"gap"`` (default), ``"speed"`` or ``"acceleration"``.
        metric: ``"rmse"`` (default), ``"nrmse"`` or ``"mae"``.
        pooling: ``"pooled"`` (default) or ``"episode_mean"``.
        collision_penalty: Added per unit fraction of collided episodes (default 0).
        rel_floor: Floor ``d >= rel_floor`` of the observed magnitude in relative metrics
            (``rmspe``, ``mape``, ``mixed``; unit of the measure; default 0.1).
    """

    measure: str = "gap"
    metric: str = "rmse"
    pooling: str = "pooled"
    collision_penalty: float = 0.0
    rel_floor: float = 0.1

    def __post_init__(self) -> None:
        """Check the settings."""
        if self.measure not in MEASURES:
            raise ValueError(f"measure must be one of {tuple(MEASURES)}")
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        if self.pooling not in POOLING:
            raise ValueError(f"pooling must be one of {POOLING}")
        if not (np.isfinite(self.collision_penalty) and self.collision_penalty >= 0):
            raise ValueError("collision_penalty must be finite and >= 0")
        if not (np.isfinite(self.rel_floor) and self.rel_floor > 0):
            raise ValueError("rel_floor must be finite and > 0")

    @property
    def name(self) -> str:
        """For example ``"rmse_gap"``."""
        return f"{self.metric}_{self.measure}"

    @property
    def unit(self) -> str:
        """Unit of the value (``"-"`` for the metrics of :data:`DIMENSIONLESS`)."""
        return "-" if self.metric in DIMENSIONLESS else MEASURES[self.measure]

    def __call__(self, comparisons: Sequence[Comparison]) -> float:
        """Value of the objective.

        Raises:
            ValueError: No episode, or no valid sample of the measure.
        """
        if not comparisons:
            raise ValueError("no episodes")
        parts = [_parts(c, self.measure, self.rel_floor) for c in comparisons]
        if self.pooling == "pooled":
            tot = {k: sum(p[k] for p in parts) for k in _KEYS}
            if tot["n"] == 0:
                raise ValueError(f"no valid {self.measure} samples")
            val = _combine(self.metric, tot)
        else:
            per = [_combine(self.metric, p) for p in parts if p["n"] > 0]
            if not per:
                raise ValueError(f"no valid {self.measure} samples")
            val = float(np.mean(per))
        if self.collision_penalty:
            val += self.collision_penalty * float(np.mean([c.collided for c in comparisons]))
        return float(val)

    def describe(self) -> dict[str, Any]:
        """Settings, unit and formula as a plain dictionary (for run records)."""
        return {
            "type": "Objective", "name": self.name, "measure": self.measure,
            "metric": self.metric, "pooling": self.pooling, "unit": self.unit,
            "formula": _FORMULA[self.metric], "error": "simulated - observed",
            "missing": "samples with a non-finite value excluded",
            "collision_penalty": self.collision_penalty, "rel_floor": self.rel_floor,
        }  # fmt: skip


@dataclass(frozen=True)
class Composite:
    """Weighted sum ``sum(w_i * f_i)`` of objectives.

    Attributes:
        terms: ``((objective, weight), ...)`` with weights ``> 0``.
    """

    terms: tuple[tuple[Objective, float], ...]

    def __post_init__(self) -> None:
        """Check the terms."""
        if not self.terms:
            raise ValueError("a composite needs at least one term")
        for obj, w in self.terms:
            if not isinstance(obj, Objective) or not (np.isfinite(w) and w > 0):
                raise ValueError("each term must be (Objective, weight > 0)")

    name = "composite"

    @property
    def unit(self) -> str:
        """``"-"`` if every term is dimensionless, else ``"mixed"``."""
        return "-" if all(o.unit == "-" for o, _ in self.terms) else "mixed"

    def components(self, comparisons: Sequence[Comparison]) -> dict[str, float]:
        """Value of each term (unweighted), by name."""
        return {o.name: o(comparisons) for o, _ in self.terms}

    def __call__(self, comparisons: Sequence[Comparison]) -> float:
        """Weighted sum of the terms."""
        return float(sum(w * o(comparisons) for o, w in self.terms))

    def describe(self) -> dict[str, Any]:
        """Terms and weights as a plain dictionary."""
        return {
            "type": "Composite", "name": self.name, "unit": self.unit,
            "terms": [{**o.describe(), "weight": w} for o, w in self.terms],
        }  # fmt: skip


def metrics(
    comparisons: Sequence[Comparison],
    measures: Sequence[str] = ("gap", "speed"),
    pooling: str = "pooled",
) -> dict[str, float]:
    """All metrics of :data:`METRICS` for ``measures``, plus counts (evaluation, not fitting).

    A measure without valid samples gives NaN. Keys: ``"<metric>_<measure>"``, ``"n_episodes"``,
    ``"n_collided"``, ``"n_samples_<measure>"``.
    """
    out: dict[str, float] = {}
    for m in measures:
        for k in METRICS:
            try:
                out[f"{k}_{m}"] = Objective(m, k, pooling)(comparisons)
            except ValueError:
                out[f"{k}_{m}"] = float("nan")
        out[f"n_samples_{m}"] = float(sum(c.n_valid(m) for c in comparisons))
    out["n_episodes"] = float(len(comparisons))
    out["n_collided"] = float(sum(c.collided for c in comparisons))
    return out
