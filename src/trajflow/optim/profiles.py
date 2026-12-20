r"""Benchmark statistics: convergence test, performance and data profiles, ranks, indicators.

Convergence test (Moré and Wild 2009): a run *solves* an instance with tolerance ``tau`` after
``t`` evaluations when its best value satisfies ``f <= f_L + tau (f_0 - f_L)``, with ``f_0`` the
value at the common start point and ``f_L`` the best value any solver reached on the instance
(or the known optimum). ``t = inf`` if it never does.

* performance profile (Dolan and Moré 2002): ``rho_s(alpha)`` = share of instances with
  ``t_{p,s} / min_s t_{p,s} <= alpha``;
* data profile (Moré and Wild 2009): ``d_s(kappa)`` = share of instances with
  ``t_{p,s} / (n_p + 1) <= kappa`` (``n_p`` = number of coordinates: budget in simplex
  gradients);
* ranks: average ranks over blocks (ties share the mean rank), Friedman test, pairwise
  Wilcoxon signed-rank tests with Holm's step-down correction (scipy);
* several objectives: hypervolume (exact, recursive slicing; minimisation, reference point
  dominated by every counted point), IGD and IGD+ against a reference front.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.geometry import FloatArray
from trajflow.optim.problem import pareto_mask

__all__ = [
    "average_ranks",
    "data_profile",
    "evaluations_to_target",
    "friedman_test",
    "hypervolume",
    "igd",
    "igd_plus",
    "pairwise_wilcoxon",
    "performance_profile",
]


def evaluations_to_target(trace: ArrayLike, f0: float, f_low: float, tau: float) -> float:
    """Evaluations (1-based) until ``trace`` passes the convergence test, else ``inf``."""
    tr = np.asarray(trace, dtype=float)
    if not 0 < tau < 1:
        raise ValueError("tau must lie in (0, 1)")
    thr = f_low + tau * (f0 - f_low) if np.isfinite(f0) and f0 > f_low else f_low
    hit = np.flatnonzero(tr <= thr + 1e-12 * max(1.0, abs(thr)))
    return float(hit[0] + 1) if hit.size else float("inf")


def performance_profile(T: ArrayLike, alphas: ArrayLike) -> FloatArray:
    """``rho_s(alpha)`` for evaluation counts ``T`` (instances x solvers): alphas x solvers."""
    t = np.atleast_2d(np.asarray(T, dtype=float))
    best = np.min(t, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.isfinite(t), t / best, np.inf)
    a = np.asarray(alphas, dtype=float).reshape(-1, 1, 1)
    out: FloatArray = np.mean(r[None] <= a, axis=1)
    return out


def data_profile(T: ArrayLike, n_params: ArrayLike, kappas: ArrayLike) -> FloatArray:
    """``d_s(kappa)`` for counts ``T`` (instances x solvers) and coordinates per instance."""
    t = np.atleast_2d(np.asarray(T, dtype=float))
    n = np.broadcast_to(np.asarray(n_params, dtype=float).reshape(-1, 1), t.shape)
    k = np.asarray(kappas, dtype=float).reshape(-1, 1, 1)
    out: FloatArray = np.mean((t / (n + 1))[None] <= k, axis=1)
    return out


def _rank_rows(v: FloatArray) -> FloatArray:
    out = np.empty_like(v)
    for i, row in enumerate(v):
        order = np.argsort(row, kind="stable")
        ranks = np.empty(row.size)
        ranks[order] = np.arange(1, row.size + 1)
        for val in np.unique(row):
            m = row == val
            ranks[m] = ranks[m].mean()
        out[i] = ranks
    return out


def average_ranks(V: ArrayLike) -> FloatArray:
    """Mean rank of each solver over blocks (rows of ``V``, lower value = better = rank 1)."""
    v = np.atleast_2d(np.asarray(V, dtype=float))
    out: FloatArray = _rank_rows(v).mean(axis=0)
    return out


def friedman_test(V: ArrayLike) -> dict[str, Any]:
    """Friedman test over blocks (rows) and solvers (columns); needs scipy and >= 3 solvers."""
    from scipy import stats

    v = np.atleast_2d(np.asarray(V, dtype=float))
    if v.shape[1] < 3 or v.shape[0] < 2:
        raise ValueError("the Friedman test needs >= 3 solvers and >= 2 blocks")
    r = stats.friedmanchisquare(*v.T)
    return {"statistic": float(r.statistic), "p_value": float(r.pvalue), "n_blocks": v.shape[0],
            "average_ranks": average_ranks(v).tolist()}  # fmt: skip


def pairwise_wilcoxon(V: ArrayLike, labels: Sequence[str]) -> list[dict[str, Any]]:
    """Wilcoxon signed-rank test for every pair of columns, Holm-adjusted p-values (scipy)."""
    from scipy import stats

    v = np.atleast_2d(np.asarray(V, dtype=float))
    rows: list[dict[str, Any]] = []
    for i in range(v.shape[1]):
        for j in range(i + 1, v.shape[1]):
            d = v[:, i] - v[:, j]
            p = 1.0 if np.all(d == 0) else float(stats.wilcoxon(v[:, i], v[:, j]).pvalue)
            rows.append({"a": labels[i], "b": labels[j], "median_difference": float(np.median(d)),
                         "p_value": p})  # fmt: skip
    order = np.argsort(np.array([float(r["p_value"]) for r in rows]))
    m, run = len(rows), 0.0
    for k, idx in enumerate(order):
        run = max(run, min(1.0, (m - k) * rows[idx]["p_value"]))
        rows[idx]["p_holm"] = run
    return rows


def _hv(points: FloatArray, ref: FloatArray) -> float:
    if points.shape[0] == 0:
        return 0.0
    if points.shape[1] == 1:
        return float(ref[0] - points[:, 0].min())
    p = points[np.argsort(points[:, -1])]
    vol, prev = 0.0, None
    for k in range(p.shape[0]):
        top = ref[-1] if k == p.shape[0] - 1 else p[k + 1, -1]
        h = top - p[k, -1]
        if h <= 0:
            continue
        sl = p[: k + 1, :-1]
        sl = sl[pareto_mask(sl)]
        key = sl.tobytes()
        if key != prev:
            area, prev = _hv(sl, ref[:-1]), key
        vol += area * h
    return vol


def hypervolume(front: ArrayLike, ref: ArrayLike) -> float:
    """Hypervolume dominated by ``front`` (minimised) and bounded by the reference point."""
    f = np.atleast_2d(np.asarray(front, dtype=float))
    r = np.asarray(ref, dtype=float).reshape(-1)
    if f.size == 0:
        return 0.0
    if f.shape[1] != r.size:
        raise ValueError("front and reference point differ in dimension")
    f = f[np.all(np.isfinite(f), axis=1) & np.all(f < r, axis=1)]
    return _hv(f[pareto_mask(f)], r) if f.size else 0.0


def igd(front: ArrayLike, reference: ArrayLike) -> float:
    """Mean distance from each reference point to its nearest point of ``front``."""
    f, z = np.atleast_2d(np.asarray(front, float)), np.atleast_2d(np.asarray(reference, float))
    if f.size == 0:
        return float("inf")
    d = np.sqrt(((z[:, None, :] - f[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


def igd_plus(front: ArrayLike, reference: ArrayLike) -> float:
    """IGD+ (dominance-compliant): distance counts only where ``front`` is worse."""
    f, z = np.atleast_2d(np.asarray(front, float)), np.atleast_2d(np.asarray(reference, float))
    if f.size == 0:
        return float("inf")
    d = np.sqrt((np.maximum(f[None, :, :] - z[:, None, :], 0.0) ** 2).sum(-1))
    return float(d.min(axis=1).mean())
