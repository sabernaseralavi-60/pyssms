r"""Nested logit: a transparent closed-form implementation on :class:`.ChoiceData`.

Model (McFadden, 1978; notation of Train, 2009, ch. 4; scale normalised at the top, so the
coefficients are on the same scale as those of :class:`.MNL`). The alternatives are partitioned
into nests :math:`B_m` with log-sum (dissimilarity) parameters :math:`\lambda_m`. In situation
:math:`s` with available alternatives :math:`C_s`,

.. math::

    P(j \mid s) = Q_m\, q_{j \mid m}, \qquad
    q_{j \mid m} = \frac{e^{V_j / \lambda_m}}{\sum_{k \in B_m \cap C_s} e^{V_k / \lambda_m}},
    \qquad Q_m = \frac{e^{\lambda_m I_m}}{\sum_l e^{\lambda_l I_l}},
    \qquad I_m = \ln \sum_{k \in B_m \cap C_s} e^{V_k / \lambda_m},

with :math:`V_j = x_{sj}^\top \beta` and :math:`j \in B_m`. With every :math:`\lambda_m = 1`
this is the MNL. :math:`1 - \lambda_m` measures the correlation of the unobserved utilities
within nest :math:`m`; consistency with random-utility maximisation for all attribute values
needs :math:`0 < \lambda_m \le 1` (Train, 2009, sec. 4.2), which are the default bounds.
Nests are given by the caller, for lane changing ``{"change": ["left", "right"],
"stay": ["stay"]}``; unavailable alternatives simply drop out of their nest in a situation.

Identification: the coefficients as in :class:`.MNL` (the same checks). A nest's
:math:`\lambda` is estimated only when the nest has two or more alternatives; it is identified
only from situations in which two of its alternatives *and* one outside it are available
(counted and reported); a nest without such a situation is refused unless its
:math:`\lambda` is fixed. A single-alternative nest has :math:`\lambda` fixed at 1 (it cancels).

Estimation: the log-likelihood and its exact gradient in closed form (no simulation), maximised
by L-BFGS-B (scipy, extra ``fit``) from the MNL estimates, then polished by Newton steps on the
interior parameters. The Hessian is the central difference of the exact gradient. A
:math:`\lambda` that ends on a bound (typically 1: no nesting found) is reported in
``at_bound``; its standard error is NaN and the other errors are conditional on it. Robust
errors cluster the scores by chooser as in :class:`.MNL`; sampling weights give WESML.

Testing :math:`\lambda = 1` (MNL against NL) by :func:`likelihood_ratio` puts the null on the
boundary of the parameter space; use ``boundary=True`` (half the chi-square p-value for one
parameter; Self and Liang, 1987).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.lane_change.choice import (
    CHOICE_MODELS,
    MNL,
    ChoiceData,
    MNLResult,
    _check_identified,
    _cluster_cov,
    _multi,
)

__all__ = ["NLResult", "NestedLogit", "likelihood_ratio", "nested_probabilities"]


@dataclass(frozen=True)
class _Prep:
    """Situation-nest bookkeeping of one data set."""

    nest: Any  # nest code per row
    grp: Any  # situation-nest group per row
    g_sit: Any  # situation of each group
    g_nest: Any  # nest of each group
    G: int


def _nest_codes(data: ChoiceData, nests: Mapping[str, Sequence[str]]) -> tuple[Any, list[str]]:
    names = list(nests)
    of: dict[str, int] = {}
    for m, alts in enumerate(nests.values()):
        if isinstance(alts, str):
            raise TypeError("give each nest a list of alternatives, not a string")
        for a in alts:
            if str(a) in of:
                raise ValueError(f"alternative {a!r} is in two nests")
            of[str(a)] = m
    missing = sorted(set(data.alternative.tolist()) - set(of))
    if missing:
        raise ValueError(f"alternatives in no nest: {missing}")
    return np.array([of[a] for a in data.alternative], dtype=np.intp), names


def _prep(data: ChoiceData, nest: Any, M: int) -> _Prep:
    key = data._codes.astype(np.int64) * M + nest
    u, grp = np.unique(key, return_inverse=True)
    return _Prep(nest, grp, (u // M).astype(np.intp), (u % M).astype(np.intp), int(u.size))


def _core(X: Any, codes: Any, S: int, pr: _Prep, beta: Any, lam: Any) -> dict[str, Any]:
    """Row probabilities and the pieces of the gradient (all shift-invariant)."""
    z = (X @ beta) / lam[pr.nest]
    zmax = np.full(pr.G, -np.inf)
    np.maximum.at(zmax, pr.grp, z)
    ez = np.exp(z - zmax[pr.grp])
    den = np.bincount(pr.grp, weights=ez, minlength=pr.G)
    inc = zmax + np.log(den)  # inclusive value I per situation-nest
    logq = z - inc[pr.grp]
    q = np.exp(logq)
    a = lam[pr.g_nest] * inc
    amax = np.full(S, -np.inf)
    np.maximum.at(amax, pr.g_sit, a)
    logd = amax + np.log(np.bincount(pr.g_sit, weights=np.exp(a - amax[pr.g_sit]), minlength=S))
    logQ = a - logd[pr.g_sit]
    lp = logQ[pr.grp] + logq
    ent = -np.bincount(pr.grp, weights=q * logq, minlength=pr.G)  # within-nest entropy
    return {"p": np.exp(lp), "lp": lp, "q": q, "logq": logq, "Q": np.exp(logQ), "H": ent}


def _scores(X: Any, codes: Any, S: int, y: Any, pr: _Prep, lam: Any, c: dict[str, Any],
            M: int) -> tuple[Any, Any]:  # fmt: skip
    """Per-situation scores: ``(S, k)`` for the coefficients and ``(S, M)`` for the lambdas."""
    lr = lam[pr.nest]
    gch = np.full(S, -1, np.intp)
    gch[codes[y]] = pr.grp[y]  # chosen group of each situation
    inch = pr.grp == gch[codes]
    w = y / lr + inch * (lr - 1.0) / lr * c["q"] - c["p"]
    gb = np.stack([np.bincount(codes, weights=w * X[:, j], minlength=S)
                   for j in range(X.shape[1])], 1)  # fmt: skip
    lq = np.zeros(pr.G)
    lq[pr.grp[y]] = c["logq"][y]
    is_ch = np.zeros(pr.G, bool)
    is_ch[pr.grp[y]] = True
    lg = lam[pr.g_nest]
    gg = is_ch * (-lq + (lg - 1.0) * c["H"]) / lg - c["Q"] * c["H"]
    gl = np.zeros((S, M))
    np.add.at(gl, (pr.g_sit, pr.g_nest), gg)
    return gb, gl


def nested_probabilities(data: ChoiceData, nests: Mapping[str, Sequence[str]], beta: ArrayLike,
                         lambdas: Mapping[str, float]) -> NDArray[np.float64]:  # fmt: skip
    """Probability of each row's alternative under a nested logit with given parameters.

    Args:
        data: Choice data (coefficients in the order of ``data.names``).
        nests: ``nest -> alternatives`` (every alternative in exactly one nest).
        beta: Coefficients.
        lambdas: ``nest -> lambda`` (missing nests: 1).
    """
    nest, names = _nest_codes(data, nests)
    lam = np.array([float(lambdas.get(m, 1.0)) for m in names])
    if not (lam > 0).all():
        raise ValueError("lambdas must be > 0")
    pr = _prep(data, nest, len(names))
    p: NDArray[np.float64] = _core(data.X, data._codes, data.n_situations, pr,
                                   np.asarray(beta, float), lam)["p"]  # fmt: skip
    return p


@dataclass
class NLResult(MNLResult):
    """Estimates and diagnostics of :class:`NestedLogit`; :class:`.MNLResult` plus the nests.

    ``names`` and ``coef`` hold the coefficients followed by ``lambda_<nest>`` of the estimated
    lambdas. ``lambdas`` holds every nest's value (estimated or fixed); ``fixed`` the fixed
    ones; ``at_bound`` the estimated ones that ended on a bound; ``n_informative`` per
    estimated nest the situations that identify it.
    """

    nests: dict[str, tuple[str, ...]] = field(default_factory=dict)
    lambdas: dict[str, float] = field(default_factory=dict)
    fixed: dict[str, float] = field(default_factory=dict)
    at_bound: tuple[str, ...] = ()
    bounds: tuple[float, float] = (0.0, 1.0)
    n_informative: dict[str, int] = field(default_factory=dict)
    n_beta: int = 0
    model_name: ClassVar[str] = "NestedLogit"

    def _logp(self, data: ChoiceData) -> tuple[Any, Any]:
        nest, names = _nest_codes(data, self.nests)
        lam = np.array([self.lambdas[m] for m in names])
        c = _core(data.X, data._codes, data.n_situations, _prep(data, nest, len(names)),
                  self.coef[: self.n_beta], lam)  # fmt: skip
        return c["p"], c["lp"]

    def _same_names(self, data: ChoiceData) -> None:
        if tuple(data.names) != tuple(self.names[: self.n_beta]):
            raise ValueError(f"attributes differ: {data.names} vs {self.names[: self.n_beta]}")

    def table(self) -> list[dict[str, float | str]]:
        """As :meth:`.MNLResult.table` plus ``null`` (0, or 1 for a lambda); ``z`` and ``p``
        test against ``null``.
        """  # noqa: D205
        rows = super().table()
        for i, r in enumerate(rows):
            null = 1.0 if i >= self.n_beta else 0.0
            se = float(self.se[i])
            z = (float(self.coef[i]) - null) / se if se > 0 else float("nan")
            r.update({"null": null, "z": z,
                      "p": math.erfc(abs(z) / math.sqrt(2.0)) if math.isfinite(z) else
                      float("nan")})  # fmt: skip
        return rows

    def describe(self) -> dict[str, Any]:
        """As :meth:`.MNLResult.describe` plus nests, lambdas and bounds."""
        return {**super().describe(), "nests": {k: list(v) for k, v in self.nests.items()},
                "lambdas": self.lambdas, "fixed": self.fixed, "at_bound": list(self.at_bound),
                "bounds": list(self.bounds), "n_informative": self.n_informative}  # fmt: skip


class NestedLogit:
    """Nested logit (two levels) estimated by maximum likelihood with exact gradients.

    Args:
        nests: ``nest -> alternatives``; every alternative of the data in exactly one nest.
        fixed: Lambdas held fixed (``{"change": 1.0}``); single-alternative nests are fixed at 1.
        bounds: Bounds of the estimated lambdas; default ``(0.05, 1.0)`` (consistent with
            random-utility maximisation). An upper bound above 1 allows inconsistent values.
        tol: Convergence when the largest absolute score of the interior parameters is below.
        max_iter: Iteration limit of L-BFGS-B.
    """

    name = "nested_logit"

    def __init__(self, nests: Mapping[str, Sequence[str]], fixed: Mapping[str, float] | None = None,
                 bounds: tuple[float, float] = (0.05, 1.0), tol: float = 1e-6,
                 max_iter: int = 500) -> None:  # fmt: skip
        """Store the nests and settings."""
        self.nests = {str(k): tuple(str(a) for a in v) for k, v in nests.items()}
        for k, v in nests.items():
            if isinstance(v, str):
                raise TypeError(f"nest {k!r}: give a list of alternatives, not a string")
        self.fixed = {str(k): float(v) for k, v in (fixed or {}).items()}
        unknown = sorted(set(self.fixed) - set(self.nests))
        if unknown:
            raise ValueError(f"fixed lambdas of unknown nests: {unknown}")
        lo, hi = map(float, bounds)
        if not 0 < lo < hi:
            raise ValueError("bounds must satisfy 0 < lower < upper")
        self.bounds = (lo, hi)
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.settings = {"nests": {k: list(v) for k, v in self.nests.items()},
                         "fixed": self.fixed, "bounds": list(self.bounds), "tol": self.tol,
                         "max_iter": self.max_iter}  # fmt: skip

    def fit(self, data: ChoiceData, start: ArrayLike | None = None) -> NLResult:
        """Estimate on ``data`` (``start``: coefficients then estimated lambdas).

        Raises:
            ValueError: Coefficients or a lambda not identified, or bad nests.
        """
        from scipy.optimize import minimize

        d, n_excl = _multi(data)
        _check_identified(d)
        nest, names = _nest_codes(d, self.nests)
        M = len(names)
        pr = _prep(d, nest, M)
        X, codes, S, y = d.X, d._codes, d.n_situations, d.chosen
        k = X.shape[1]
        wr = np.ones(y.size) if d.weight is None else d.weight
        ws = np.bincount(codes, weights=wr * y, minlength=S)  # weight per situation
        # identification of each nest's lambda
        g_size = np.bincount(pr.grp, minlength=pr.G)
        n_nests_in_s = np.bincount(pr.g_sit, minlength=S)
        info = (g_size >= 2) & (n_nests_in_s[pr.g_sit] >= 2)
        n_inf = np.bincount(pr.g_nest[info], minlength=M)
        fixed = dict(self.fixed)
        free: list[int] = []
        for m, nm in enumerate(names):
            if nm in fixed:
                continue
            if len(self.nests[nm]) < 2:
                fixed[nm] = 1.0
            elif n_inf[m] == 0:
                raise ValueError(f"lambda of nest {nm!r} not identified: no situation with two of "
                                 "its alternatives and one outside it; fix it")  # fmt: skip
            else:
                free.append(m)
        lam0 = np.array([fixed.get(nm, 1.0) for nm in names])
        lo, hi = self.bounds

        def unpack(th: Any) -> tuple[Any, Any]:
            lam = lam0.copy()
            lam[free] = th[k:]
            return th[:k], lam

        def negll(th: Any) -> tuple[float, Any]:
            b, lam = unpack(th)
            c = _core(X, codes, S, pr, b, lam)
            gb, gl = _scores(X, codes, S, y, pr, lam, c, M)
            ll = float((wr * c["lp"])[y].sum())
            g = np.r_[ws @ gb, (ws @ gl)[free]]
            return -ll, -g

        if start is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                b0 = MNL().fit(d).coef
            th0 = np.r_[b0, np.clip(np.full(len(free), 0.9), lo, hi)]
        else:
            th0 = np.asarray(start, float)
            if th0.size != k + len(free):
                raise ValueError(f"start needs {k + len(free)} values")
        bnds = [(None, None)] * k + [(lo, hi)] * len(free)
        opt = minimize(
            negll,
            th0,
            jac=True,
            method="L-BFGS-B",
            bounds=bnds,
            options={"maxiter": self.max_iter, "ftol": 1e-15, "gtol": self.tol * 1e-2},
        )
        th = np.asarray(opt.x, float)
        nll, g = negll(th)

        def interior(th: Any) -> Any:
            ib = np.ones(th.size, bool)
            lam_part = th[k:]
            ib[k:] = (lam_part > lo + 1e-7) & (lam_part < hi - 1e-7)
            return ib

        def hessian(th: Any, ib: Any) -> Any:
            idx = np.flatnonzero(ib)
            Hm = np.zeros((idx.size, idx.size))
            for a, i in enumerate(idx):
                h = 1e-5 * (1.0 + abs(th[i]))
                e = np.zeros(th.size)
                e[i] = h
                Hm[:, a] = -(negll(th + e)[1][idx] - negll(th - e)[1][idx]) / (2 * h)
            return (Hm + Hm.T) / 2  # Hessian of the log-likelihood

        ib = interior(th)
        for _ in range(20):  # Newton polish on the interior parameters
            if np.max(np.abs(g[ib])) < self.tol:
                break
            H = hessian(th, ib)
            step = np.zeros(th.size)
            try:
                step[ib] = np.linalg.solve(-H, -g[ib])
            except np.linalg.LinAlgError:
                break
            t = 1.0
            while t > 1e-8:
                new = th + t * step
                new[k:] = np.clip(new[k:], lo, hi)
                nn, gn = negll(new)
                if nn <= nll + 1e-12:
                    th, nll, g = new, nn, gn
                    break
                t /= 2
            else:
                break
            ib = interior(th)
        grad_norm = float(np.max(np.abs(g[ib]))) if ib.any() else 0.0
        converged = bool(grad_norm < self.tol)
        if not converged:
            warnings.warn("NestedLogit did not converge; estimates and errors are unreliable",
                          RuntimeWarning, stacklevel=2)  # fmt: skip
        at_bound = tuple(names[free[j]] for j in range(len(free)) if not ib[k + j])
        if at_bound:
            warnings.warn(f"lambda on a bound for nests {list(at_bound)} (no nesting found if "
                          "1); their standard errors are NaN", RuntimeWarning,
                          stacklevel=2)  # fmt: skip
        H = hessian(th, ib)
        n = th.size
        cov = np.full((n, n), np.nan)
        cov_r = np.full((n, n), np.nan)
        idx = np.flatnonzero(ib)
        ci = np.asarray(np.linalg.inv(-H), dtype=np.float64)
        cov[np.ix_(idx, idx)] = ci
        b, lam = unpack(th)
        c = _core(X, codes, S, pr, b, lam)
        gb, gl = _scores(X, codes, S, y, pr, lam, c, M)
        sc = (ws[:, None] * np.c_[gb, gl[:, free]])[:, idx]
        first = np.unique(codes, return_index=True)[1]
        grp_s = (
            np.arange(S) if d.group is None else np.unique(d.group[first], return_inverse=True)[1]
        )
        cov_r[np.ix_(idx, idx)] = _cluster_cov(ci, sc, grp_s)
        ev = np.linalg.eigvalsh(-H)
        lam_d = {nm: float(lam[m]) for m, nm in enumerate(names)}
        return NLResult(
            tuple(d.names) + tuple(f"lambda_{names[m]}" for m in free), th, cov, cov_r,
            -nll, float(-(ws * np.log(d.sizes())).sum()), S, n_excl,
            int(grp_s.max()) + 1, int(opt.nit), converged, grad_norm,
            float(ev.max() / ev.min()) if ev.min() > 0 else float("inf"), data.reference,
            nests={nm: self.nests[nm] for nm in names}, lambdas=lam_d,
            fixed={nm: lam_d[nm] for nm in fixed}, at_bound=at_bound, bounds=self.bounds,
            n_informative={names[m]: int(n_inf[m]) for m in free}, n_beta=k,
        )  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"model": "NestedLogit", "estimator": "L-BFGS-B + Newton, exact gradient",
                **self.settings}  # fmt: skip


def likelihood_ratio(
    restricted: Any, unrestricted: Any, boundary: bool = False
) -> dict[str, float]:
    """Likelihood-ratio test of nested models estimated on the same situations.

    Args:
        restricted: Result with ``loglik`` and ``coef`` (for instance :class:`.MNLResult`).
        unrestricted: Result with more parameters (for instance :class:`NLResult`).
        boundary: The restriction puts one parameter on the boundary of its space (lambda = 1
            in a nested logit bounded by 1): the null distribution is the 50:50 mixture of 0 and
            chi-square(1), so the p-value is halved (Self and Liang, 1987); only for ``df == 1``.

    Returns:
        ``{"statistic", "df", "p"}``.
    """
    from scipy.stats import chi2

    if restricted.n_situations != unrestricted.n_situations:
        raise ValueError("models were estimated on different situations")
    df = int(np.size(unrestricted.coef) - np.size(restricted.coef))
    if df < 1:
        raise ValueError("the unrestricted model needs more parameters")
    stat = max(0.0, 2.0 * (float(unrestricted.loglik) - float(restricted.loglik)))
    p = float(chi2.sf(stat, df))
    if boundary:
        if df != 1:
            raise ValueError("boundary=True is only implemented for one restricted parameter")
        p = 0.5 * p if stat > 0 else 1.0
    return {"statistic": stat, "df": float(df), "p": p}


CHOICE_MODELS._builtin("nested_logit", NestedLogit)
