"""Estimands of a multiverse: spread, ranking stability, importance of choices, uncertainty.

All estimands are descriptive. They summarise how an outcome ``Y_u(c)`` of unit ``u`` (a site, a
recording) moves over the specifications ``c`` of a universe:

* :func:`spread` (E2): per unit, min, max, max/min and q75/q25 ratios over specifications, and
  the share of specifications in which ``Y`` exceeds a screening threshold;
* :func:`ranking_stability` (E3): Kendall's W of the unit rankings over specifications (Kendall
  and Babington Smith 1939, with the tie correction), how often the modal top unit stays top,
  and the pairwise reversal rate;
* :func:`variance_decomposition` (E4): shares of the variance of (log) ``Y`` explained by each
  dimension and by pairs of dimensions, from least squares on dummy codes (type II: a main effect
  is what it adds to all other main effects, an interaction what it adds to the full model);
* :func:`specification_curve`: values sorted over specifications with their options, for a
  specification-curve figure (Simonsohn et al. 2020, doi:10.1038/s41562-020-0912-z); no test;
* :func:`bootstrap`: sampling uncertainty of any estimand by resampling replicate units (e.g.
  recordings) within groups (e.g. sites), reported beside the multiverse spread.

New estimands are added to :data:`ESTIMANDS` (entry-point group ``trajflow.estimands``): a
callable ``f(result, outcome, **options)`` returning an object with ``describe()``; conformance
check :func:`trajflow.testing.check_estimand`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.experiments.run import ExperimentResult
from trajflow.registry import Registry
from trajflow.summary import Describable

__all__ = ["ESTIMANDS", "Bootstrap", "RankingStability", "SpecificationCurve", "Spread",
           "VarianceDecomposition", "bootstrap", "estimate", "kendall_w", "ranking_stability",
           "specification_curve", "spread", "variance_decomposition"]

FloatArray = NDArray[np.float64]


def _ranks(x: FloatArray) -> FloatArray:
    """Average ranks (1 = smallest) with ties."""
    order = np.argsort(x, kind="stable")
    r = np.empty(x.size)
    r[order] = np.arange(1, x.size + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def kendall_w(matrix: FloatArray) -> float:
    """Kendall's coefficient of concordance of the rows (raters) ranking the columns (items).

    ``W = 12 S / (m^2 (n^3 - n) - m sum T)`` with ``S`` the sum of squared deviations of the
    rank sums, ``m`` raters, ``n`` items and ``T = sum(t^3 - t)`` over tie groups. Returns NaN
    for fewer than two items or raters, or when every rater ties every item.
    """
    m, n = matrix.shape
    if m < 2 or n < 2:
        return float("nan")
    ranks = np.vstack([_ranks(row) for row in matrix])
    rs = ranks.sum(axis=0)
    s = float(((rs - rs.mean()) ** 2).sum())
    ties = 0.0
    for row in matrix:
        _, c = np.unique(row, return_counts=True)
        ties += float((c**3 - c).sum())
    den = m**2 * (n**3 - n) - m * ties
    return float(12 * s / den) if den > 0 else float("nan")


@dataclass
class Spread(Describable):
    """Spread of an outcome over specifications, per unit (E2).

    Attributes:
        outcome: Outcome name.
        units: Unit names.
        n_specs: Specifications per unit.
        n_defined: Defined values per unit.
        minimum: Minimum over specifications.
        maximum: Maximum over specifications.
        ratio: ``maximum / minimum`` (NaN when the minimum is not positive).
        q25: 25 % quantile.
        q75: 75 % quantile.
        iqr_ratio: ``q75 / q25`` (NaN when ``q25`` is not positive).
        exceed_share: Share of defined specifications above (or below) the threshold; NaN when
            no threshold was given.
        threshold: The screening threshold.
        above: Whether exceeding means ``Y > threshold`` (else ``Y < threshold``).
    """

    outcome: str
    units: list[str]
    n_specs: NDArray[np.int64]
    n_defined: NDArray[np.int64]
    minimum: FloatArray
    maximum: FloatArray
    ratio: FloatArray
    q25: FloatArray
    q75: FloatArray
    iqr_ratio: FloatArray
    exceed_share: FloatArray
    threshold: float | None
    above: bool


def spread(result: ExperimentResult, outcome: str, unit: str = "unit",
           threshold: float | None = None, above: bool = True) -> Spread:
    """E2: spread of ``outcome`` over specifications for each unit (or ``unit`` column)."""
    _, uu, m = result.matrix(outcome, unit)
    k = len(uu)
    out = {n: np.full(k, np.nan) for n in ("mn", "mx", "q25", "q75", "ex")}
    nd = np.zeros(k, dtype=np.int64)
    for j in range(k):
        y = m[:, j][np.isfinite(m[:, j])]
        nd[j] = y.size
        if not y.size:
            continue
        out["mn"][j], out["mx"][j] = y.min(), y.max()
        out["q25"][j], out["q75"][j] = np.quantile(y, [0.25, 0.75])
        if threshold is not None:
            out["ex"][j] = float(np.mean(y > threshold if above else y < threshold))

    def ratio(a: FloatArray, b: FloatArray) -> FloatArray:
        with np.errstate(divide="ignore", invalid="ignore"):
            r: FloatArray = np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)
        return r

    return Spread(outcome, uu, np.full(k, m.shape[0], dtype=np.int64), nd, out["mn"], out["mx"],
                  ratio(out["mx"], out["mn"]), out["q25"], out["q75"],
                  ratio(out["q75"], out["q25"]), out["ex"], threshold, above)


@dataclass
class RankingStability(Describable):
    """Stability of the unit ranking over specifications (E3).

    Attributes:
        outcome: Outcome name.
        units: Unit names.
        n_specs: Specifications with a defined value for every unit (the others are left out).
        n_dropped: Specifications left out.
        kendall_w: Kendall's W (1: every specification ranks the units alike).
        top: The unit ranked first most often (``higher_first``: the largest ``Y`` first).
        top_share: Per unit, share of specifications that rank it first (ties share).
        top_stays: Share of specifications in which ``top`` is first (``top_share`` of ``top``).
        reversal: Per pair of units, share of specifications whose order of the pair is the
            opposite of the majority order (0: never reversed, 0.5: no majority); ties count as
            half.
        reversal_rate: Mean of ``reversal`` over pairs.
    """

    outcome: str
    units: list[str]
    n_specs: int
    n_dropped: int
    kendall_w: float
    top: str | None
    top_share: FloatArray
    top_stays: float
    reversal: FloatArray
    reversal_rate: float


def ranking_stability(result: ExperimentResult, outcome: str, unit: str = "unit",
                      higher_first: bool = True) -> RankingStability:
    """E3: Kendall's W, top-unit stability and pairwise reversals over specifications.

    Compare only units of one family (filter with :meth:`ExperimentResult.rows` first).
    """
    _, uu, m = result.matrix(outcome, unit)
    ok = np.isfinite(m).all(axis=1)
    mm = m[ok]
    n = len(uu)
    nan = float("nan")
    if mm.shape[0] == 0 or n < 2:
        return RankingStability(outcome, uu, int(mm.shape[0]), int((~ok).sum()), nan, None,
                                np.full(n, nan), nan, np.full((n, n), nan), nan)
    w = kendall_w(mm)
    best = mm.max(axis=1, keepdims=True) if higher_first else mm.min(axis=1, keepdims=True)
    is_top = mm == best
    share = (is_top / is_top.sum(axis=1, keepdims=True)).mean(axis=0)
    top = int(np.argmax(share))
    rev = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        p = float(np.mean(mm[:, i] > mm[:, j]) + 0.5 * np.mean(mm[:, i] == mm[:, j]))
        rev[i, j] = rev[j, i] = min(p, 1 - p)
    iu = np.triu_indices(n, 1)
    return RankingStability(outcome, uu, int(mm.shape[0]), int((~ok).sum()), w, uu[top],
                            share, float(share[top]), rev, float(rev[iu].mean()))


@dataclass
class VarianceDecomposition(Describable):
    """Shares of the variance of (transformed) ``Y`` explained by each choice (E4).

    Attributes:
        outcome: Outcome name.
        transform: ``"log"`` or ``"none"``.
        terms: Term names: dimensions, ``unit`` (when included) and ``a:b`` interactions.
        share: Type II share of the total sum of squares per term.
        r2: Share explained by the full model (main effects and pairwise interactions).
        residual: ``1 - r2``.
        n: Rows used.
        n_dropped: Rows left out (undefined, or not positive under ``log``).
    """

    outcome: str
    transform: str
    terms: list[str]
    share: FloatArray
    r2: float
    residual: float
    n: int
    n_dropped: int

    def as_dict(self) -> dict[str, float]:
        """Term -> share."""
        return {t: float(s) for t, s in zip(self.terms, self.share, strict=True)}


def _dummies(col: NDArray[Any]) -> FloatArray:
    levels = list(dict.fromkeys(col.tolist()))
    d: FloatArray = np.zeros((col.size, max(len(levels) - 1, 0)))
    for k, lev in enumerate(levels[1:]):
        d[:, k] = col == lev
    return d


def _rss(x: FloatArray, y: FloatArray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ beta
    return float(r @ r)


def variance_decomposition(result: ExperimentResult, outcome: str, transform: str = "log",
                           interactions: bool = True, unit: str | None = "unit"
                           ) -> VarianceDecomposition:
    """E4: type II variance shares of the dimensions (and ``unit``) and their pairwise interactions.

    Args:
        result: The long table.
        outcome: Outcome name.
        transform: ``"log"`` (multiplicative effects; values must be positive) or ``"none"``.
        interactions: Include pairwise interactions.
        unit: Column treated as one more factor (site differences are then separated from
            analyst choices); ``None`` leaves units out.

    With exclusions the design is unbalanced and the shares need not add up to ``r2``; in a
    complete balanced factorial they do and equal the classical ANOVA shares.
    """
    if transform not in ("log", "none"):
        raise ValueError("transform must be 'log' or 'none'")
    y = result.values[outcome]
    ok = np.isfinite(y) & ((y > 0) if transform == "log" else True)
    yy = np.log(y[ok]) if transform == "log" else y[ok]
    factors = {d: result.labels[d][ok] for d in result.labels}
    if unit is not None:
        factors[unit] = result.column(unit)[ok].astype(str)
    factors = {k: v for k, v in factors.items() if len(set(v.tolist())) > 1}
    names = list(factors)
    tss = float(((yy - yy.mean()) ** 2).sum()) if yy.size else 0.0
    main = {k: _dummies(v) for k, v in factors.items()}
    pairs = list(itertools.combinations(names, 2)) if interactions else []
    inter = {f"{a}:{b}": np.einsum("ni,nj->nij", main[a], main[b]).reshape(yy.size, -1)
             for a, b in pairs}
    one = np.ones((yy.size, 1))
    nan = float("nan")
    if tss <= 0 or yy.size < 2:
        terms = names + list(inter)
        return VarianceDecomposition(outcome, transform, terms, np.full(len(terms), nan), nan,
                                     nan, int(yy.size), int((~ok).sum()))

    def design(blocks: list[FloatArray]) -> FloatArray:
        return np.hstack([one, *blocks])

    rss_main = _rss(design(list(main.values())), yy)
    shares = [(_rss(design([main[o] for o in names if o != k]), yy) - rss_main) / tss
              for k in names]
    rss_full = _rss(design([*main.values(), *inter.values()]), yy)
    shares += [(_rss(design([*main.values(), *(inter[o] for o in inter if o != k)]), yy)
                - rss_full) / tss for k in inter]
    r2 = 1 - rss_full / tss
    return VarianceDecomposition(outcome, transform, names + list(inter),
                                 np.clip(np.array(shares), 0.0, None), float(r2), float(1 - r2),
                                 int(yy.size), int((~ok).sum()))


@dataclass
class SpecificationCurve(Describable):
    """Specifications sorted by their value (data of a specification-curve figure).

    Attributes:
        outcome: Outcome name.
        unit: The unit shown, or ``"median over units"``.
        spec: Specification ids, sorted by value (undefined last).
        value: Values in that order.
        labels: Dimension -> option label in that order.
    """

    outcome: str
    unit: str
    spec: list[str]
    value: FloatArray
    labels: dict[str, list[str]]


def specification_curve(result: ExperimentResult, outcome: str, unit: str | None = None,
                        column: str = "unit") -> SpecificationCurve:
    """Values of one unit (``unit``) or the median over units, sorted over specifications."""
    su, uu, m = result.matrix(outcome, column)
    if unit is None:
        with np.errstate(all="ignore"):
            v = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in m])
        name = "median over units"
    else:
        if unit not in uu:
            raise KeyError(f"no {column} {unit!r}")
        v, name = m[:, uu.index(unit)], unit
    order = np.argsort(np.where(np.isfinite(v), v, np.inf), kind="stable")
    first = {s: i for i, s in reversed(list(enumerate(result.spec.tolist())))}
    labs = {d: [str(result.labels[d][first[su[i]]]) for i in order] for d in result.labels}
    return SpecificationCurve(outcome, name, [su[i] for i in order], v[order], labs)


@dataclass
class Bootstrap(Describable):
    """Bootstrap distribution of a statistic (replicates resampled within groups).

    Attributes:
        estimate: Statistic on the original data, per name.
        draws: Name -> values over bootstrap samples.
        n_boot: Samples.
        seed: Seed.
        within: Group column (e.g. ``site``).
        replicate: Replicate column (e.g. ``unit`` = recording).
    """

    estimate: dict[str, float]
    draws: dict[str, FloatArray]
    n_boot: int
    seed: int
    within: str
    replicate: str

    def interval(self, level: float = 0.95) -> dict[str, tuple[float, float]]:
        """Percentile interval per name (NaN draws left out)."""
        a = (1 - level) / 2
        out = {}
        for k, d in self.draws.items():
            d = d[np.isfinite(d)]
            out[k] = ((float(np.quantile(d, a)), float(np.quantile(d, 1 - a))) if d.size
                      else (float("nan"), float("nan")))
        return out


def _as_dict(v: float | Mapping[str, float]) -> dict[str, float]:
    return {k: float(x) for k, x in v.items()} if isinstance(v, Mapping) else {"value": float(v)}


def bootstrap(result: ExperimentResult,
              statistic: Callable[[ExperimentResult], float | Mapping[str, float]],
              within: str, replicate: str = "unit", how: str = "mean", n_boot: int = 999,
              seed: int = 0) -> Bootstrap:
    """Resample replicates within each group, aggregate to groups, apply ``statistic``.

    Example: recordings (``unit``) within sites (``site``), statistic
    ``lambda r: ranking_stability(r, "Y").kendall_w``: the interval shows the sampling noise of W
    beside its multiverse value.
    """
    rep = result.column(replicate).astype(str)
    grp = result.column(within).astype(str)
    members: dict[str, list[str]] = {}
    for g, r in dict.fromkeys(zip(grp.tolist(), rep.tolist(), strict=True)):
        members.setdefault(g, []).append(r)
    rows_of: dict[str, NDArray[np.intp]] = {r: np.flatnonzero(rep == r) for r in set(rep.tolist())}
    est = _as_dict(statistic(result.aggregate(within, how)))
    draws: dict[str, FloatArray] = {k: np.full(n_boot, np.nan) for k in est}
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        idx_parts, new_rep = [], []
        for g, reps in members.items():
            pick = rng.integers(0, len(reps), len(reps))
            for c, p in enumerate(pick):
                rows = rows_of[reps[p]]
                idx_parts.append(rows)
                new_rep.append(np.full(rows.size, f"{g}#{c}"))
        idx = np.concatenate(idx_parts)
        sample = result._take(idx)
        if replicate == "unit":
            sample.unit = np.concatenate(new_rep)
        else:
            sample.info[replicate] = np.concatenate(new_rep)
        val = _as_dict(statistic(sample.aggregate(within, how)))
        for k in est:
            draws[k][b] = val.get(k, np.nan)
    return Bootstrap(est, draws, n_boot, seed, within, replicate)


def _validate(obj: Any) -> None:
    if not callable(obj):
        raise TypeError("an estimand must be callable as f(result, outcome, **options)")


#: Estimands by name: ``f(result, outcome, **options) -> object with describe()``.
ESTIMANDS: Registry[Callable[..., Any]] = Registry("estimand", "trajflow.estimands", _validate)
ESTIMANDS._builtin("spread", spread)
ESTIMANDS._builtin("ranking_stability", ranking_stability)
ESTIMANDS._builtin("variance_decomposition", variance_decomposition)
ESTIMANDS._builtin("specification_curve", specification_curve)


def estimate(result: ExperimentResult, outcome: str, name: str, **options: Any) -> Any:
    """Apply the estimand registered as ``name``."""
    return ESTIMANDS[name](result, outcome, **options)
