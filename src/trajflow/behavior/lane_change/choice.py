r"""Discrete choice of lanes: choice data, a transparent multinomial logit, and its evaluation.

Responsibilities are kept apart (Master Prompt 9.3): the caller builds the feasible choice sets
(:class:`ChoiceData`: only the alternatives that were available appear in a situation; left,
stay and right are never assumed); :class:`MNL` estimates; :class:`MNLResult` predicts and
reports; :func:`cross_validate_choice` evaluates on held-out situations with the leakage-checked
splits of :mod:`trajflow.ml`.

Model (McFadden's conditional logit): in situation ``s`` with available alternatives ``C_s``,

.. math:: P(j \mid s) = \exp(x_{sj}^\top \beta) / \sum_{k \in C_s} \exp(x_{sk}^\top \beta).

Identification: only differences of utility within a situation matter, so an attribute that is
constant within every situation (for example a chooser's speed entered for all alternatives) is
not identified and is refused; enter it alternative-specifically instead. Alternative-specific
constants are added for all alternatives but a reference one (utility of the reference fixed at
0: reference-utility normalisation). The scale of the error term is fixed by the logit form
(variance pi^2/6), so coefficients are identified only up to that scale and are not comparable
across data sets with different unexplained variance.

Estimation: Newton-Raphson on the (globally concave) log-likelihood with step halving, exact
gradient and Hessian. Standard errors from the inverse observed information; robust (sandwich)
errors clustered by chooser when ``group`` is given (one road user contributes several
situations), else by situation. Diagnostics: convergence flag, gradient norm, iterations,
Hessian condition number, situations with a single alternative (no information, excluded and
counted), and the null log-likelihood of equal shares over available alternatives.

Choice models are extensible (:data:`CHOICE_MODELS`, entry-point group
``trajflow.choice_models``; check with :func:`trajflow.testing.check_choice_model`).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.registry import Registry

__all__ = [
    "CHOICE_MODELS",
    "MNL",
    "ChoiceData",
    "MNLResult",
    "alternative_specific",
    "choice_metrics",
    "cross_validate_choice",
]


@dataclass(frozen=True, eq=False)
class ChoiceData:
    """Choice situations in long format (one row per available alternative).

    Attributes:
        situation: Situation id per row.
        alternative: Alternative label per row (``"left"``, ``"stay"``, ``"right"``, ...).
        X: Attributes, shape ``(rows, k)``.
        names: Attribute names.
        chosen: Whether the row's alternative was chosen (exactly one per situation).
        group: Chooser id per row (constant within a situation), for clustered errors and
            grouped resampling; ``None``: each situation is its own group.
        time: Time of each situation's row (s), for time-ordered resampling; optional.
        reference: Alternative whose constant is fixed at 0 (when constants were added).
        weight: Sampling weight per row (constant within a situation; ``None``: all 1). With
            weights, :class:`MNL` maximises the weighted log-likelihood (Manski and Lerman's
            WESML for choice-based samples); use its robust standard errors then.
    """

    situation: Any
    alternative: Any
    X: Any
    names: tuple[str, ...]
    chosen: Any
    group: Any = None
    time: Any = None
    reference: str | None = None
    weight: Any = None
    _codes: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate the structure."""
        sit = np.asarray(self.situation)
        X = np.asarray(self.X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        ch = np.asarray(self.chosen).astype(bool)
        alt = np.asarray(self.alternative).astype(str)
        n = sit.size
        if X.shape[0] != n or ch.size != n or alt.size != n or X.shape[1] != len(self.names):
            raise ValueError("situation, alternative, chosen and X rows must agree with names")
        if not np.isfinite(X).all():
            raise ValueError("attributes contain missing or non-finite values")
        u, codes = np.unique(sit, return_inverse=True)
        n_ch = np.bincount(codes, weights=ch, minlength=u.size)
        if (n_ch != 1).any():
            raise ValueError(f"{int((n_ch != 1).sum())} situations do not have exactly one chosen "
                             "alternative")  # fmt: skip
        pairs = np.unique(np.char.add(np.char.add(sit.astype(str), "\x1f"), alt))
        if pairs.size != n:
            raise ValueError("an alternative appears twice in one situation")
        g = None if self.group is None else np.asarray(self.group)
        if g is not None and g.size != n:
            raise ValueError("group must have one value per row")
        tm = None if self.time is None else np.asarray(self.time, float)
        w = None if self.weight is None else np.asarray(self.weight, float)
        if w is not None:
            if w.size != n or not (np.isfinite(w).all() and (w > 0).all()):
                raise ValueError("weight must have one finite value > 0 per row")
            first = np.unique(codes, return_index=True)[1]
            if not np.allclose(w, w[first][codes]):
                raise ValueError("weight must be constant within a situation")
        for k, v in (("situation", sit), ("alternative", alt), ("X", X), ("chosen", ch),
                     ("group", g), ("time", tm), ("weight", w), ("_codes", codes)):  # fmt: skip
            object.__setattr__(self, k, v)
        object.__setattr__(self, "names", tuple(self.names))

    @classmethod
    def from_columns(
        cls,
        data: Mapping[str, ArrayLike] | Any,
        situation: str,
        alternative: str,
        chosen: str,
        attributes: Sequence[str] = (),
        constants: bool = True,
        reference: str | None = None,
        group: str | None = None,
        time: str | None = None,
        specific: Mapping[str, Sequence[str]] | None = None,
        weight: str | None = None,
    ) -> ChoiceData:
        """Choice data from named columns, with optional alternative-specific constants.

        Args:
            data: Columns (mapping or data frame).
            situation: Situation id column.
            alternative: Alternative label column.
            chosen: Column that is true for the chosen row.
            attributes: Attribute columns (generic coefficients).
            constants: Add ``asc_<alt>`` for every alternative but ``reference``.
            reference: Default: the first alternative in sorted order.
            group: Chooser column (optional).
            time: Time column (optional).
            specific: Alternative-specific coefficients: ``{"lag_gap": ["left", "right"]}``
                adds ``lag_gap_left`` and ``lag_gap_right`` (see :func:`alternative_specific`);
                the way to enter a chooser's own attributes (speed, vehicle class).
            weight: Sampling-weight column (optional).
        """
        spec = dict(specific or {})
        col = {k: np.asarray(data[k]) for k in (situation, alternative, chosen, *attributes,
                                                 *spec, *([group] if group else []),
                                                 *([time] if time else []),
                                                 *([weight] if weight else []))}  # fmt: skip
        alt = col[alternative].astype(str)
        X = [np.asarray(col[a], float) for a in attributes]
        names = list(attributes)
        if spec:
            extra = alternative_specific(col, alternative, spec)
            clash = sorted(set(extra) & set(names))
            if clash:
                raise ValueError(f"alternative-specific names clash with attributes: {clash}")
            for k, v in extra.items():
                X.append(v)
                names.append(k)
        ref = None
        if constants:
            alts = sorted(set(alt.tolist()))
            ref = alts[0] if reference is None else str(reference)
            if ref not in alts:
                raise ValueError(f"reference {ref!r} is not an alternative ({alts})")
            for a in alts:
                if a != ref:
                    X.append((alt == a).astype(float))
                    names.append(f"asc_{a}")
        if not X:
            raise ValueError("no attributes and no constants")
        return cls(col[situation], alt, np.column_stack(X), tuple(names), col[chosen],
                   col[group] if group else None, col[time] if time else None, ref,
                   col[weight] if weight else None)  # fmt: skip

    @property
    def n_situations(self) -> int:
        """Number of situations."""
        return int(self._codes.max()) + 1

    def sizes(self) -> NDArray[np.int64]:
        """Number of available alternatives per situation."""
        return np.bincount(self._codes).astype(np.int64)

    def subset(self, situations: ArrayLike) -> ChoiceData:
        """Situations by position (``0 .. n_situations - 1``)."""
        keep = np.isin(self._codes, np.asarray(situations, dtype=np.intp))
        return ChoiceData(
            self.situation[keep],
            self.alternative[keep],
            self.X[keep],
            self.names,
            self.chosen[keep],
            None if self.group is None else self.group[keep],
            None if self.time is None else self.time[keep],
            self.reference,
            None if self.weight is None else self.weight[keep],
        )

    def design(self, **groups: ArrayLike) -> Any:
        """:class:`trajflow.ml.Design` with one unit per situation (group ``chooser`` when given;
        further groups per row as keywords, constant within situations).
        """  # noqa: D205
        from trajflow.ml import Design

        first = np.unique(self._codes, return_index=True)[1]
        g: dict[str, Any] = {}
        if self.group is not None:
            g["chooser"] = self.group[first]
        g.update({k: np.asarray(v)[first] for k, v in groups.items()})
        t = None if self.time is None else self.time[first]
        return Design(self.n_situations, g, t, protect=("chooser",) if "chooser" in g else ())

    def describe(self) -> dict[str, Any]:
        """Counts: situations, choice-set sizes, chosen and available per alternative."""
        alts = sorted(set(self.alternative.tolist()))
        sz = self.sizes()
        return {
            "n_situations": self.n_situations, "n_rows": int(self.situation.size),
            "attributes": list(self.names), "reference": self.reference,
            "choice_set_sizes": {int(k): int(v) for k, v in zip(*np.unique(sz,
                                                               return_counts=True), strict=True)},
            "available": {a: int((self.alternative == a).sum()) for a in alts},
            "chosen": {a: int(((self.alternative == a) & self.chosen).sum()) for a in alts},
            "n_choosers": None if self.group is None else int(np.unique(self.group).size),
            "weighted": self.weight is not None,
        }  # fmt: skip


def alternative_specific(
    data: Mapping[str, ArrayLike] | Any, alternative: str, spec: Mapping[str, Sequence[str]]
) -> dict[str, NDArray[np.float64]]:
    """Columns for alternative-specific coefficients (no utility language, Master Prompt 9.3).

    ``spec = {"lead_gap": ["left"], "v": ["left", "right"]}`` gives ``lead_gap_left`` (the row's
    ``lead_gap`` where the alternative is ``"left"``, else 0), ``v_left`` and ``v_right``. A
    chooser attribute such as the speed is constant within a situation and is identified only in
    this form, against the alternatives without it.

    Args:
        data: Columns (mapping or data frame).
        alternative: Alternative label column.
        spec: Attribute -> alternatives that get their own coefficient.
    """
    alt = np.asarray(data[alternative]).astype(str)
    out: dict[str, NDArray[np.float64]] = {}
    for attr, alts in spec.items():
        val = np.asarray(data[attr], float)
        if isinstance(alts, str):
            raise TypeError(f"{attr}: give a list of alternatives, not a string")
        for a in alts:
            if not (alt == a).any():
                raise ValueError(f"{attr}: alternative {a!r} does not occur")
            out[f"{attr}_{a}"] = np.where(alt == a, val, 0.0)
    return out


def _probs(X: Any, codes: Any, S: int, beta: Any) -> tuple[Any, Any]:
    v = X @ beta
    vmax = np.full(S, -np.inf)
    np.maximum.at(vmax, codes, v)
    ev = np.exp(v - vmax[codes])
    den = np.bincount(codes, weights=ev, minlength=S)
    p = ev / den[codes]
    return p, v - vmax[codes] - np.log(den[codes])  # probabilities and log-probabilities


def _multi(data: ChoiceData) -> tuple[ChoiceData, int]:
    """Situations with two or more alternatives, and the number excluded."""
    sz = data.sizes()
    multi = np.flatnonzero(sz >= 2)
    if multi.size == 0:
        raise ValueError("no situation has two or more alternatives")
    return (data.subset(multi) if multi.size < sz.size else data), int(sz.size - multi.size)


def _check_identified(d: ChoiceData) -> None:
    """Refuse attributes without variation within situations, or collinear ones."""
    X, codes, S, k = d.X, d._codes, d.n_situations, d.X.shape[1]
    cnt = np.bincount(codes, minlength=S)
    mean = np.stack([np.bincount(codes, weights=X[:, j], minlength=S) for j in range(k)], 1)
    W = X - (mean / cnt[:, None])[codes]  # within-situation deviations
    flat = [d.names[j] for j in range(k) if np.allclose(W[:, j], 0)]
    if flat:
        raise ValueError(f"not identified (constant within every situation): {flat}")
    if np.linalg.matrix_rank(W) < k:
        raise ValueError("not identified: attributes are collinear within situations")


def _cluster_cov(cov: Any, scores: Any, grp: Any) -> NDArray[np.float64]:
    """Sandwich ``cov B cov`` with ``B`` from score sums per cluster (rows of ``scores``)."""
    G = int(grp.max()) + 1
    per = np.stack([np.bincount(grp, weights=scores[:, j], minlength=G)
                    for j in range(scores.shape[1])], 1)  # fmt: skip
    return np.asarray(cov @ (per.T @ per) @ cov, dtype=np.float64)


def _norm_sf2(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


@dataclass
class MNLResult:
    """Estimates and diagnostics of :class:`MNL` (see the module docstring)."""

    names: tuple[str, ...]
    coef: NDArray[np.float64]
    cov: NDArray[np.float64]
    cov_robust: NDArray[np.float64]
    loglik: float
    loglik_null: float
    n_situations: int
    n_excluded: int
    n_groups: int
    iterations: int
    converged: bool
    grad_norm: float
    condition: float
    reference: str | None = None
    model_name: ClassVar[str] = "MNL"

    def _logp(self, data: ChoiceData) -> tuple[Any, Any]:
        """Probabilities and log-probabilities of the rows of ``data``."""
        return _probs(data.X, data._codes, data.n_situations, self.coef)

    @property
    def se(self) -> NDArray[np.float64]:
        """Standard errors (inverse observed information)."""
        return np.sqrt(np.diag(self.cov))

    @property
    def se_robust(self) -> NDArray[np.float64]:
        """Robust standard errors (clustered sandwich)."""
        return np.sqrt(np.diag(self.cov_robust))

    @property
    def rho2(self) -> float:
        """McFadden's ``1 - LL / LL0``."""
        return 1.0 - self.loglik / self.loglik_null

    @property
    def rho2_adj(self) -> float:
        """``1 - (LL - K) / LL0``."""
        return 1.0 - (self.loglik - self.coef.size) / self.loglik_null

    @property
    def aic(self) -> float:
        """``2K - 2 LL``."""
        return 2.0 * self.coef.size - 2.0 * self.loglik

    @property
    def bic(self) -> float:
        """``K ln(N) - 2 LL`` with ``N`` situations."""
        return self.coef.size * math.log(self.n_situations) - 2.0 * self.loglik

    def table(self) -> list[dict[str, float | str]]:
        """Coefficient, standard errors, z and two-sided normal p per attribute."""
        rows: list[dict[str, float | str]] = []
        for i, n in enumerate(self.names):
            z = float(self.coef[i] / self.se[i])
            rows.append(
                {
                    "name": n,
                    "coef": float(self.coef[i]),
                    "se": float(self.se[i]),
                    "se_robust": float(self.se_robust[i]),
                    "z": z,
                    "p": _norm_sf2(z),
                }
            )
        return rows

    def predict_proba(self, data: ChoiceData) -> NDArray[np.float64]:
        """Probability of each row's alternative in its situation."""
        self._same_names(data)
        p: NDArray[np.float64] = self._logp(data)[0]
        return p

    def evaluate(self, data: ChoiceData) -> dict[str, float]:
        """Held-out log-likelihood (total and per situation), hit rate (most probable alternative
        chosen), and the null log-likelihood of ``data``.
        """  # noqa: D205
        self._same_names(data)
        p, lp = self._logp(data)
        S = data.n_situations
        ll = float(lp[data.chosen].sum())
        best = np.full(S, -1.0)
        np.maximum.at(best, data._codes, p)
        hit = float(np.mean(p[data.chosen] >= best[data._codes[data.chosen]] - 1e-12))
        ll0 = float(-np.log(data.sizes()).sum())
        m = choice_metrics(data, p)
        return {"loglik": ll, "loglik_per_situation": ll / S, "loglik_null": ll0,
                "rho2": 1.0 - ll / ll0 if ll0 < 0 else float("nan"), "hit_rate": hit,
                "balanced_accuracy": m["balanced_accuracy"],
                **{f"recall_{a}": r for a, r in m["recall"].items()},
                "n_situations": float(S)}  # fmt: skip

    def _same_names(self, data: ChoiceData) -> None:
        if tuple(data.names) != tuple(self.names):
            raise ValueError(f"attributes differ: {data.names} vs {self.names}")

    def describe(self) -> dict[str, Any]:
        """Everything as a JSON-serialisable dictionary (for run records)."""
        return {"model": self.model_name, "reference": self.reference, "table": self.table(),
                "loglik": self.loglik, "loglik_null": self.loglik_null, "rho2": self.rho2,
                "rho2_adj": self.rho2_adj, "aic": self.aic, "bic": self.bic,
                "n_situations": self.n_situations, "n_excluded": self.n_excluded,
                "n_groups": self.n_groups, "iterations": self.iterations,
                "converged": self.converged, "grad_norm": self.grad_norm,
                "condition": self.condition}  # fmt: skip


class MNL:
    """Multinomial (conditional) logit, estimated by Newton-Raphson.

    Args:
        tol: Convergence when the largest absolute score is below ``tol``.
        max_iter: Iteration limit (a warning when reached).
    """

    name = "mnl"

    def __init__(self, tol: float = 1e-8, max_iter: int = 100) -> None:
        """Store settings."""
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.settings = {"tol": self.tol, "max_iter": self.max_iter}

    def fit(self, data: ChoiceData, start: ArrayLike | None = None) -> MNLResult:
        """Estimate on ``data``.

        Raises:
            ValueError: Attributes not identified (no variation within situations, or
                collinear), or no situation with two or more alternatives.
        """
        sz = data.sizes()
        multi = np.flatnonzero(sz >= 2)
        if multi.size == 0:
            raise ValueError("no situation has two or more alternatives")
        d = data.subset(multi) if multi.size < sz.size else data
        X, codes, S, y = d.X, d._codes, d.n_situations, d.chosen
        wr = np.ones(y.size) if d.weight is None else d.weight  # per row, constant in situations
        ws = np.bincount(codes, weights=wr * y, minlength=S)  # per situation
        k = X.shape[1]
        _check_identified(d)
        beta = np.zeros(k) if start is None else np.asarray(start, float).copy()

        def ll_of(b: Any) -> float:
            return float((wr * _probs(X, codes, S, b)[1])[y].sum())

        ll = ll_of(beta)
        converged, it, g = False, 0, np.full(k, np.inf)
        H = np.eye(k)
        for it in range(1, self.max_iter + 1):  # noqa: B007
            p, _ = _probs(X, codes, S, beta)
            g = X.T @ (wr * (y - p))
            xbar = np.stack([np.bincount(codes, weights=p * X[:, j], minlength=S)
                             for j in range(k)], 1)  # fmt: skip
            H = -(X.T @ (X * (wr * p)[:, None]) - (xbar * ws[:, None]).T @ xbar)
            if np.max(np.abs(g)) < self.tol:
                converged = True
                break
            step = np.linalg.solve(-H, g)
            t = 1.0
            while t > 1e-10:
                new = beta + t * step
                ll_new = ll_of(new)
                if ll_new >= ll - 1e-12:
                    beta, ll = new, ll_new
                    break
                t /= 2
            else:
                break
        if not converged:
            warnings.warn(
                "MNL did not converge (perfect separation or too few iterations); "
                "estimates and errors are unreliable",
                RuntimeWarning,
                stacklevel=2,
            )
        p, _ = _probs(X, codes, S, beta)
        info = -H
        cov: NDArray[np.float64] = np.asarray(np.linalg.inv(info), dtype=np.float64)
        grp = d._codes if d.group is None else np.unique(d.group, return_inverse=True)[1]
        sc = (wr * (y - p))[:, None] * X
        G = int(grp.max()) + 1
        per = np.stack([np.bincount(grp, weights=sc[:, j], minlength=G) for j in range(k)], 1)
        cov_r: NDArray[np.float64] = np.asarray(cov @ (per.T @ per) @ cov, dtype=np.float64)
        ev = np.linalg.eigvalsh(info)
        return MNLResult(d.names, beta, cov, cov_r, ll, float(-(ws * np.log(d.sizes())).sum()), S,
                         int(sz.size - multi.size), G, it, converged,
                         float(np.max(np.abs(g))), float(ev.max() / ev.min()),
                         data.reference)  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"model": "MNL", "estimator": "Newton-Raphson, exact Hessian", **self.settings}


def choice_metrics(data: ChoiceData, proba: ArrayLike) -> dict[str, Any]:
    """Classification metrics of row probabilities ``proba`` (one per row of ``data``).

    The predicted alternative of a situation is its most probable one (the first row on ties).
    ``hit_rate`` is the share predicted correctly; ``recall`` per chosen alternative;
    ``balanced_accuracy`` their mean over the alternatives chosen in ``data`` (stays dominate,
    so the hit rate alone rewards never changing); ``confusion[observed][predicted]`` counts;
    ``loglik`` when every chosen probability is > 0 (else NaN: a deterministic rule).
    Identical for every model, so rule-based, discrete-choice and ML models are compared alike.
    """
    p = np.asarray(proba, float)
    codes, S = data._codes, data.n_situations
    order = np.lexsort((-p, codes))
    first = order[np.r_[True, codes[order][1:] != codes[order][:-1]]]
    pred = np.empty(S, dtype=object)
    pred[codes[first]] = data.alternative[first]
    obs = np.empty(S, dtype=object)
    obs[codes[data.chosen]] = data.alternative[data.chosen]
    alts = sorted(set(data.alternative.tolist()))
    conf = {a: {b: int(((obs == a) & (pred == b)).sum()) for b in alts} for a in alts}
    rec = {a: float(np.mean(pred[obs == a] == a)) for a in alts if (obs == a).any()}
    pc = p[data.chosen]
    ll = float(np.log(pc).sum()) if (pc > 0).all() else float("nan")
    return {"hit_rate": float(np.mean(pred == obs)),
            "balanced_accuracy": float(np.mean(list(rec.values()))), "recall": rec,
            "confusion": conf, "loglik": ll, "loglik_per_situation": ll / S,
            "n_situations": S}  # fmt: skip


def cross_validate_choice(model: Any, data: ChoiceData, resampling: Any,
                          design: Any = None) -> dict[str, Any]:  # fmt: skip
    """Fit on each training fold of situations and evaluate on the held-out ones.

    Args:
        model: A choice model with ``fit(data) -> result`` whose result has ``evaluate(data)``.
        data: Choice data.
        resampling: A :class:`trajflow.ml.Resampling` over situations (for instance
            ``GroupCV("chooser", 5)``: a road user's situations stay on one side).
        design: Default :meth:`ChoiceData.design`.

    Returns:
        ``{"splits": ..., "folds": [{"fold", "train", "test", "coef"}], "aggregate": ...}``.
    """
    from trajflow.ml import summarise

    d = design if design is not None else data.design()
    splits = resampling.instantiate(d)
    folds = []
    for k, (tr, te) in enumerate(splits):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = model.fit(data.subset(tr))
        folds.append(
            {
                "fold": k,
                "train": res.evaluate(data.subset(tr)),
                "test": res.evaluate(data.subset(te)),
                "coef": dict(zip(res.names, map(float, res.coef), strict=True)),
            }
        )
    keys = list(dict.fromkeys(k for f in folds for k in f["test"]))
    agg = {f"test_{m}": summarise([f["test"].get(m, float("nan")) for f in folds])
           for m in keys}  # fmt: skip
    return {"splits": splits.describe(d), "folds": folds, "aggregate": agg}


def _validate(cls: Any) -> None:
    if not (callable(cls) and hasattr(cls, "fit")):
        raise TypeError("a choice model needs fit(data) -> result")


#: Discrete-choice models by name; extend with ``CHOICE_MODELS.register`` or the entry-point
#: group ``trajflow.choice_models`` (for instance an adapter to biogeme for nested or mixed logit).
CHOICE_MODELS: Registry[Any] = Registry("choice model", "trajflow.choice_models", _validate)
CHOICE_MODELS._builtin("mnl", MNL)
