r"""Rule-based, discrete-choice and ML lane choice compared on the same situations and splits.

Three kinds of model share one protocol, ``fit(ChoiceData) -> result`` with
``result.predict_proba(ChoiceData)`` (one probability per row), so that
:func:`compare_choice_models` evaluates them on identical held-out situations with identical
metrics (:func:`.choice_metrics`):

* :class:`.MNL` (discrete choice);
* :class:`MOBILChoice`: MOBIL (Kesting et al., 2007) as a deterministic classifier. On each
  training fold its parameters are chosen by grid search for the largest balanced accuracy
  (stays dominate, so plain accuracy would favour never changing); the car-following model and
  its parameters are fixed (not calibrated here). Directional biases ``bias_left`` and
  ``bias_right`` are added to ``a_th`` (keep-right rules). Among the safe sides whose incentive
  exceeds the threshold the larger margin is predicted, else ``"stay"``. Probabilities are 0/1,
  so its log-likelihood is undefined (NaN);
* :class:`ClassifierChoice`: any scikit-learn classifier on situation-level (wide) features:
  for every alternative its attributes (0 when unavailable) and an availability indicator;
  probabilities of unavailable alternatives are set to 0 and the rest renormalised.
  Preprocessing inside the estimator (a pipeline) is fitted on the training fold only.

Needed attributes of :class:`MOBILChoice` (:data:`MOBIL_ATTRIBUTES`, as built by
:func:`.choice_situations`): subject speed and length, and per alternative the lead and lag
gaps, speeds and presence flags (an absent vehicle is a free road or no follower).
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.behavior.lane_change.choice import ChoiceData, choice_metrics
from trajflow.behavior.lane_change.mobil import MOBIL, Situation

__all__ = ["MOBIL_ATTRIBUTES", "ClassifierChoice", "MOBILChoice", "compare_choice_models"]

#: Attributes :class:`MOBILChoice` reads from :class:`.ChoiceData` (by name).
MOBIL_ATTRIBUTES = ("v", "length", "lead_gap", "lead_v", "lead_present", "lag_gap", "lag_v",
                    "lag_present")  # fmt: skip

#: Default grid of :class:`MOBILChoice` (m/s^2 except ``p``).
MOBIL_GRID: dict[str, tuple[float, ...]] = {
    "p": (0.0, 0.25, 0.5, 1.0),
    "a_th": (0.0, 0.1, 0.2, 0.4),
    "bias_left": (-0.2, 0.0, 0.2, 0.5),
    "bias_right": (-0.2, 0.0, 0.2, 0.5),
    "b_safe": (2.0, 4.0),
}


def _rows(data: ChoiceData) -> dict[str, NDArray[np.intp]]:
    """Row of each alternative per situation (``-1`` when unavailable)."""
    S = data.n_situations
    out: dict[str, NDArray[np.intp]] = {}
    for a in ("left", "stay", "right"):
        r = np.full(S, -1, np.intp)
        m = np.flatnonzero(data.alternative == a)
        r[data._codes[m]] = m
        out[a] = r
    if (out["stay"] < 0).any():
        raise ValueError("MOBIL needs the 'stay' alternative in every situation")
    return out


def _observed(data: ChoiceData) -> NDArray[Any]:
    obs = np.empty(data.n_situations, dtype=object)
    obs[data._codes[data.chosen]] = data.alternative[data.chosen]
    return obs


def _side_gains(mobil: MOBIL, data: ChoiceData, rows: dict[str, Any]) -> dict[str, Any]:
    """Gains and safety of each side (``p = 0``; politeness is applied afterwards)."""
    missing = [n for n in MOBIL_ATTRIBUTES if n not in data.names]
    if missing:
        raise ValueError(f"MOBILChoice needs the attributes {missing}")
    col = {n: data.X[:, data.names.index(n)] for n in MOBIL_ATTRIBUTES}

    def nb(name: str, r: Any) -> tuple[Any, Any]:
        has = col[f"{name}_present"][r] > 0
        return (np.where(has, col[f"{name}_gap"][r], np.nan),
                np.where(has, col[f"{name}_v"][r], np.nan))  # fmt: skip

    r0 = rows["stay"]
    gap_cl, v_cl = nb("lead", r0)
    gap_oc, v_o = nb("lag", r0)
    out: dict[str, Any] = {}
    for side in ("left", "right"):
        rt = rows[side]
        av = rt >= 0
        rt0 = np.where(av, rt, r0)
        gap_tl, v_tl = nb("lead", rt0)
        gap_nc, v_n = nb("lag", rt0)
        d = mobil.decide(Situation(col["v"][r0], col["length"][r0], gap_cl, v_cl, gap_tl, v_tl,
                                   gap_nc, v_n, gap_oc, v_o))  # fmt: skip
        out[side] = {"available": av, "g_c": d.gain_subject,
                     "g_f": d.gain_new_follower + d.gain_old_follower,
                     "a_n": d.a_new_follower}  # fmt: skip
    return out


def _predict(g: dict[str, Any], prm: Mapping[str, float]) -> NDArray[Any]:
    margin = {}
    for side in ("left", "right"):
        x = g[side]
        inc = x["g_c"] + prm["p"] * x["g_f"]
        thr = prm["a_th"] + prm[f"bias_{side}"]
        ok = x["available"] & (x["a_n"] >= -prm["b_safe"]) & (inc > thr)
        margin[side] = np.where(ok, inc - thr, -np.inf)
    pred = np.full(margin["left"].size, "stay", dtype=object)
    left = np.isfinite(margin["left"]) & (margin["left"] >= margin["right"])
    right = np.isfinite(margin["right"]) & ~left
    pred[left], pred[right] = "left", "right"
    return pred


def _bacc(obs: Any, pred: Any) -> float:
    return float(np.mean([np.mean(pred[obs == a] == a) for a in np.unique(obs)]))


class MOBILChoiceResult:
    """A MOBIL parameter set chosen on training situations (see :class:`MOBILChoice`)."""

    def __init__(self, choice: MOBILChoice, params: dict[str, float], score: float,
                 n_grid: int) -> None:  # fmt: skip
        """Store the chosen parameters and the training score."""
        self.choice, self.params, self.score, self.n_grid = choice, params, score, n_grid

    def predict(self, data: ChoiceData) -> NDArray[Any]:
        """Predicted alternative per situation."""
        m = MOBIL(self.choice.model, self.choice.model_params, {"p": 0.0})
        return _predict(_side_gains(m, data, _rows(data)), self.params)

    def predict_proba(self, data: ChoiceData) -> NDArray[np.float64]:
        """1 for the predicted alternative's row, 0 for the others."""
        pred = self.predict(data)
        out: NDArray[np.float64] = (data.alternative == pred[data._codes].astype(str)).astype(float)
        return out

    def evaluate(self, data: ChoiceData) -> dict[str, Any]:
        """:func:`.choice_metrics` of the predictions."""
        return choice_metrics(data, self.predict_proba(data))

    def describe(self) -> dict[str, Any]:
        """Chosen parameters, training balanced accuracy, grid size and the model."""
        return {"model": "MOBILChoice", "params": dict(self.params),
                "train_balanced_accuracy": self.score, "n_grid": self.n_grid,
                **self.choice.describe()}  # fmt: skip


class MOBILChoice:
    """MOBIL as a classifier with grid-searched parameters (see the module docstring).

    Args:
        model: Acceleration model (name or instance; fixed, not calibrated).
        model_params: Its parameters.
        grid: Values per parameter (``p``, ``a_th``, ``bias_left``, ``bias_right``,
            ``b_safe``); missing ones take :data:`MOBIL_GRID`.
    """

    name = "mobil"

    def __init__(self, model: Any = "idm", model_params: Mapping[str, float] | None = None,
                 grid: Mapping[str, Sequence[float]] | None = None) -> None:  # fmt: skip
        """Check the grid against MOBIL's bounds."""
        self.model, self.model_params = model, dict(model_params or {})
        g = {**MOBIL_GRID, **{k: tuple(map(float, v)) for k, v in (grid or {}).items()}}
        unknown = sorted(set(g) - set(MOBIL_GRID))
        if unknown:
            raise KeyError(f"unknown grid parameters {unknown}; known: {list(MOBIL_GRID)}")
        bounds = {p.name: (p.lower, p.upper) for p in MOBIL.params}
        bounds["bias_left"] = bounds["bias_right"] = bounds["a_bias"]
        for k, vals in g.items():
            lo, hi = bounds[k]
            if not vals or any(not lo <= x <= hi for x in vals):
                raise ValueError(f"grid {k}: values must lie in [{lo}, {hi}]")
        self.grid = g

    def fit(self, data: ChoiceData) -> MOBILChoiceResult:
        """Grid search for the largest balanced accuracy on ``data`` (first on ties)."""
        m = MOBIL(self.model, self.model_params, {"p": 0.0})
        g = _side_gains(m, data, _rows(data))
        obs = _observed(data)
        keys = list(self.grid)
        best, best_p = -1.0, {}
        n = 0
        for vals in itertools.product(*(self.grid[k] for k in keys)):
            prm = dict(zip(keys, vals, strict=True))
            sc = _bacc(obs, _predict(g, prm))
            n += 1
            if sc > best:
                best, best_p = sc, prm
        return MOBILChoiceResult(self, best_p, best, n)

    def describe(self) -> dict[str, Any]:
        """Name, grid and car-following model."""
        m = MOBIL(self.model, self.model_params)
        return {"choice_model": "MOBILChoice", "grid": {k: list(v) for k, v in self.grid.items()},
                "car_following": m.describe()["car_following"],
                "reference": MOBIL.reference}  # fmt: skip


def _wide(data: ChoiceData, alts: Sequence[str]) -> NDArray[np.float64]:
    unknown = sorted(set(data.alternative.tolist()) - set(alts))
    if unknown:
        raise ValueError(f"alternatives {unknown} were not seen in training")
    S, k = data.n_situations, data.X.shape[1]
    F = np.zeros((S, len(alts) * (k + 1)))
    for i, a in enumerate(alts):
        m = np.flatnonzero(data.alternative == a)
        F[data._codes[m], i * k : (i + 1) * k] = data.X[m]
        F[data._codes[m], len(alts) * k + i] = 1.0
    return F


class ClassifierChoiceResult:
    """A fitted :class:`ClassifierChoice`."""

    def __init__(self, estimator: Any, alts: list[str], names: tuple[str, ...]) -> None:
        """Store the fitted estimator."""
        self.estimator, self.alts, self.names = estimator, alts, names

    def predict_proba(self, data: ChoiceData) -> NDArray[np.float64]:
        """Probability of each row's alternative, restricted to the available ones."""
        if tuple(data.names) != self.names:
            raise ValueError(f"attributes differ: {data.names} vs {self.names}")
        P = np.asarray(self.estimator.predict_proba(_wide(data, self.alts)), float)
        cls = [str(c) for c in self.estimator.classes_]
        col = np.array([cls.index(a) if a in cls else -1 for a in data.alternative])
        p = np.where(col >= 0, P[data._codes, np.maximum(col, 0)], 0.0)
        den = np.bincount(data._codes, weights=p, minlength=data.n_situations)
        size = data.sizes()
        out: NDArray[np.float64] = np.where(den[data._codes] > 0, p / np.where(
            den[data._codes] > 0, den[data._codes], 1.0), 1.0 / size[data._codes])  # fmt: skip
        return out

    def evaluate(self, data: ChoiceData) -> dict[str, Any]:
        """:func:`.choice_metrics` of the probabilities."""
        return choice_metrics(data, self.predict_proba(data))


class ClassifierChoice:
    """A scikit-learn classifier on situation-level features (see the module docstring).

    Args:
        estimator: Unfitted classifier with ``predict_proba`` (cloned per fit); default a
            standardised logistic regression.
    """

    name = "classifier"

    def __init__(self, estimator: Any = None) -> None:
        """Store the estimator."""
        if estimator is None:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.estimator = estimator

    def fit(self, data: ChoiceData) -> ClassifierChoiceResult:
        """Fit a clone on the situations of ``data``."""
        from sklearn.base import clone

        alts = sorted(set(data.alternative.tolist()))
        est = clone(self.estimator).fit(_wide(data, alts), _observed(data).astype(str))
        return ClassifierChoiceResult(est, alts, tuple(data.names))

    def describe(self) -> dict[str, Any]:
        """Estimator class and parameters."""
        from trajflow.ml import describe_learner

        return {"choice_model": "ClassifierChoice", "estimator": describe_learner(self.estimator)}


def compare_choice_models(entries: Mapping[str, tuple[Any, ChoiceData]], resampling: Any,
                          design: Any = None) -> dict[str, Any]:  # fmt: skip
    """Fit and evaluate several models on identical splits of the same situations.

    Args:
        entries: ``name -> (model, data)``; each model may use its own attributes, but every
            ``data`` must hold the same situations in the same order with the same choosers
            and choices (checked).
        resampling: A :class:`trajflow.ml.Resampling` over situations (``GroupCV("chooser", 5)``).
        design: Default: :meth:`.ChoiceData.design` of the first entry.

    Returns:
        ``{"splits", "fingerprint", "models": {name: {"model", "folds", "aggregate"}}}``; folds
        hold training and held-out :func:`.choice_metrics` and any warnings of the fit.
    """
    from trajflow.ml import summarise

    if not entries:
        raise ValueError("no models")
    names = list(entries)
    d0 = entries[names[0]][1]
    ref_sit = d0.situation[np.unique(d0._codes, return_index=True)[1]]
    ref_obs = _observed(d0)
    ref_grp = None if d0.group is None else d0.group[np.unique(d0._codes, return_index=True)[1]]
    for nm in names[1:]:
        d = entries[nm][1]
        first = np.unique(d._codes, return_index=True)[1]
        same = (d.n_situations == d0.n_situations and np.array_equal(d.situation[first], ref_sit)
                and np.array_equal(_observed(d), ref_obs)
                and (ref_grp is None or (d.group is not None
                                         and np.array_equal(d.group[first], ref_grp))))  # fmt: skip
        if not same:
            raise ValueError(f"{nm}: data do not hold the same situations, choices and choosers")
    dsg = design if design is not None else d0.design()
    splits = resampling.instantiate(dsg)
    out: dict[str, Any] = {}
    for nm in names:
        model, data = entries[nm]
        folds: list[dict[str, Any]] = []
        for k, (tr, te) in enumerate(splits):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = model.fit(data.subset(tr))
            d_tr, d_te = data.subset(tr), data.subset(te)
            fitted = res.describe() if hasattr(res, "describe") else None
            folds.append({"fold": k, "train": choice_metrics(d_tr, res.predict_proba(d_tr)),
                          "test": choice_metrics(d_te, res.predict_proba(d_te)),
                          "warnings": [str(x.message) for x in w], "fitted": fitted})  # fmt: skip
        agg: dict[str, Any] = {}
        for m in ("hit_rate", "balanced_accuracy", "loglik_per_situation"):
            agg[f"test_{m}"] = summarise([f["test"][m] for f in folds])
        for a in sorted({a for f in folds for a in f["test"]["recall"]}):
            agg[f"test_recall_{a}"] = summarise([f["test"]["recall"].get(a, float("nan"))
                                                 for f in folds])  # fmt: skip
        desc = model.describe() if hasattr(model, "describe") else type(model).__name__
        out[nm] = {"model": desc, "folds": folds, "aggregate": agg}
    return {"splits": splits.describe(dsg), "fingerprint": splits.fingerprint(), "models": out}
