r"""Optional Biogeme adapters (extra ``choice``): MNL, nested, mixed and latent-class logit.

Biogeme (Bierlaire) is used only as an estimation engine; its interface stays inside this
module. Each adapter takes the same :class:`.ChoiceData` as :class:`.MNL` (long format, feasible
choice sets only, alternative-specific columns already built), converts it to Biogeme's wide
format (one row per situation, availability flags, choice code), estimates, and returns a
:class:`BiogemeResult`, which predicts with numpy from the estimates. So every adapter works
with :func:`.cross_validate_choice`, :func:`.compare_choice_models` and :func:`.choice_metrics`
like the built-in models.

* :class:`BiogemeMNL`, :class:`BiogemeNestedLogit`: the same models as :class:`.MNL` and
  :class:`.NestedLogit` (used to cross-check them in the tests). Biogeme's nest parameter is
  :math:`\mu = 1/\lambda \ge 1`; results are reported as ``lambda_<nest>``. Robust errors are
  Biogeme's sandwich per situation (not clustered by chooser).
* :class:`BiogemeMixedLogit`: normally distributed coefficients for the attributes in
  ``random`` (mean ``<attr>``, standard deviation ``sd_<attr>``), drawn once per chooser and
  kept over all of the chooser's situations (panel: repeated decisions of one driver), by
  simulated maximum likelihood with ``draws`` draws per chooser. The sign of ``sd_`` is not
  identified (reported as estimated; use its absolute value). Robust errors cluster by chooser.
* :class:`BiogemeLatentClass`: ``n_classes`` classes with their own coefficients for
  ``class_specific`` attributes (default all), constant class shares (``gamma_class<c>``,
  class 1 the reference: share :math:`\pi_c \propto e^{\gamma_c}`), panel by chooser. The
  likelihood has several local maxima and classes can switch labels; one start from the MNL
  estimates (scaled by 0.5 and 1.5, ...) is used, so compare log-likelihoods of several runs.

Predictions (``predict_proba``, ``evaluate``) are per situation and unconditional (mixed: the
average over ``draws`` normal draws; latent class: the share-weighted average); they do not use
a chooser's other choices, so held-out choosers are treated like new ones. The in-sample
``loglik`` of the panel models is the log-likelihood of each chooser's sequence of choices.

Sampling weights are passed to Biogeme for MNL and NL and refused for the panel models (a
chooser's situations would need one weight).
"""

from __future__ import annotations

import os
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from trajflow.behavior.lane_change.choice import (
    CHOICE_MODELS,
    MNL,
    ChoiceData,
    MNLResult,
    _check_identified,
    _multi,
    _probs,
)
from trajflow.behavior.lane_change.nested import _core, _nest_codes, _prep

__all__ = [
    "BiogemeLatentClass",
    "BiogemeMNL",
    "BiogemeMixedLogit",
    "BiogemeNestedLogit",
    "BiogemeResult",
    "to_wide",
]


def _require_biogeme() -> Any:
    try:
        import biogeme.biogeme as bio
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("the Biogeme adapters need the optional extra: "
                          "pip install 'trajflow[choice]'") from e  # fmt: skip
    return bio


def to_wide(data: ChoiceData) -> tuple[Any, list[str]]:
    """Biogeme's wide format: one row per situation.

    Columns ``CHOICE`` (1-based code of the chosen alternative), ``av_<j>``, ``x<i>_<j>``
    (attribute ``i`` of alternative ``j``; 0 when unavailable), ``ID`` (chooser code, or the
    situation) and ``WEIGHT``; rows sorted by ``ID`` (Biogeme's panel layout).

    Returns:
        ``(data frame, alternatives)`` with alternative ``j`` = ``alternatives[j - 1]``.
    """
    import pandas as pd

    alts = sorted(set(data.alternative.tolist()))
    S, k = data.n_situations, data.X.shape[1]
    j = np.searchsorted(alts, data.alternative)
    cols: dict[str, Any] = {}
    for a in range(len(alts)):
        av = np.zeros(S)
        av[data._codes[j == a]] = 1.0
        cols[f"av_{a + 1}"] = av
        for i in range(k):
            x = np.zeros(S)
            x[data._codes[j == a]] = data.X[j == a, i]
            cols[f"x{i}_{a + 1}"] = x
    ch = np.zeros(S)
    ch[data._codes[data.chosen]] = j[data.chosen] + 1
    cols["CHOICE"] = ch
    first = np.unique(data._codes, return_index=True)[1]
    cols["ID"] = (
        np.arange(S) if data.group is None else np.unique(data.group[first], return_inverse=True)[1]
    ).astype(float) + 1
    cols["WEIGHT"] = np.ones(S) if data.weight is None else data.weight[first]
    df = pd.DataFrame(cols)
    df["_situation"] = np.arange(S)
    return df.sort_values(["ID", "_situation"], kind="stable").reset_index(drop=True), alts


@dataclass
class BiogemeResult(MNLResult):
    """Estimates of a Biogeme adapter (fields of :class:`.MNLResult` plus the specification).

    ``names`` and ``coef`` hold every estimated parameter; ``attributes`` the attribute names of
    the data; ``kind`` one of ``mnl``, ``nested``, ``mixed``, ``latent_class``; ``spec`` the
    settings needed for prediction.
    """

    kind: str = "mnl"
    attributes: tuple[str, ...] = ()
    spec: dict[str, Any] = field(default_factory=dict)
    biogeme_version: str = ""
    model_name: ClassVar[str] = "Biogeme"

    def _par(self, name: str) -> float:
        return float(self.coef[list(self.names).index(name)])

    def _logp(self, data: ChoiceData) -> tuple[Any, Any]:
        X, codes, S = data.X, data._codes, data.n_situations
        att = self.attributes
        if self.kind == "mnl":
            return _probs(X, codes, S, np.array([self._par(a) for a in att]))
        if self.kind == "nested":
            nests = {k: tuple(v) for k, v in self.spec["nests"].items()}
            nest, names = _nest_codes(data, nests)
            lam = np.array([self.spec["lambdas"][m] for m in names])
            core = _core(X, codes, S, _prep(data, nest, len(names)),
                         np.array([self._par(a) for a in att]), lam)  # fmt: skip
            return core["p"], core["lp"]
        if self.kind == "mixed":
            rng = np.random.default_rng(self.spec["seed"])
            R = int(self.spec["draws"])
            mean = np.array([self._par(a) for a in att])
            sd = np.array([abs(self._par(f"sd_{a}")) if a in self.spec["random"] else 0.0
                           for a in att])  # fmt: skip
            p = np.zeros(X.shape[0])
            for xi in rng.standard_normal((R, len(att))):
                p += _probs(X, codes, S, mean + sd * xi)[0]
            p /= R
            return p, np.log(p)
        C = int(self.spec["n_classes"])  # latent class
        g = np.r_[0.0, [self._par(f"gamma_class{c}") for c in range(2, C + 1)]]
        share = np.exp(g - g.max())
        share /= share.sum()
        p = np.zeros(X.shape[0])
        for c in range(1, C + 1):
            b = np.array([self._par(f"{a}_class{c}") if a in self.spec["class_specific"]
                          else self._par(a) for a in att])  # fmt: skip
            p += share[c - 1] * _probs(X, codes, S, b)[0]
        return p, np.log(p)

    def _same_names(self, data: ChoiceData) -> None:
        if tuple(data.names) != tuple(self.attributes):
            raise ValueError(f"attributes differ: {data.names} vs {self.attributes}")

    @property
    def shares(self) -> dict[str, float]:
        """Class shares of a latent-class result (empty otherwise)."""
        if self.kind != "latent_class":
            return {}
        C = int(self.spec["n_classes"])
        g = np.r_[0.0, [self._par(f"gamma_class{c}") for c in range(2, C + 1)]]
        e = np.exp(g - g.max())
        return {f"class{c + 1}": float(v) for c, v in enumerate(e / e.sum())}

    def describe(self) -> dict[str, Any]:
        """As :meth:`.MNLResult.describe` plus the adapter's specification."""
        return {**super().describe(), "model": f"Biogeme:{self.kind}", "spec": self.spec,
                "attributes": list(self.attributes), "shares": self.shares,
                "biogeme_version": self.biogeme_version}  # fmt: skip


class _Biogeme:
    """Common estimation path of the adapters."""

    kind = "mnl"
    panel = False

    def __init__(self, max_iterations: int = 1000, tolerance: float = 1e-8) -> None:
        self.max_iterations, self.tolerance = int(max_iterations), float(tolerance)
        self.settings: dict[str, Any] = {"max_iterations": self.max_iterations,
                                         "tolerance": self.tolerance}  # fmt: skip

    # subclasses: utilities and parameters
    def _formula(self, d: ChoiceData, alts: list[str], ex: Any, models: Any) -> Any:
        raise NotImplementedError

    def _spec(self, d: ChoiceData, est: dict[str, float]) -> dict[str, Any]:
        return {}

    def _start(self, d: ChoiceData) -> dict[str, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = MNL().fit(d)
        return dict(zip(r.names, map(float, r.coef), strict=True))

    def _utilities(self, d: ChoiceData, alts: list[str], ex: Any,
                   coef: Mapping[str, Any]) -> dict[int, Any]:  # fmt: skip
        V: dict[int, Any] = {}
        j = np.searchsorted(alts, d.alternative)
        for a in range(len(alts)):
            terms = [coef[n] * ex.Variable(f"x{i}_{a + 1}") for i, n in enumerate(d.names)
                     if np.any(d.X[j == a, i] != 0)]  # fmt: skip
            V[a + 1] = sum(terms[1:], terms[0]) if terms else ex.Numeric(0.0)
        return V

    def fit(self, data: ChoiceData) -> BiogemeResult:
        """Estimate with Biogeme on ``data``."""
        bio = _require_biogeme()
        import biogeme.database as db
        import biogeme.expressions as ex
        from biogeme import models
        from biogeme.parameters import Parameters
        from biogeme.version import get_version

        d, n_excl = _multi(data)
        _check_identified(d)
        if self.panel and d.weight is not None:
            raise ValueError("sampling weights are not supported by the panel adapters")
        df, alts = to_wide(d)
        self._start_values = self._start(d)
        formula = self._formula(d, alts, ex, models)
        database = db.Database("trajflow", df)
        if self.panel:
            database.panel("ID")
        formulas = formula if self.panel or d.weight is None else {
            "loglike": formula, "weight": ex.Variable("WEIGHT")}  # fmt: skip
        kw: dict[str, Any] = {"generate_html": False, "generate_yaml": False,
                              "generate_netcdf": False, "save_iterations": False,
                              "max_iterations": self.max_iterations,
                              "tolerance": self.tolerance}  # fmt: skip
        kw.update(getattr(self, "_extra_kw", {}))
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            os.chdir(tmp)  # Biogeme may write report files: keep them out of the user's folders
            try:
                m = bio.BIOGEME(database, formulas, parameters=Parameters(), **kw)
                m.model_name = f"trajflow_{self.kind}"
                res = m.estimate()
            finally:
                os.chdir(cwd)
        names = list(res.get_beta_values())
        coef = np.array([res.get_beta_values()[n] for n in names])
        idx = [res.get_parameter_index(n) for n in names]
        cov = np.asarray(res.rao_cramer_variance_covariance_matrix, float)[np.ix_(idx, idx)]
        cov_r = np.asarray(res.robust_variance_covariance_matrix, float)[np.ix_(idx, idx)]
        est = dict(zip(names, map(float, coef), strict=True))
        names, coef, cov, cov_r = self._report(names, coef, cov, cov_r)
        # trajflow order: the data's attributes first (as in MNL), then the other parameters
        rank = {n: i for i, n in enumerate(d.names)}
        o = sorted(range(len(names)), key=lambda i: (rank.get(names[i], len(rank)), i))
        names, coef = [names[i] for i in o], coef[o]
        cov, cov_r = cov[np.ix_(o, o)], cov_r[np.ix_(o, o)]
        ws = df["WEIGHT"].to_numpy()
        ll0 = float(-(ws * np.log(df[[f"av_{a + 1}" for a in range(len(alts))]]
                                   .to_numpy().sum(1))).sum())  # fmt: skip
        conv = res.algorithm_has_converged
        conv = bool(conv() if callable(conv) else conv)
        gn = res.gradient_norm
        cond = res.condition_number
        n_groups = int(df["ID"].nunique())
        if not conv:
            warnings.warn("Biogeme did not converge; estimates are unreliable", RuntimeWarning,
                          stacklevel=2)  # fmt: skip
        return BiogemeResult(
            tuple(names), coef, cov, cov_r, float(res.final_loglikelihood), ll0,
            d.n_situations, n_excl, n_groups, -1, conv,
            float(gn() if callable(gn) else gn), float(cond() if callable(cond) else cond),
            data.reference, kind=self.kind, attributes=tuple(d.names), spec=self._spec(d, est),
            biogeme_version=str(get_version()),
        )  # fmt: skip

    def _report(self, names: list[str], coef: Any, cov: Any, cov_r: Any) -> tuple[Any, ...]:
        return names, coef, cov, cov_r

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"model": f"Biogeme:{self.kind}", **self.settings}


class BiogemeMNL(_Biogeme):
    """Multinomial logit estimated by Biogeme (cross-check of :class:`.MNL`)."""

    name = "biogeme_mnl"
    kind = "mnl"

    def _formula(self, d: ChoiceData, alts: list[str], ex: Any, models: Any) -> Any:
        b = {n: ex.Beta(n, 0.0, None, None, 0) for n in d.names}
        V = self._utilities(d, alts, ex, b)
        av = {a: ex.Variable(f"av_{a}") for a in V}
        return models.loglogit(V, av, ex.Variable("CHOICE"))


class BiogemeNestedLogit(_Biogeme):
    """Nested logit estimated by Biogeme (cross-check of :class:`.NestedLogit`).

    Args:
        nests: ``nest -> alternatives`` (every alternative in exactly one nest).
        fixed: Lambdas held fixed; single-alternative nests are fixed at 1.
        lower: Smallest lambda (Biogeme's ``mu <= 1 / lower``).
    """

    name = "biogeme_nested_logit"
    kind = "nested"

    def __init__(self, nests: Mapping[str, Sequence[str]], fixed: Mapping[str, float] | None = None,
                 lower: float = 0.05, **kw: Any) -> None:  # fmt: skip
        """Store the nests."""
        super().__init__(**kw)
        self.nests = {str(k): tuple(str(a) for a in v) for k, v in nests.items()}
        self.fixed = {str(k): float(v) for k, v in (fixed or {}).items()}
        self.lower = float(lower)
        self.settings.update({"nests": {k: list(v) for k, v in self.nests.items()},
                              "fixed": self.fixed, "lower": self.lower})  # fmt: skip

    def _formula(self, d: ChoiceData, alts: list[str], ex: Any, models: Any) -> Any:
        from biogeme.nests import NestsForNestedLogit, OneNestForNestedLogit

        _nest_codes(d, self.nests)  # every alternative in one nest
        b = {n: ex.Beta(n, self._start_values[n], None, None, 0) for n in d.names}
        V = self._utilities(d, alts, ex, b)
        av = {a: ex.Variable(f"av_{a}") for a in V}
        code = {a: i + 1 for i, a in enumerate(alts)}
        tup = []
        for nm, members in self.nests.items():
            mem = [code[a] for a in members if a in code]
            if not mem:
                continue
            if nm in self.fixed or len(members) < 2:
                par: Any = 1.0 / self.fixed.get(nm, 1.0)
            else:
                par = ex.Beta(f"mu_{nm}", 1.1, 1.0, 1.0 / self.lower, 0)
            tup.append(OneNestForNestedLogit(nest_param=par, list_of_alternatives=mem, name=nm))
        nests = NestsForNestedLogit(choice_set=list(V), tuple_of_nests=tuple(tup))
        return models.lognested(V, av, nests, ex.Variable("CHOICE"))

    def _report(self, names: list[str], coef: Any, cov: Any, cov_r: Any) -> tuple[Any, ...]:
        # lambda = 1 / mu; delta method for the errors
        J = np.eye(len(names))
        out_names, out = list(names), np.array(coef, float)
        for i, n in enumerate(names):
            if n.startswith("mu_"):
                out_names[i] = "lambda_" + n[3:]
                out[i] = 1.0 / coef[i]
                J[i, i] = -1.0 / coef[i] ** 2
        return out_names, out, J @ cov @ J.T, J @ cov_r @ J.T

    def _spec(self, d: ChoiceData, est: dict[str, float]) -> dict[str, Any]:
        lam = {nm: (1.0 / est[f"mu_{nm}"] if f"mu_{nm}" in est else self.fixed.get(nm, 1.0))
               for nm in self.nests}  # fmt: skip
        return {"nests": {k: list(v) for k, v in self.nests.items()}, "lambdas": lam}


class BiogemeMixedLogit(_Biogeme):
    """Mixed logit with normal coefficients, panel by chooser, simulated by Biogeme.

    Args:
        random: Attributes with a normally distributed coefficient (mean and ``sd_<attr>``).
        draws: Draws per chooser (estimation and prediction).
        draw_type: Biogeme's generator (default ``"NORMAL_MLHS"``: modified Latin hypercube).
        seed: Seed of Biogeme's draws and of the prediction draws.
    """

    name = "biogeme_mixed_logit"
    kind = "mixed"
    panel = True

    def __init__(self, random: Sequence[str], draws: int = 500, draw_type: str = "NORMAL_MLHS",
                 seed: int = 0, **kw: Any) -> None:  # fmt: skip
        """Store the random coefficients and the simulation settings."""
        super().__init__(**kw)
        if isinstance(random, str):
            raise TypeError("random: give a list of attributes, not a string")
        self.random = tuple(random)
        if not self.random:
            raise ValueError("no random coefficient: use BiogemeMNL")
        self.draws, self.draw_type, self.seed = int(draws), str(draw_type), int(seed)
        self._extra_kw = {"number_of_draws": self.draws, "seed": self.seed}
        self.settings.update({"random": list(self.random), "draws": self.draws,
                              "draw_type": self.draw_type, "seed": self.seed})  # fmt: skip

    def _formula(self, d: ChoiceData, alts: list[str], ex: Any, models: Any) -> Any:
        unknown = sorted(set(self.random) - set(d.names))
        if unknown:
            raise ValueError(f"random coefficients of unknown attributes: {unknown}")
        if d.group is None:
            raise ValueError("a panel mixed logit needs the chooser (ChoiceData.group)")
        st = self._start_values
        b: dict[str, Any] = {}
        for n in d.names:
            b[n] = ex.Beta(n, st[n], None, None, 0)
            if n in self.random:
                b[n] = b[n] + ex.Beta(f"sd_{n}", 0.1, None, None, 0) * ex.Draws(
                    f"xi_{n}", self.draw_type)  # fmt: skip
        V = self._utilities(d, alts, ex, b)
        av = {a: ex.Variable(f"av_{a}") for a in V}
        prob = models.logit(V, av, ex.Variable("CHOICE"))
        return ex.log(ex.MonteCarlo(ex.PanelLikelihoodTrajectory(prob)))

    def _spec(self, d: ChoiceData, est: dict[str, float]) -> dict[str, Any]:
        return {"random": list(self.random), "draws": self.draws, "seed": self.seed}


class BiogemeLatentClass(_Biogeme):
    """Latent-class logit with constant class shares, panel by chooser.

    Args:
        n_classes: Number of classes (2 or more).
        class_specific: Attributes with a coefficient per class (default: all).
    """

    name = "biogeme_latent_class"
    kind = "latent_class"
    panel = True

    def __init__(self, n_classes: int = 2, class_specific: Sequence[str] | None = None,
                 **kw: Any) -> None:  # fmt: skip
        """Store the classes."""
        super().__init__(**kw)
        if int(n_classes) < 2:
            raise ValueError("n_classes must be 2 or more")
        self.n_classes = int(n_classes)
        self.class_specific = None if class_specific is None else tuple(class_specific)
        self.settings.update({"n_classes": self.n_classes,
                              "class_specific": None if self.class_specific is None
                              else list(self.class_specific)})  # fmt: skip

    def _cs(self, d: ChoiceData) -> tuple[str, ...]:
        cs = tuple(d.names) if self.class_specific is None else self.class_specific
        unknown = sorted(set(cs) - set(d.names))
        if unknown:
            raise ValueError(f"class-specific coefficients of unknown attributes: {unknown}")
        return cs

    def _formula(self, d: ChoiceData, alts: list[str], ex: Any, models: Any) -> Any:
        if d.group is None:
            raise ValueError("a panel latent-class logit needs the chooser (ChoiceData.group)")
        cs, st, C = self._cs(d), self._start_values, self.n_classes
        shared = {n: ex.Beta(n, st[n], None, None, 0) for n in d.names if n not in cs}
        lik = []
        for c in range(1, C + 1):
            scale = 0.5 + (c - 1) / (C - 1)
            b = {n: (ex.Beta(f"{n}_class{c}", st[n] * scale, None, None, 0) if n in cs
                     else shared[n]) for n in d.names}  # fmt: skip
            V = self._utilities(d, alts, ex, b)
            av = {a: ex.Variable(f"av_{a}") for a in V}
            lik.append(ex.PanelLikelihoodTrajectory(models.logit(V, av, ex.Variable("CHOICE"))))
        e = [ex.Numeric(1.0)] + [ex.exp(ex.Beta(f"gamma_class{c}", 0.0, None, None, 0))
                                 for c in range(2, C + 1)]  # fmt: skip
        den = sum(e[1:], e[0])
        mix = sum((e[c] / den * lik[c] for c in range(1, C)), e[0] / den * lik[0])
        return ex.log(mix)

    def _spec(self, d: ChoiceData, est: dict[str, float]) -> dict[str, Any]:
        return {"n_classes": self.n_classes, "class_specific": list(self._cs(d))}


for _cls in (BiogemeMNL, BiogemeNestedLogit, BiogemeMixedLogit, BiogemeLatentClass):
    CHOICE_MODELS._builtin(_cls.name, _cls)  # Biogeme is imported only when fitting
