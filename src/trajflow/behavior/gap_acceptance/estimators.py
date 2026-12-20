r"""Critical-gap estimators and acceptance models on :class:`.GapObservations`.

Every estimator has ``fit(obs) -> result`` with ``result.critical_gap`` (s) and
``result.describe()``; all are registered in :data:`GAP_ESTIMATORS` (entry-point group
``trajflow.gap_estimators``; check with :func:`trajflow.testing.check_gap_estimator`). Size-censored
rows (an accepted lag or gap whose end was not observed) are excluded and counted by every
estimator. Assumptions and limitations:

* :class:`Raff` (Raff and Hart, 1950): the critical lag is the size at which the number of
  accepted lags shorter than it equals the number of rejected lags longer than it; by default
  on lags only, as defined. Uses every rejected lag, so drivers who reject long lags weigh
  more; the result depends on the distribution of offered lags (traffic volume) and is not the
  mean of a critical-gap distribution. The count curves are step functions; the crossing is
  interpolated linearly between the sorted sizes.
* :class:`Greenshields` (Greenshields et al., 1947): the size accepted by half of the offers,
  from shares of accepted offers in bins of ``bin_width`` s, interpolated linearly between bin
  centres. Assumes the share increases with the size (a decreasing step is reported);
  depends on the bins and on the offered sizes.
* :class:`MaximumLikelihood`: each consistent driver's critical gap lies between the largest
  gap it rejected ``r`` (0 if none) and the gap it accepted ``a``, so its contribution is
  :math:`F(a) - F(r)` (the procedure described by Troutbeck and recommended by Brilon, Koenig
  and Troutbeck, 1999), with :math:`F` log-normal (default) or normal. Drivers with
  ``a <= r`` are inconsistent, excluded and counted. Drivers never seen to accept contribute
  :math:`1 - F(r)` when ``right_censored=True`` (default; set ``False`` to drop them). Assumes
  every driver has one fixed critical gap for lags and gaps, independent of the waiting time.
  With ``never=True`` a share ``p_never`` of drivers has no finite critical gap (never accepts,
  as for overtaking on two-lane roads; Hoogendoorn, Fig. 12.1): :math:`F^*(g) = (1 - p) F(g)`;
  ``p`` is identified only by drivers who are never seen to accept, so it needs
  ``right_censored=True``.
* :class:`AcceptanceModel`: binary logit or probit of the decision on every offered lag and
  gap, with an intercept and the attributes in ``attributes`` (``size``, ``wait``, ``lag``,
  ``n_rejected_before``, covariates). Offers of one driver are not independent; standard errors
  are also given clustered by subject. The critical gap is the size with acceptance
  probability ``p`` (default 0.5) at the mean of the other attributes, with a delta-method
  error. A logit model is a conditional logit with alternatives accept/reject
  (:func:`acceptance_choice_data`), so the discrete-choice models (for instance a panel mixed
  logit of :mod:`.biogeme_adapter`) apply to gap acceptance unchanged.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.behavior.gap_acceptance.gaps import GapObservations
from trajflow.registry import Registry

__all__ = [
    "GAP_ESTIMATORS",
    "AcceptanceModel",
    "AcceptanceResult",
    "GapEstimate",
    "Greenshields",
    "MaximumLikelihood",
    "ProbitAcceptance",
    "Raff",
    "acceptance_choice_data",
]


def _usable(obs: GapObservations, kinds: Sequence[str]) -> tuple[Any, int]:
    """Rows of ``kinds`` that are not size-censored, and the number of censored ones."""
    k = np.isin(np.asarray(obs.kind), list(kinds))
    c = k & np.asarray(obs.size_censored, bool)
    return k & ~c, int(c.sum())


@dataclass
class GapEstimate:
    """Result of :class:`Raff`, :class:`Greenshields` or :class:`MaximumLikelihood`.

    Attributes:
        method: Estimator name.
        critical_gap: Estimate (s): Raff's critical lag, Greenshields' 50 % size, or the median
            of the fitted distribution (maximum likelihood).
        se: Standard error where available (else NaN).
        details: Counts, curves or parameters of the method.
        settings: Settings of the estimator.
    """

    method: str
    critical_gap: float
    se: float = float("nan")
    details: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {"method": self.method, "critical_gap": self.critical_gap, "se": self.se,
                "details": self.details, "settings": self.settings}  # fmt: skip


class Raff:
    """Raff's critical lag (see the module docstring).

    Args:
        kinds: Offers used (default lags only, as Raff defined it).
    """

    name = "raff"

    def __init__(self, kinds: Sequence[str] = ("lag",)) -> None:
        """Store settings."""
        self.kinds = tuple(kinds)
        self.settings = {"kinds": list(self.kinds)}

    def fit(self, obs: GapObservations) -> GapEstimate:
        """Estimate the critical lag."""
        use, n_cens = _usable(obs, self.kinds)
        size, acc = np.asarray(obs.size, float)[use], np.asarray(obs.accepted, bool)[use]
        a, r = np.sort(size[acc]), np.sort(size[~acc])
        if a.size == 0 or r.size == 0:
            raise ValueError("Raff's method needs accepted and rejected offers")
        grid = np.unique(np.r_[a, r])
        A = np.searchsorted(a, grid, side="right")  # accepted shorter than or equal to t
        R = r.size - np.searchsorted(r, grid, side="right")  # rejected longer than t
        D = (A - R).astype(float)
        i = int(np.argmax(D >= 0))
        if D[i] < 0 or i == 0:
            t = float(grid[i])
        else:
            t = float(grid[i - 1] + (0 - D[i - 1]) * (grid[i] - grid[i - 1]) / (D[i] - D[i - 1]))
        return GapEstimate(self.name, t, details={"n_accepted": int(a.size),
                                                  "n_rejected": int(r.size),
                                                  "n_size_censored": n_cens},
                           settings=self.settings)  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"estimator": self.name, **self.settings}


class Greenshields:
    """Size accepted by half of the offers (see the module docstring).

    Args:
        bin_width: Bin width (s).
        kinds: Offers used (default lags and gaps).
        min_count: Bins with fewer offers are not used.
    """

    name = "greenshields"

    def __init__(self, bin_width: float = 0.5, kinds: Sequence[str] = ("lag", "gap"),
                 min_count: int = 5) -> None:  # fmt: skip
        """Store settings."""
        if bin_width <= 0:
            raise ValueError("bin_width must be > 0")
        self.bin_width, self.kinds, self.min_count = float(bin_width), tuple(kinds), int(min_count)
        self.settings = {"bin_width": self.bin_width, "kinds": list(self.kinds),
                         "min_count": self.min_count}  # fmt: skip

    def fit(self, obs: GapObservations) -> GapEstimate:
        """Estimate the 50 % size."""
        use, n_cens = _usable(obs, self.kinds)
        size, acc = np.asarray(obs.size, float)[use], np.asarray(obs.accepted, bool)[use]
        if size.size == 0:
            raise ValueError("no offers")
        b = np.floor(size / self.bin_width).astype(np.int64)
        u, inv = np.unique(b, return_inverse=True)
        n = np.bincount(inv)
        share = np.bincount(inv, weights=acc) / n
        ok = n >= self.min_count
        centre, share, n = (u[ok] + 0.5) * self.bin_width, share[ok], n[ok]
        cross = np.flatnonzero((share[:-1] < 0.5) & (share[1:] >= 0.5))
        if cross.size == 0:
            t = float("nan")
        else:
            j = int(cross[0])
            t = float(centre[j] + (0.5 - share[j]) * (centre[j + 1] - centre[j])
                      / (share[j + 1] - share[j]))  # fmt: skip
        return GapEstimate(self.name, t, details={
            "bins": [{"centre": float(c), "n": int(k), "share_accepted": float(s)}
                     for c, k, s in zip(centre, n, share, strict=True)],
            "monotone": bool(np.all(np.diff(share) >= 0)), "n_crossings": int(cross.size),
            "n_size_censored": n_cens}, settings=self.settings)  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"estimator": self.name, **self.settings}


class MaximumLikelihood:
    """Distribution of critical gaps by interval-censored maximum likelihood.

    Args:
        distribution: ``"lognormal"`` (parameters ``mu``, ``sigma`` of the log) or
            ``"normal"``.
        kinds: Offers used (default lags and gaps: one critical gap for both).
        right_censored: Include drivers never seen to accept (contribution ``1 - F(r)``).
        never: Estimate a share of drivers who never accept (see the module docstring).
    """

    name = "maximum_likelihood"

    def __init__(self, distribution: str = "lognormal", kinds: Sequence[str] = ("lag", "gap"),
                 right_censored: bool = True, never: bool = False) -> None:  # fmt: skip
        """Store settings."""
        if distribution not in ("lognormal", "normal"):
            raise ValueError("distribution must be 'lognormal' or 'normal'")
        if never and not right_censored:
            raise ValueError("never=True needs right_censored=True")
        self.distribution, self.kinds = distribution, tuple(kinds)
        self.right_censored, self.never = bool(right_censored), bool(never)
        self.settings = {"distribution": distribution, "kinds": list(self.kinds),
                         "right_censored": self.right_censored, "never": self.never}  # fmt: skip

    def fit(self, obs: GapObservations) -> GapEstimate:
        """Estimate ``mu`` and ``sigma``; ``critical_gap`` is the median."""
        from scipy.optimize import minimize
        from scipy.special import ndtr

        ps = obs.per_subject(self.kinds)
        r, a = ps["max_rejected"], ps["accepted"]
        has_a = np.isfinite(a) & ~ps["accepted_censored"]
        consistent = has_a & (a > r)
        inconsistent = has_a & (a <= r)
        cens = ~np.isfinite(a) & (ps["n_rejected"] > 0) & (ps["status"] == "right_censored")
        use_c = cens if self.right_censored else np.zeros_like(cens)
        ac, rc, rr = a[consistent], r[consistent], r[use_c]
        if ac.size < 2:
            raise ValueError("fewer than two consistent drivers")
        logn = self.distribution == "lognormal"

        def tr(x: Any) -> Any:
            if not logn:
                return x
            with np.errstate(divide="ignore"):
                return np.log(x)  # log(0) = -inf: F(0) = 0

        la, lr, lrr = tr(ac), tr(rc), tr(rr)

        def nll(th: Any) -> float:
            mu, s = th[0], math.exp(th[1])
            keep = 1.0 / (1.0 + math.exp(th[2])) if self.never else 1.0  # 1 - p_never
            pa, pr_ = ndtr((la - mu) / s), ndtr((lr - mu) / s)
            ll = np.log(np.clip(keep * (pa - pr_), 1e-300, None)).sum()
            if lrr.size:
                ll += np.log(np.clip(1.0 - keep * ndtr((lrr - mu) / s), 1e-300, None)).sum()
            return float(-ll)

        mid = tr(0.5 * (ac + rc))
        th0 = np.array([float(np.mean(mid)), math.log(max(float(np.std(mid)), 0.05))]
                       + ([math.log(0.1 / 0.9)] if self.never else []))  # fmt: skip
        k = th0.size
        opt = minimize(nll, th0, method="Nelder-Mead",
                       options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000 * k})  # fmt: skip
        th = np.asarray(opt.x, float)
        H = np.zeros((k, k))
        h = 1e-4
        for i in range(k):
            for j in range(k):
                ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
                H[i, j] = (nll(th + ei + ej) - nll(th + ei - ej) - nll(th - ei + ej)
                           + nll(th - ei - ej)) / (4 * h * h)  # fmt: skip
        singular = not (np.isfinite(H).all() and np.linalg.eigvalsh(H).min() > 1e-10)
        if singular:
            warnings.warn("maximum likelihood: Hessian singular (too few rejected gaps to "
                          "identify the spread); standard errors are NaN", RuntimeWarning,
                          stacklevel=2)  # fmt: skip
            cov: Any = np.full((k, k), np.nan)
        else:
            cov = np.linalg.inv(H)
        mu, s = float(th[0]), math.exp(float(th[1]))
        if logn:
            median, mean = math.exp(mu), math.exp(mu + s * s / 2)
            sd = mean * math.sqrt(math.expm1(s * s))
            g_med = np.array([median, 0.0])
            g_mean = np.array([mean, mean * s * s])
        else:
            median = mean = mu
            sd = s
            g_med = g_mean = np.array([1.0, 0.0])
        g_med, g_mean = np.r_[g_med, [0.0] * (k - 2)], np.r_[g_mean, [0.0] * (k - 2)]
        se_med = float(math.sqrt(g_med @ cov @ g_med))
        se_mean = float(math.sqrt(g_mean @ cov @ g_mean))
        return GapEstimate(self.name, median, se_med, details={
            "mu": mu, "sigma": s, "se_mu": float(math.sqrt(cov[0, 0])),
            "se_log_sigma": float(math.sqrt(cov[1, 1])), "mean": mean, "se_mean": se_mean,
            "sd": sd, "loglik": -float(opt.fun), "converged": bool(opt.success),
            "hessian_singular": singular,
            "n_consistent": int(consistent.sum()), "n_inconsistent": int(inconsistent.sum()),
            "n_right_censored": int(use_c.sum()),
            "n_accepted_censored": int((np.isfinite(a) & ps["accepted_censored"]).sum()),
            **({"p_never": 1.0 / (1.0 + math.exp(-float(th[2]))),
                "se_logit_never": float(math.sqrt(cov[2, 2]))} if self.never else {})},
            settings=self.settings)  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"estimator": self.name, **self.settings}


def _design(obs: GapObservations, attributes: Sequence[str], use: Any) -> Any:
    cols = [np.ones(int(use.sum()))] + [obs.column(a)[use].astype(float) for a in attributes]
    X = np.column_stack(cols)
    if not np.isfinite(X).all():
        raise ValueError("attributes contain missing or non-finite values")
    return X


@dataclass
class AcceptanceResult:
    """Estimates of :class:`AcceptanceModel`.

    Attributes:
        link: ``"logit"`` or ``"probit"``.
        names: ``("const", *attributes)``.
        coef, cov, cov_robust: Estimates, inverse observed information and the sandwich
            clustered by subject.
        loglik, loglik_null: Log-likelihood and that of the constant-only model.
        n, n_subjects, n_size_censored: Rows used, subjects, censored rows excluded.
        means: Mean of each attribute over the rows used.
        converged, iterations: Status of Fisher scoring.
    """

    link: str
    names: tuple[str, ...]
    coef: NDArray[np.float64]
    cov: NDArray[np.float64]
    cov_robust: NDArray[np.float64]
    loglik: float
    loglik_null: float
    n: int
    n_subjects: int
    n_size_censored: int
    means: dict[str, float]
    converged: bool
    iterations: int
    kinds: tuple[str, ...] = ("lag", "gap")

    @property
    def se(self) -> NDArray[np.float64]:
        """Standard errors."""
        return np.sqrt(np.diag(self.cov))

    @property
    def se_robust(self) -> NDArray[np.float64]:
        """Standard errors clustered by subject."""
        return np.sqrt(np.diag(self.cov_robust))

    @property
    def rho2(self) -> float:
        """McFadden's ``1 - LL / LL0``."""
        return 1.0 - self.loglik / self.loglik_null

    def _eta(self, X: Any) -> Any:
        return X @ self.coef

    def predict_proba(self, obs: GapObservations) -> NDArray[np.float64]:
        """Acceptance probability of every row of ``obs``."""
        X = _design(obs, self.names[1:], np.ones(len(obs), bool))
        p: NDArray[np.float64] = np.asarray(_cdf(self.link, self._eta(X)), dtype=np.float64)
        return p

    def critical_gap_at(self, p: float = 0.5, at: Mapping[str, float] | None = None,
                        robust: bool = True) -> tuple[float, float]:  # fmt: skip
        """Size with acceptance probability ``p`` (other attributes at ``at``, default their
        means) and its delta-method standard error.
        """  # noqa: D205
        if "size" not in self.names:
            raise ValueError("the model has no 'size' attribute")
        from scipy.special import ndtri

        g = math.log(p / (1 - p)) if self.link == "logit" else float(ndtri(p))
        vals = {**self.means, **dict(at or {})}
        x = np.array([1.0] + [0.0 if n == "size" else float(vals[n]) for n in self.names[1:]])
        js = self.names.index("size")
        bs = float(self.coef[js])
        s = (g - float(x @ self.coef)) / bs
        grad = -x / bs
        grad[js] = -s / bs
        C = self.cov_robust if robust else self.cov
        return float(s), float(math.sqrt(grad @ C @ grad))

    @property
    def critical_gap(self) -> float:
        """Size accepted with probability 0.5 at the mean of the other attributes."""
        return self.critical_gap_at()[0]

    def table(self) -> list[dict[str, float | str]]:
        """Coefficient, errors, z and two-sided p per term."""
        out: list[dict[str, float | str]] = []
        for i, n in enumerate(self.names):
            z = float(self.coef[i] / self.se[i])
            out.append({"name": n, "coef": float(self.coef[i]), "se": float(self.se[i]),
                        "se_robust": float(self.se_robust[i]), "z": z,
                        "p": math.erfc(abs(z) / math.sqrt(2.0))})  # fmt: skip
        return out

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        cg, se = self.critical_gap_at() if "size" in self.names else (float("nan"),) * 2
        return {"method": f"acceptance_{self.link}", "table": self.table(),
                "loglik": self.loglik, "loglik_null": self.loglik_null, "rho2": self.rho2,
                "n": self.n, "n_subjects": self.n_subjects,
                "n_size_censored": self.n_size_censored, "means": self.means,
                "critical_gap": cg, "critical_gap_se": se, "converged": self.converged,
                "iterations": self.iterations, "kinds": list(self.kinds)}  # fmt: skip


def _cdf(link: str, eta: Any) -> Any:
    if link == "logit":
        return 1.0 / (1.0 + np.exp(-eta))
    from scipy.special import ndtr

    return ndtr(eta)


class AcceptanceModel:
    """Binary logit or probit of accepting an offered lag or gap.

    Args:
        attributes: Explanatory columns of :meth:`.GapObservations.column` (an intercept is
            always added); default ``("size",)``.
        link: ``"logit"`` or ``"probit"``.
        kinds: Offers used.
        tol: Convergence when the largest absolute score is below.
        max_iter: Iteration limit.
    """

    name = "logit"
    link_default = "logit"

    def __init__(self, attributes: Sequence[str] = ("size",), link: str | None = None,
                 kinds: Sequence[str] = ("lag", "gap"), tol: float = 1e-9,
                 max_iter: int = 100) -> None:  # fmt: skip
        """Store settings."""
        if isinstance(attributes, str):
            raise TypeError("attributes: give a list, not a string")
        self.attributes, self.kinds = tuple(attributes), tuple(kinds)
        self.link = self.link_default if link is None else str(link)
        if self.link not in ("logit", "probit"):
            raise ValueError("link must be 'logit' or 'probit'")
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.settings = {"attributes": list(self.attributes), "link": self.link,
                         "kinds": list(self.kinds), "tol": self.tol,
                         "max_iter": self.max_iter}  # fmt: skip

    def fit(self, obs: GapObservations) -> AcceptanceResult:
        """Estimate by Fisher scoring; errors from the observed information."""
        from scipy.special import ndtr

        use, n_cens = _usable(obs, self.kinds)
        X = _design(obs, self.attributes, use)
        y = np.asarray(obs.accepted, bool)[use].astype(float)
        if y.min() == y.max():
            raise ValueError("all offers accepted or all rejected")
        if np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError("attributes are collinear (or constant)")
        logit = self.link == "logit"
        b = np.zeros(X.shape[1])
        converged, it = False, 0

        def parts(b: Any) -> tuple[Any, Any, Any, Any]:
            eta = X @ b
            if logit:
                p = 1.0 / (1.0 + np.exp(-eta))
                return p, y - p, p * (1 - p), p * (1 - p)  # p, score weight, Fisher, observed
            p = np.clip(ndtr(eta), 1e-15, 1 - 1e-15)
            phi = np.exp(-0.5 * eta * eta) / math.sqrt(2 * math.pi)
            lam1, lam0 = phi / p, phi / (1 - p)
            sw = np.where(y > 0, lam1, -lam0)
            obs_w = np.where(y > 0, lam1 * (eta + lam1), lam0 * (lam0 - eta))
            return p, sw, phi * phi / (p * (1 - p)), obs_w

        for it in range(1, self.max_iter + 1):  # noqa: B007
            p, sw, fw, _ = parts(b)
            g = X.T @ sw
            if np.max(np.abs(g)) < self.tol:
                converged = True
                break
            b = b + np.linalg.solve(X.T @ (X * fw[:, None]), g)
        p, sw, _, ow = parts(b)
        cov = np.asarray(np.linalg.inv(X.T @ (X * ow[:, None])), float)
        subj = np.unique(np.asarray(obs.subject)[use], return_inverse=True)[1]
        G = int(subj.max()) + 1
        sc = X * sw[:, None]
        per = np.stack([np.bincount(subj, weights=sc[:, j], minlength=G)
                        for j in range(X.shape[1])], 1)  # fmt: skip
        cov_r = np.asarray(cov @ (per.T @ per) @ cov, float)
        ll = float(np.sum(y * np.log(np.clip(p, 1e-300, None))
                          + (1 - y) * np.log(np.clip(1 - p, 1e-300, None))))  # fmt: skip
        ybar = float(y.mean())
        ll0 = float(y.size * (ybar * math.log(ybar) + (1 - ybar) * math.log(1 - ybar)))
        return AcceptanceResult(self.link, ("const", *self.attributes), b, cov, cov_r, ll, ll0,
                                int(y.size), G, n_cens,
                                {a: float(X[:, i + 1].mean()) for i, a in
                                 enumerate(self.attributes)}, converged, it,
                                self.kinds)  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Name and settings."""
        return {"estimator": f"acceptance_{self.link}", **self.settings}


class ProbitAcceptance(AcceptanceModel):
    """:class:`AcceptanceModel` with the probit link by default."""

    name = "probit"
    link_default = "probit"


def acceptance_choice_data(obs: GapObservations, attributes: Sequence[str] = ("size",),
                           kinds: Sequence[str] = ("lag", "gap"),
                           group: str = "subject") -> Any:  # fmt: skip
    """The offers as :class:`.ChoiceData` with alternatives ``accept`` and ``reject``.

    The accept row holds an intercept (``asc_accept``) and the attributes, the reject row zeros
    (its utility is the reference), so a conditional logit on these data equals the binary
    logit of :class:`AcceptanceModel`; the chooser is the subject (``group="subject"``) for
    clustered errors, grouped resampling and panel models.
    """
    from trajflow.behavior.lane_change.choice import ChoiceData

    use, _ = _usable(obs, kinds)
    X = _design(obs, attributes, use)
    n = X.shape[0]
    sit = np.repeat(np.arange(n), 2)
    alt = np.tile(np.array(["accept", "reject"]), n)
    Xl = np.zeros((2 * n, X.shape[1]))
    Xl[0::2] = X
    acc = np.asarray(obs.accepted, bool)[use]
    ch = np.empty(2 * n, bool)
    ch[0::2], ch[1::2] = acc, ~acc
    g = np.repeat(np.asarray(obs.subject)[use] if group == "subject"
                  else np.asarray(obs.group)[use], 2)  # fmt: skip
    t = np.repeat(np.asarray(obs.start, float)[use], 2)
    return ChoiceData(sit, alt, Xl, ("asc_accept", *attributes), ch, g, t, "reject")


def _validate(cls: Any) -> None:
    if not (callable(cls) and hasattr(cls, "fit")):
        raise TypeError("a gap estimator needs fit(observations) -> result")


#: Critical-gap estimators and acceptance models by name; extend with
#: ``GAP_ESTIMATORS.register`` or the entry-point group ``trajflow.gap_estimators``.
GAP_ESTIMATORS: Registry[Any] = Registry("gap estimator", "trajflow.gap_estimators", _validate)
for _c in (Raff, Greenshields, MaximumLikelihood, AcceptanceModel, ProbitAcceptance):
    GAP_ESTIMATORS._builtin(_c.name, _c)
