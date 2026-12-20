r"""Headway, spacing and speed distributions; arrival counts; desired speeds.

**Distributions** (:data:`DISTRIBUTIONS`, entry-point group ``trajflow.distributions``). Each
family is a class with a parameter schema (:class:`~trajflow.behavior.car_following.base.Param`),
``logpdf``, ``cdf``, ``sample`` and ``fit`` (closed-form maximum likelihood where it exists,
else numerical maximum likelihood). Built in (Hoogendoorn, ch. 3; Treiber and Kesting 2025,
ch. 5):

======================  ===============================================  ==================
family                  density / definition                             parameters
======================  ===============================================  ==================
exponential             ``lam exp(-lam h)``                              lam
shifted_exponential     ``lam exp(-lam (h - tau))``, ``h >= tau``        lam, tau
erlang                  gamma with integer shape ``k``                   k, lam
gamma                   ``lam^a h^(a-1) exp(-lam h) / Gamma(a)``         a, lam
pearson3                gamma shifted by ``tau`` (``a >= 1``)            a, lam, tau
lognormal               ``ln h ~ N(mu, sigma^2)``                        mu, sigma
normal                  ``N(mu, sd^2)`` (speeds)                         mu, sd
cowan_m3                ``phi`` at ``h0``, else ``h0 + Exp(lam)``        phi, lam, h0
branston                ``phi g + (1 - phi) (g * Exp(lam))``             phi, lam, mu, sigma
buckley                 ``phi g + (1 - phi) c lam exp(-lam h) G(h)``     phi, lam, mu, sigma
======================  ===============================================  ==================

The composite models split the headways into constrained (following) drivers, a fraction
``phi`` with an empty-zone (following-headway) density ``g``, here log-normal with ``mu`` and
``sigma`` (``G`` its distribution function), and free drivers. In Branston's model the free
headway is the empty zone plus an exponential part (the convolution ``g * Exp``); in Buckley's
model it is exponential, restricted to headways longer than the driver's empty zone
(``c = 1 / E[exp(-lam X)]`` normalises it); Cowan's M3 has one empty zone ``h0`` for all
(Hoogendoorn, ch. 3). M3 has a point mass, so it has no likelihood comparable with the others
(its ``aic`` is ``NaN``); it is fitted by the tail method: ``h0`` fixed or the smallest
headway, ``lam = 1 / mean(h - h*)`` over ``h > h*`` and ``1 - phi = (n_{>h*} / n)
exp(lam (h* - h0))``, with a threshold ``h*`` beyond which no vehicle follows (default 4 s,
recorded; check it on the log survival curve).

:func:`fit_distribution` returns a :class:`DistributionFit` (parameters, log-likelihood, AIC,
BIC); :func:`goodness_of_fit` gives the Kolmogorov–Smirnov and Anderson–Darling statistics with
parametric-bootstrap p-values (each replicate refitted, so the estimation is accounted for) and
a chi-square test on equal-count bins (degrees of freedom reduced by the free parameters);
:func:`compare_distributions` fits several families to the same data.

**Arrival counts** (:func:`count_dispersion`): counts per interval, the dispersion index
``I = s^2 / m`` with ``(N - 1) I ~ chi^2_{N-1}`` under Poisson arrivals; under-dispersion points
to a binomial and over-dispersion to a negative binomial count model (moment estimates given).

**Distance headways** (:func:`space_headways`): at given times, the spacing (centre to centre)
and the net gap (minus half of each body length) to the next road user ahead in the same lane,
both inside the observed range of ``s``; users without one are counted, not given a value.

**Desired speeds** (:func:`desired_speeds`): a driver with a time headway below a threshold is
constrained and wants to drive at least as fast as observed, i.e. the observed speed is a right
censored desired speed; free drivers' speeds are exact. The product-limit (Kaplan–Meier)
estimator gives the desired-speed distribution without a parametric form; a parametric family
can be fitted by censored maximum likelihood (Hoogendoorn, ch. 3; Treiber and Kesting 2025,
ch. 5). Both assume non-informative censoring: the speed a constrained driver is held to (set
by the leader) does not depend on that driver's desired speed. The constraint rule is
recorded.

**Dependence** (:func:`headway_dependence`): Spearman correlations of consecutive headways in a
lane (renewal assumption) and of headway with speed, with normal-approximation p-values.

Evaluation of exponential, shifted exponential, log-normal, normal and Cowan M3 is numpy only;
gamma-type families, all numerical fits and the tests need scipy (extra ``fit``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.car_following.base import Param
from trajflow.registry import Registry

__all__ = [
    "DISTRIBUTIONS",
    "Branston",
    "Buckley",
    "CountDispersion",
    "CowanM3",
    "DesiredSpeeds",
    "Distribution",
    "DistributionComparison",
    "DistributionFit",
    "Erlang",
    "Exponential",
    "GOFResult",
    "Gamma",
    "LogNormal",
    "Normal",
    "Pearson3",
    "ShiftedExponential",
    "SpaceHeadways",
    "compare_distributions",
    "count_dispersion",
    "desired_speeds",
    "fit_distribution",
    "goodness_of_fit",
    "headway_dependence",
    "space_headways",
]

FloatArray = NDArray[np.float64]
_TINY = 1e-300


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


_erfc = np.frompyfunc(math.erfc, 1, 1)


def _ncdf(z: ArrayLike) -> FloatArray:
    """Standard normal distribution function (numpy only)."""
    zz = _f(z)
    out: FloatArray = 0.5 * np.asarray(_erfc(-zz / math.sqrt(2)), dtype=float)
    return out


def _lognorm_pdf(x: FloatArray, mu: float, sigma: float) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.log(np.where(x > 0, x, 1.0)) - mu) / sigma
        out: FloatArray = np.where(x > 0, np.exp(-0.5 * z * z) / (x * sigma * math.sqrt(
            2 * math.pi)), 0.0)  # fmt: skip
    return out


def _lognorm_cdf(x: FloatArray, mu: float, sigma: float) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.log(np.where(x > 0, x, 1.0)) - mu) / sigma
    out: FloatArray = np.where(x > 0, _ncdf(z), 0.0)
    return out


# --------------------------------------------------------------------------- families
class Distribution:
    """Base class of distribution families (see the module docstring).

    Subclasses set ``name``, ``params``, ``reference`` and implement :meth:`logpdf`,
    :meth:`cdf` and :meth:`sample`; they may override :meth:`fit` (closed forms),
    :meth:`start` (starting values of the numerical fit) and :meth:`bounds_for` (bounds that
    depend on the data, e.g. a shift below the smallest value).
    """

    name: ClassVar[str] = ""
    params: ClassVar[tuple[Param, ...]] = ()
    reference: ClassVar[str] = ""
    #: ``(lower, upper)`` of the support.
    support: ClassVar[tuple[float, float]] = (0.0, math.inf)
    #: ``False`` for families with point masses (no comparable likelihood).
    has_density: ClassVar[bool] = True

    def __repr__(self) -> str:
        """Family name."""
        return f"{type(self).__name__}()"

    @classmethod
    def param_names(cls) -> tuple[str, ...]:
        """Parameter names in schema order."""
        return tuple(p.name for p in cls.params)

    @classmethod
    def defaults(cls) -> dict[str, float]:
        """Default parameters (illustrative)."""
        return {p.name: p.default for p in cls.params}

    @classmethod
    def bounds(cls) -> dict[str, tuple[float, float]]:
        """``{name: (lower, upper)}``."""
        return {p.name: (p.lower, p.upper) for p in cls.params}

    @classmethod
    def check(cls, params: Mapping[str, float] | None = None) -> dict[str, float]:
        """Complete ``params`` with the defaults and check names and bounds."""
        given = dict(params or {})
        unknown = sorted(set(given) - set(cls.param_names()))
        if unknown:
            raise KeyError(f"{cls.name}: unknown parameters {unknown}; known: {cls.param_names()}")
        out = {**cls.defaults(), **{k: float(v) for k, v in given.items()}}
        for p in cls.params:
            val = out[p.name]
            if not (np.isfinite(val) and p.lower <= val <= p.upper):
                raise ValueError(f"{cls.name}: {p.name} = {val} outside [{p.lower}, {p.upper}]")
        return out

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Log density (of the continuous part for families with point masses)."""
        raise NotImplementedError

    def pdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Density."""
        out: FloatArray = np.exp(self.logpdf(x, params))
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Distribution function."""
        raise NotImplementedError

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """``n`` draws."""
        raise NotImplementedError

    def start(self, x: FloatArray) -> dict[str, float]:
        """Starting values of the numerical fit (default: the defaults)."""
        return self.defaults()

    def bounds_for(self, x: FloatArray) -> dict[str, tuple[float, float]]:
        """Bounds of the numerical fit given the data (default: the schema bounds)."""
        return self.bounds()

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """Maximum-likelihood parameters and the method used (numerical by default)."""
        return _ml(self, _f(x), dict(fixed or {}), **options)

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Name, reference, support and parameter schema."""
        return {"name": cls.name, "reference": cls.reference, "support": list(cls.support),
                "has_density": cls.has_density,
                "params": [{"name": p.name, "unit": p.unit, "default": p.default,
                            "lower": p.lower, "upper": p.upper, "description": p.description}
                           for p in cls.params]}  # fmt: skip


def _rng(seed: int | np.random.Generator) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _ml(dist: Distribution, x: FloatArray, fixed: dict[str, float], *, starts: int = 3,
        seed: int = 0, censored: ArrayLike | None = None) -> tuple[dict[str, float], str]:
    """Numerical (optionally right-censored) maximum likelihood, bounded, multi-start."""
    from scipy.optimize import minimize

    dist.check(fixed)
    free = [p for p in dist.params if p.name not in fixed]
    if not free:
        return dist.check(fixed), "all fixed"
    bd = dist.bounds_for(x)
    lb = np.array([bd[p.name][0] for p in free])
    ub = np.array([bd[p.name][1] for p in free])
    cens = np.zeros(x.size, bool) if censored is None else np.asarray(censored, bool)
    xe, xc = x[~cens], x[cens]

    def full(v: FloatArray) -> dict[str, float]:
        return {**fixed, **{p.name: float(a) for p, a in zip(free, v, strict=True)}}

    def nll(v: FloatArray) -> float:
        try:
            pr = full(np.clip(v, lb, ub))
            ll = float(np.sum(dist.logpdf(xe, pr)))
            if xc.size:
                ll += float(np.sum(np.log(np.clip(1 - dist.cdf(xc, pr), _TINY, None))))
        except (ValueError, FloatingPointError):
            return 1e12
        return -ll / x.size if np.isfinite(ll) else 1e12

    rng = np.random.default_rng(seed)
    s0 = dist.start(x)
    first = np.clip([fixed.get(p.name, s0.get(p.name, p.default)) for p in free], lb, ub)
    cand = [first] + [rng.uniform(lb, ub) for _ in range(max(starts, 1) - 1)]
    best: Any = None
    for c in cand:
        r = minimize(nll, c, method="L-BFGS-B", bounds=list(zip(lb, ub, strict=True)))
        if best is None or r.fun < best.fun:
            best = r
    return dist.check(full(np.clip(best.x, lb, ub))), "numerical ML (L-BFGS-B, multi-start)" + (
        ", right censored" if xc.size else "")


_LAM = Param("lam", "1/s", 0.3, 1e-4, 50.0, "rate")
_TAU = Param("tau", "s", 0.5, 0.0, 20.0, "shift (minimum headway)")


class Exponential(Distribution):
    """Exponential headways (Poisson arrivals)."""

    name = "exponential"
    reference = "Hoogendoorn, ch. 3"
    params = (_LAM,)

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``log lam - lam x`` for ``x >= 0``."""
        p, xx = self.check(params), _f(x)
        out: FloatArray = np.where(xx >= 0, math.log(p["lam"]) - p["lam"] * xx, -np.inf)
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``1 - exp(-lam x)``."""
        p, xx = self.check(params), _f(x)
        out: FloatArray = np.where(xx > 0, -np.expm1(-p["lam"] * np.maximum(xx, 0)), 0.0)
        return out

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Exponential draws."""
        p = self.check(params)
        out: FloatArray = _rng(seed).exponential(1 / p["lam"], n)
        return out

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """``lam = 1 / mean``."""
        if fixed:
            return self.check(fixed), "all fixed"
        return self.check({"lam": 1 / float(np.mean(_f(x)))}), "closed-form ML"


class ShiftedExponential(Distribution):
    """Shifted exponential headways (minimum headway ``tau``)."""

    name = "shifted_exponential"
    reference = "Hoogendoorn, ch. 3"
    params = (_LAM, _TAU)

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``log lam - lam (x - tau)`` for ``x >= tau``."""
        p, xx = self.check(params), _f(x)
        out: FloatArray = np.where(xx >= p["tau"], math.log(p["lam"]) - p["lam"] * (
            xx - p["tau"]), -np.inf)  # fmt: skip
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``1 - exp(-lam (x - tau))``."""
        p, xx = self.check(params), _f(x)
        out: FloatArray = np.where(xx > p["tau"], -np.expm1(-p["lam"] * np.maximum(
            xx - p["tau"], 0)), 0.0)  # fmt: skip
        return out

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Shifted exponential draws."""
        p = self.check(params)
        out: FloatArray = p["tau"] + _rng(seed).exponential(1 / p["lam"], n)
        return out

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """``tau = min`` (unless fixed), ``lam = 1 / (mean - tau)`` (unless fixed)."""
        xx, fx = _f(x), dict(fixed or {})
        tau = fx.get("tau", float(xx.min()))
        lam = fx.get("lam", 1 / max(float(xx.mean()) - tau, 1e-9))
        return self.check({"lam": min(lam, _LAM.upper), "tau": tau}), "closed-form ML"


class Gamma(Distribution):
    """Gamma headways (shape ``a``, rate ``lam``)."""

    name = "gamma"
    reference = "Hoogendoorn, ch. 3"
    params = (Param("a", "-", 2.0, 0.05, 100.0, "shape"), _LAM)

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Gamma log density."""
        p, xx = self.check(params), _f(x)
        a, lam = p["a"], p["lam"]
        with np.errstate(divide="ignore", invalid="ignore"):
            out: FloatArray = np.where(xx > 0, a * math.log(lam) + (a - 1) * np.log(
                np.where(xx > 0, xx, 1.0)) - lam * xx - math.lgamma(a), -np.inf)  # fmt: skip
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Regularised lower incomplete gamma (scipy)."""
        from scipy.special import gammainc

        p, xx = self.check(params), _f(x)
        out: FloatArray = np.where(xx > 0, gammainc(p["a"], p["lam"] * np.maximum(xx, 0)), 0.0)
        return out

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Gamma draws."""
        p = self.check(params)
        out: FloatArray = _rng(seed).gamma(p["a"], 1 / p["lam"], n)
        return out

    def start(self, x: FloatArray) -> dict[str, float]:
        """Moment estimates."""
        m, v = float(x.mean()), float(x.var())
        return {"a": float(np.clip(m * m / max(v, 1e-12), 0.05, 100)),
                "lam": float(np.clip(m / max(v, 1e-12), 1e-4, 50))}  # fmt: skip

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """ML: ``ln a - digamma(a) = ln mean - mean(ln x)``, ``lam = a / mean``."""
        from scipy.optimize import brentq
        from scipy.special import digamma

        xx, fx = _f(x), dict(fixed or {})
        if fx:
            return _ml(self, xx, fx, **options)
        s = math.log(float(xx.mean())) - float(np.mean(np.log(xx)))
        if not s > 0:
            raise ValueError("gamma fit needs non-constant positive data")
        a = brentq(lambda a: math.log(a) - float(digamma(a)) - s, 1e-3, 1e4)
        return self.check({"a": float(np.clip(a, 0.05, 100)),
                           "lam": float(np.clip(a / xx.mean(), 1e-4, 50))}), "ML (score equation)"


class Erlang(Gamma):
    """Erlang headways: gamma with an integer shape ``k``."""

    name = "erlang"
    reference = "Hoogendoorn, ch. 3"
    params = (Param("k", "-", 2.0, 1.0, 50.0, "integer shape"), _LAM)

    @classmethod
    def check(cls, params: Mapping[str, float] | None = None) -> dict[str, float]:
        """As :meth:`Distribution.check`; ``k`` must be an integer."""
        p = super().check(params)
        if p["k"] != round(p["k"]):
            raise ValueError("erlang: k must be an integer")
        return p

    def _g(self, p: Mapping[str, float]) -> dict[str, float]:
        return {"a": p["k"], "lam": p["lam"]}

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Gamma log density with ``a = k``."""
        return Gamma().logpdf(x, self._g(self.check(params)))

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Gamma distribution function with ``a = k``."""
        return Gamma().cdf(x, self._g(self.check(params)))

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Erlang draws."""
        return Gamma().sample(n, self._g(self.check(params)), seed)

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """Profile likelihood over ``k = 1, ..., 50`` with ``lam = k / mean`` (unless fixed)."""
        xx, fx = _f(x), dict(fixed or {})
        ks = [fx["k"]] if "k" in fx else [float(k) for k in range(1, 51)]
        best: tuple[float, dict[str, float]] | None = None
        for k in ks:
            lam = fx.get("lam", float(np.clip(k / xx.mean(), 1e-4, 50)))
            p = self.check({"k": k, "lam": lam})
            ll = float(np.sum(self.logpdf(xx, p)))
            if best is None or ll > best[0]:
                best = (ll, p)
        assert best is not None
        return best[1], "profile ML over integer k"


class Pearson3(Distribution):
    """Pearson type III headways: gamma shifted by ``tau`` (shape ``a >= 1``)."""

    name = "pearson3"
    reference = "Hoogendoorn, ch. 3"
    params = (Param("a", "-", 2.0, 1.0, 100.0, "shape (>= 1: bounded likelihood)"), _LAM,
              _TAU)  # fmt: skip

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Gamma log density of ``x - tau``."""
        p = self.check(params)
        return Gamma().logpdf(_f(x) - p["tau"], {"a": p["a"], "lam": p["lam"]})

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Gamma distribution function of ``x - tau``."""
        p = self.check(params)
        return Gamma().cdf(_f(x) - p["tau"], {"a": p["a"], "lam": p["lam"]})

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Shifted gamma draws."""
        p = self.check(params)
        out: FloatArray = p["tau"] + _rng(seed).gamma(p["a"], 1 / p["lam"], n)
        return out

    def bounds_for(self, x: FloatArray) -> dict[str, tuple[float, float]]:
        """``tau`` below the smallest value."""
        b = self.bounds()
        b["tau"] = (0.0, max(0.0, min(_TAU.upper, float(x.min()) * (1 - 1e-6))))
        return b

    def start(self, x: FloatArray) -> dict[str, float]:
        """Shift half the smallest value, then moments."""
        tau = 0.5 * float(x.min())
        m, v = float(x.mean()) - tau, float(x.var())
        return {"a": float(np.clip(m * m / max(v, 1e-12), 1, 100)),
                "lam": float(np.clip(m / max(v, 1e-12), 1e-4, 50)), "tau": tau}  # fmt: skip


class LogNormal(Distribution):
    """Log-normal headways."""

    name = "lognormal"
    reference = "Hoogendoorn, ch. 3"
    params = (Param("mu", "ln s", 0.7, -10.0, 10.0, "mean of ln h"),
              Param("sigma", "-", 0.6, 0.005, 5.0, "sd of ln h"))  # fmt: skip

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Log-normal log density."""
        p, xx = self.check(params), _f(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            lx = np.log(np.where(xx > 0, xx, 1.0))
            z = (lx - p["mu"]) / p["sigma"]
            out: FloatArray = np.where(xx > 0, -0.5 * z * z - lx - math.log(
                p["sigma"] * math.sqrt(2 * math.pi)), -np.inf)  # fmt: skip
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``Phi((ln x - mu) / sigma)``."""
        p = self.check(params)
        return _lognorm_cdf(_f(x), p["mu"], p["sigma"])

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Log-normal draws."""
        p = self.check(params)
        out: FloatArray = _rng(seed).lognormal(p["mu"], p["sigma"], n)
        return out

    def start(self, x: FloatArray) -> dict[str, float]:
        """Moments of ``ln x``."""
        lx = np.log(x[x > 0])
        return {"mu": float(lx.mean()), "sigma": float(max(lx.std(), 0.005))}

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """Mean and (ML) standard deviation of ``ln x``."""
        xx, fx = _f(x), dict(fixed or {})
        if fx or options.get("censored") is not None:
            return _ml(self, xx, fx, **options)
        return self.check(self.start(xx)), "closed-form ML"


class Normal(Distribution):
    """Normal distribution (for speeds; units of the data)."""

    name = "normal"
    reference = "Hoogendoorn, ch. 3"
    support = (-math.inf, math.inf)
    params = (Param("mu", "x", 25.0, -1e6, 1e6, "mean"),
              Param("sd", "x", 4.0, 1e-9, 1e6, "standard deviation"))  # fmt: skip

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Normal log density."""
        p, xx = self.check(params), _f(x)
        z = (xx - p["mu"]) / p["sd"]
        out: FloatArray = -0.5 * z * z - math.log(p["sd"] * math.sqrt(2 * math.pi))
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``Phi((x - mu) / sd)``."""
        p = self.check(params)
        return _ncdf((_f(x) - p["mu"]) / p["sd"])

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Normal draws."""
        p = self.check(params)
        out: FloatArray = _rng(seed).normal(p["mu"], p["sd"], n)
        return out

    def start(self, x: FloatArray) -> dict[str, float]:
        """Mean and standard deviation."""
        return {"mu": float(x.mean()), "sd": float(max(x.std(), 1e-9))}

    def bounds_for(self, x: FloatArray) -> dict[str, tuple[float, float]]:
        """Bounds around the data (keeps the numerical search scaled)."""
        span = float(np.ptp(x)) + 1.0
        return {"mu": (float(x.min()) - 10 * span, float(x.max()) + 10 * span),
                "sd": (1e-6 * span, 100 * span)}  # fmt: skip

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """Mean and ML standard deviation."""
        xx, fx = _f(x), dict(fixed or {})
        if fx or options.get("censored") is not None:
            return _ml(self, xx, fx, **options)
        return self.check(self.start(xx)), "closed-form ML"


_PHI = Param("phi", "-", 0.5, 0.0, 1.0, "fraction of constrained (following) drivers")


class CowanM3(Distribution):
    """Cowan's M3: constrained drivers at ``h0``, free drivers ``h0 + Exp(lam)``."""

    name = "cowan_m3"
    reference = "Cowan (1975); Hoogendoorn, ch. 3"
    has_density = False
    params = (_PHI, _LAM, Param("h0", "s", 1.0, 0.0, 20.0, "headway of constrained drivers"))

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Log density of the continuous part, ``log((1 - phi) lam) - lam (x - h0)``."""
        p, xx = self.check(params), _f(x)
        c = (1 - p["phi"]) * p["lam"]
        with np.errstate(divide="ignore"):
            out: FloatArray = np.where(xx > p["h0"], math.log(c) - p["lam"] * (xx - p["h0"])
                                       if c > 0 else -np.inf, -np.inf)  # fmt: skip
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``phi + (1 - phi)(1 - exp(-lam (x - h0)))`` for ``x >= h0``, else 0."""
        p, xx = self.check(params), _f(x)
        out: FloatArray = np.where(xx >= p["h0"], p["phi"] + (1 - p["phi"]) * -np.expm1(
            -p["lam"] * np.maximum(xx - p["h0"], 0)), 0.0)  # fmt: skip
        return out

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """``h0`` with probability ``phi``, else ``h0 + Exp(lam)``."""
        p, rng = self.check(params), _rng(seed)
        free = rng.random(n) >= p["phi"]
        out: FloatArray = p["h0"] + np.where(free, rng.exponential(1 / p["lam"], n), 0.0)
        return out

    def fit(self, x: ArrayLike, fixed: Mapping[str, float] | None = None,
            **options: Any) -> tuple[dict[str, float], str]:  # fmt: skip
        """Tail method (module docstring); option ``threshold`` (``h*``, default 4 s)."""
        xx, fx = _f(x), dict(fixed or {})
        h0 = fx.get("h0", float(xx.min()))
        hs = max(float(options.get("threshold", 4.0)), h0)
        tail = xx[xx > hs]
        if tail.size < 2:
            raise ValueError(f"cowan_m3: fewer than 2 headways above the threshold {hs}")
        lam = fx.get("lam", float(np.clip(1 / np.mean(tail - hs), 1e-4, 50)))
        free = min(1.0, tail.size / xx.size * math.exp(lam * (hs - h0)))
        phi = fx.get("phi", 1 - free)
        return self.check({"phi": phi, "lam": lam, "h0": h0}), f"tail method (h* = {hs:g} s)"


class _Composite(Distribution):
    """Composite models with a log-normal empty zone; densities on a fine grid."""

    params = (_PHI, _LAM, Param("mu", "ln s", 0.4, -3.0, 3.0, "mean of ln empty zone"),
              Param("sigma", "-", 0.3, 0.02, 2.0, "sd of ln empty zone"))  # fmt: skip

    def _grid(self, hmax: float, p: Mapping[str, float]) -> tuple[FloatArray, FloatArray,
                                                                   FloatArray]:  # fmt: skip
        """``(h, pdf, cdf)`` on ``[0, hmax]``."""
        raise NotImplementedError

    @staticmethod
    def _step(hmax: float) -> tuple[FloatArray, float]:
        dh = max(0.005, hmax / 20000)
        n = int(math.ceil(hmax / dh)) + 1
        return np.arange(n, dtype=np.float64) * dh, dh

    def logpdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Log density (grid with step at most 5 ms, linear interpolation)."""
        p, xx = self.check(params), _f(x)
        h, f, _ = self._grid(float(np.max(xx, initial=1.0)) + 1.0, p)
        with np.errstate(divide="ignore"):
            out: FloatArray = np.where(xx > 0, np.log(np.clip(np.interp(xx, h, f), 0, None)),
                                       -np.inf)  # fmt: skip
        return out

    def cdf(self, x: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Distribution function (same grid)."""
        p, xx = self.check(params), _f(x)
        h, _, c = self._grid(float(np.max(xx, initial=1.0)) + 1.0, p)
        out: FloatArray = np.where(xx > 0, np.clip(np.interp(xx, h, c), 0, 1), 0.0)
        return out

    def start(self, x: FloatArray) -> dict[str, float]:
        """Empty zone from the short headways, rate from the long ones."""
        q = float(np.quantile(x, 0.25))
        return {"phi": 0.5, "lam": float(np.clip(1 / max(x.mean() - q, 1e-3), 1e-3, 20)),
                "mu": float(np.clip(math.log(max(q, 0.05)), -3, 3)), "sigma": 0.3}  # fmt: skip

    def bounds_for(self, x: FloatArray) -> dict[str, tuple[float, float]]:
        """Rate bounded to 20 /s for the fit (keeps the grid meaningful)."""
        b = self.bounds()
        b["lam"] = (1e-4, 20.0)
        return b


class Branston(_Composite):
    """Branston's composite model: free headway = empty zone + exponential part."""

    name = "branston"
    reference = "Branston (1976); Hoogendoorn, ch. 3"

    def _grid(self, hmax: float, p: Mapping[str, float]) -> tuple[FloatArray, FloatArray,
                                                                   FloatArray]:  # fmt: skip
        h, dh = self._step(hmax)
        g = _lognorm_pdf(h, p["mu"], p["sigma"])
        big = _lognorm_cdf(h, p["mu"], p["sigma"])
        lam = p["lam"]
        # C(h) = int_0^h g(e) exp(-lam (h - e)) de, by blocks with lam * block <= 30
        c = np.zeros(h.size)
        m = max(1, int(30 / (lam * dh)))
        carry, a = 0.0, 0
        while a < h.size - 1:
            b = min(a + m, h.size - 1)
            hh = h[a:b + 1] - h[a]
            w = g[a:b + 1] * np.exp(lam * hh)
            integ = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dh)])
            c[a:b + 1] = np.exp(-lam * hh) * (carry + integ)
            carry, a = float(c[b]), b
        phi = p["phi"]
        pdf = phi * g + (1 - phi) * lam * c
        cdf = phi * big + (1 - phi) * (big - c)
        return h, pdf, cdf

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Empty zone plus, for free drivers, an exponential part."""
        p, rng = self.check(params), _rng(seed)
        x = rng.lognormal(p["mu"], p["sigma"], n)
        free = rng.random(n) >= p["phi"]
        out: FloatArray = x + np.where(free, rng.exponential(1 / p["lam"], n), 0.0)
        return out


class Buckley(_Composite):
    """Buckley's semi-random model: free headways exponential, longer than the empty zone."""

    name = "buckley"
    reference = "Buckley (1968); Hoogendoorn, ch. 3"

    def _grid(self, hmax: float, p: Mapping[str, float]) -> tuple[FloatArray, FloatArray,
                                                                   FloatArray]:  # fmt: skip
        lam = p["lam"]
        h, dh = self._step(hmax)
        g = _lognorm_pdf(h, p["mu"], p["sigma"])
        big = _lognorm_cdf(h, p["mu"], p["sigma"])
        ff = lam * np.exp(-lam * h) * big
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (ff[1:] + ff[:-1]) * dh)])
        # normaliser E[exp(-lam X)], X log-normal (Gauss-Hermite, 80 nodes)
        z, w = np.polynomial.hermite_e.hermegauss(80)
        norm = float(np.sum(w * np.exp(-lam * np.exp(p["mu"] + p["sigma"] * z)))
                     / math.sqrt(2 * math.pi))  # fmt: skip
        phi = p["phi"]
        return h, phi * g + (1 - phi) * ff / norm, phi * big + (1 - phi) * cum / norm

    def sample(self, n: int, params: Mapping[str, float] | None = None,
               seed: int | np.random.Generator = 0) -> FloatArray:  # fmt: skip
        """Constrained: the empty zone; free: ``Exp(lam)`` accepted when above an empty zone."""
        p, rng = self.check(params), _rng(seed)
        out = rng.lognormal(p["mu"], p["sigma"], n)
        free = np.flatnonzero(rng.random(n) >= p["phi"])
        got: list[FloatArray] = []
        need = free.size
        while need > 0:
            u = rng.exponential(1 / p["lam"], 2 * need + 16)
            x = rng.lognormal(p["mu"], p["sigma"], u.size)
            acc = u[u > x]
            got.append(acc[:need])
            need -= min(need, acc.size)
        if free.size:
            out[free] = np.concatenate(got)[:free.size]
        res: FloatArray = out
        return res


def _validate(cls: Any) -> None:
    if not callable(cls):
        raise TypeError("a distribution must be a class (called without arguments)")
    params = getattr(cls, "params", None)
    if not (isinstance(params, tuple) and params and all(isinstance(p, Param) for p in params)):
        raise TypeError("a distribution needs a non-empty tuple 'params' of Param")
    for m in ("logpdf", "cdf", "sample", "fit"):
        if not callable(getattr(cls, m, None)):
            raise TypeError(f"a distribution needs {m}()")


#: Distribution families by name; extend with ``DISTRIBUTIONS.register`` or the entry-point
#: group ``trajflow.distributions`` (conformance: :func:`trajflow.testing.check_distribution`).
DISTRIBUTIONS: Registry[Any] = Registry("distribution", "trajflow.distributions", _validate)
for _c in (Exponential, ShiftedExponential, Erlang, Gamma, Pearson3, LogNormal, Normal, CowanM3,
           Branston, Buckley):  # fmt: skip
    DISTRIBUTIONS._builtin(_c.name, _c)


def _dist(model: Any) -> Any:
    if isinstance(model, str):
        return DISTRIBUTIONS[model]()
    return model() if isinstance(model, type) else model


def _clean(x: ArrayLike, dist: Any) -> tuple[FloatArray, int]:
    xx = _f(x).ravel()
    lo, hi = dist.support
    ok = np.isfinite(xx) & (xx > lo if lo == 0 else xx >= lo) & (xx <= hi)
    return xx[ok], int((~ok).sum())


# --------------------------------------------------------------------------- fitting
@dataclass(frozen=True, eq=False)
class DistributionFit:
    """A fitted distribution.

    Attributes:
        model: Family name.
        params: Fitted (and fixed) parameters.
        n: Values used.
        n_excluded: Values left out (non-finite or outside the support).
        loglik: Log-likelihood (``NaN`` for families with point masses).
        aic: ``2 k - 2 loglik`` (``k`` free parameters).
        bic: ``k ln n - 2 loglik``.
        method: Estimation method.
        settings: Fixed parameters and options.
    """

    model: str
    params: dict[str, float]
    n: int
    n_excluded: int
    loglik: float
    aic: float
    bic: float
    method: str
    settings: dict[str, Any] = field(default_factory=dict)
    _dist: Any = field(default=None, repr=False)

    @property
    def distribution(self) -> Any:
        """The family object."""
        return self._dist if self._dist is not None else _dist(self.model)

    def cdf(self, x: ArrayLike) -> FloatArray:
        """Fitted distribution function."""
        out: FloatArray = self.distribution.cdf(x, self.params)
        return out

    def pdf(self, x: ArrayLike) -> FloatArray:
        """Fitted density."""
        out: FloatArray = self.distribution.pdf(x, self.params)
        return out

    def sample(self, n: int, seed: int | np.random.Generator = 0) -> FloatArray:
        """Draws from the fitted distribution."""
        out: FloatArray = self.distribution.sample(n, self.params, seed)
        return out

    def describe(self) -> dict[str, Any]:
        """All values."""
        return {"model": self.model, "params": self.params, "n": self.n,
                "n_excluded": self.n_excluded, "loglik": self.loglik, "aic": self.aic,
                "bic": self.bic, "method": self.method, "settings": self.settings}  # fmt: skip


def fit_distribution(x: ArrayLike, model: Any, *, fixed: Mapping[str, float] | None = None,
                     **options: Any) -> DistributionFit:  # fmt: skip
    """Fit ``model`` (name in :data:`DISTRIBUTIONS`, class or instance) to ``x``.

    Args:
        x: Values (e.g. :attr:`.SingleVehicleData.headway`); non-finite values and values
            outside the support are excluded and counted.
        model: The family.
        fixed: Parameters held fixed.
        **options: Passed to the family's ``fit`` (e.g. ``threshold`` of ``cowan_m3``,
            ``starts`` and ``seed`` of numerical fits).
    """
    d = _dist(model)
    xx, n_ex = _clean(x, d)
    fx = dict(fixed or {})
    k = len(d.params) - len(fx)
    if xx.size < max(k, 1) + 1:
        raise ValueError(f"too few usable values ({xx.size}) for {d.name}")
    params, method = d.fit(xx, fx, **options)
    if d.has_density:
        ll = float(np.sum(d.logpdf(xx, params)))
        aic, bic = 2 * k - 2 * ll, k * math.log(xx.size) - 2 * ll
    else:
        ll = aic = bic = math.nan
    return DistributionFit(d.name, params, int(xx.size), n_ex, ll, aic, bic, method,
                           {"fixed": fx, "options": dict(options)}, d)  # fmt: skip


@dataclass(frozen=True, eq=False)
class GOFResult:
    """Goodness of fit of a :class:`DistributionFit` to data.

    Attributes:
        model: Family name.
        n: Values tested.
        ks: Kolmogorov–Smirnov statistic.
        ks_p: Its parametric-bootstrap p-value (``NaN`` without bootstrap).
        ad: Anderson–Darling statistic.
        ad_p: Its parametric-bootstrap p-value.
        chi2: Chi-square statistic on equal-count bins.
        chi2_df: Degrees of freedom (bins - 1 - free parameters).
        chi2_p: Chi-square p-value.
        n_boot: Replicates requested.
        n_failed: Replicates whose refit failed.
        settings: Options.
    """

    model: str
    n: int
    ks: float
    ks_p: float
    ad: float
    ad_p: float
    chi2: float
    chi2_df: int
    chi2_p: float
    n_boot: int
    n_failed: int
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """All values."""
        return {k: getattr(self, k) for k in ("model", "n", "ks", "ks_p", "ad", "ad_p", "chi2",
                                              "chi2_df", "chi2_p", "n_boot", "n_failed",
                                              "settings")}  # fmt: skip


def _ks_ad(x: FloatArray, cdf: FloatArray) -> tuple[float, float]:
    n = x.size
    o = np.argsort(x)
    f = np.clip(cdf[o], 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    ks = float(max(np.max(i / n - f), np.max(f - (i - 1) / n)))
    ad = float(-n - np.sum((2 * i - 1) * (np.log(f) + np.log(1 - f[::-1]))) / n)
    return ks, ad


def goodness_of_fit(fit: DistributionFit, x: ArrayLike, *, n_boot: int = 199, bins: int = 10,
                    seed: int = 0) -> GOFResult:  # fmt: skip
    """KS and AD with parametric-bootstrap p-values, and a chi-square test (module docstring).

    Args:
        fit: The fit (its fixed parameters and options are reused for every refit).
        x: The data it was fitted to.
        n_boot: Bootstrap replicates (0: statistics only).
        bins: Equal-count bins of the chi-square test (from the data's quantiles).
        seed: Seed of the replicates.
    """
    from scipy.stats import chi2 as chi2_dist

    d = fit.distribution
    xx, _ = _clean(x, d)
    ks, ad = _ks_ad(xx, fit.cdf(xx))
    edges = np.unique(np.quantile(xx, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]
    obs = np.bincount(np.searchsorted(inner, xx, side="right"), minlength=inner.size + 1)
    cdf_e = np.concatenate([[0.0], fit.cdf(inner), [1.0]])
    exp_ = xx.size * np.diff(cdf_e)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = float(np.sum(np.where(exp_ > 0, (obs - exp_) ** 2 / exp_, 0.0)))
    k = len(d.params) - len(fit.settings.get("fixed", {}))
    df = int(obs.size - 1 - k)
    p_chi = float(chi2_dist.sf(stat, df)) if df > 0 else math.nan
    rng = np.random.default_rng(seed)
    ks_b, ad_b, failed = [], [], 0
    fx, opts = fit.settings.get("fixed", {}), fit.settings.get("options", {})
    for _ in range(n_boot):
        y = d.sample(xx.size, fit.params, rng)
        try:
            pr, _m = d.fit(y, fx, **opts)
        except (ValueError, RuntimeError, FloatingPointError):
            failed += 1
            continue
        a, b = _ks_ad(y, d.cdf(y, pr))
        ks_b.append(a)
        ad_b.append(b)
    nb = len(ks_b)
    ks_p = (1 + sum(v >= ks for v in ks_b)) / (nb + 1) if nb else math.nan
    ad_p = (1 + sum(v >= ad for v in ad_b)) / (nb + 1) if nb else math.nan
    return GOFResult(fit.model, int(xx.size), ks, float(ks_p), ad, float(ad_p), stat, df, p_chi,
                     n_boot, failed, {"bins": int(obs.size), "seed": seed,
                                      "bootstrap": "parametric, refitted per replicate"})


@dataclass(frozen=True, eq=False)
class DistributionComparison:
    """Several families fitted to the same data.

    Attributes:
        rows: One dict per family (``model``, ``k``, ``loglik``, ``aic``, ``bic``, ``ks``,
            ``ks_p``, ``params``, ``error``), sorted by AIC (families without a likelihood
            and failures last).
        fits: Fits by family name.
        n: Values used.
    """

    rows: list[dict[str, Any]]
    fits: dict[str, DistributionFit]
    n: int

    @property
    def best(self) -> str | None:
        """Family with the smallest AIC."""
        ok = [r for r in self.rows if math.isfinite(r["aic"])]
        return str(ok[0]["model"]) if ok else None

    def describe(self) -> dict[str, Any]:
        """Rows and the best family."""
        return {"n": self.n, "best_aic": self.best, "rows": self.rows}


def compare_distributions(x: ArrayLike, models: Sequence[Any] = ("exponential",
                          "shifted_exponential", "gamma", "lognormal", "pearson3", "branston"),
                          *, n_boot: int = 0, seed: int = 0,
                          options: Mapping[str, Mapping[str, Any]] | None = None
                          ) -> DistributionComparison:  # fmt: skip
    """Fit each family in ``models`` to ``x``; optional bootstrap KS p-values.

    ``options`` maps a family name to the keyword arguments of :func:`fit_distribution` (e.g.
    ``{"cowan_m3": {"threshold": 5.0}}``). A family that fails is kept with its error.
    """
    rows: list[dict[str, Any]] = []
    fits: dict[str, DistributionFit] = {}
    n = 0
    for m in models:
        d = _dist(m)
        try:
            f = fit_distribution(x, d, **dict((options or {}).get(d.name, {})))
            g = goodness_of_fit(f, x, n_boot=n_boot, seed=seed)
        except (ValueError, RuntimeError) as e:
            rows.append({"model": d.name, "k": len(d.params), "loglik": math.nan,
                         "aic": math.nan, "bic": math.nan, "ks": math.nan, "ks_p": math.nan,
                         "params": {}, "error": str(e)})  # fmt: skip
            continue
        fits[d.name], n = f, f.n
        rows.append({"model": d.name, "k": len(d.params) - len(f.settings["fixed"]),
                     "loglik": f.loglik, "aic": f.aic, "bic": f.bic, "ks": g.ks,
                     "ks_p": g.ks_p, "params": f.params, "error": None})  # fmt: skip
    rows.sort(key=lambda r: (not math.isfinite(r["aic"]), r["aic"] if math.isfinite(r["aic"])
                             else 0.0, r["error"] is not None))  # fmt: skip
    return DistributionComparison(rows, fits, n)


# --------------------------------------------------------------------------- counts
@dataclass(frozen=True, eq=False)
class CountDispersion:
    """Counts of arrivals per interval and their dispersion.

    Attributes:
        counts: Arrivals per interval.
        interval: Interval length (s).
        mean: Mean count.
        variance: Count variance (ddof 1).
        index: ``variance / mean``.
        p_over: P-value against over-dispersion (``chi2`` upper tail).
        p_under: P-value against under-dispersion (lower tail).
        suggestion: ``"poisson"``, ``"binomial"`` or ``"negative_binomial"`` at ``alpha``.
        moments: Moment estimates of the suggested count model.
        settings: Options.
    """

    counts: NDArray[np.int64]
    interval: float
    mean: float
    variance: float
    index: float
    p_over: float
    p_under: float
    suggestion: str
    moments: dict[str, float]
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Everything but the counts."""
        return {"n_intervals": int(self.counts.size), "interval": self.interval,
                "mean": self.mean, "variance": self.variance, "index": self.index,
                "p_over": self.p_over, "p_under": self.p_under, "suggestion": self.suggestion,
                "moments": self.moments, "settings": self.settings}  # fmt: skip


def count_dispersion(times: ArrayLike, interval: float, *, start: float | None = None,
                     end: float | None = None, alpha: float = 0.05) -> CountDispersion:
    """Dispersion of arrival counts per interval (module docstring).

    Args:
        times: Arrival (passage) times (s), e.g. :attr:`.SingleVehicleData.t` of one lane.
        interval: Interval length (s).
        start: First interval start (default: the first time).
        end: End of the last complete interval (default: the last time).
        alpha: Level of the two one-sided tests.
    """
    from scipy.stats import chi2

    t = np.sort(_f(times)[np.isfinite(_f(times))])
    if not interval > 0 or t.size == 0:
        raise ValueError("need interval > 0 and at least one time")
    t0 = float(t[0]) if start is None else float(start)
    t1 = float(t[-1]) if end is None else float(end)
    nb = int(math.floor((t1 - t0) / interval + 1e-9))
    if nb < 2:
        raise ValueError("need at least two complete intervals")
    k = np.floor((t - t0) / interval).astype(np.int64)
    c = np.bincount(k[(k >= 0) & (k < nb)], minlength=nb).astype(np.int64)
    m, v = float(c.mean()), float(c.var(ddof=1))
    idx = v / m if m > 0 else math.nan
    stat = (nb - 1) * idx
    p_over, p_under = float(chi2.sf(stat, nb - 1)), float(chi2.cdf(stat, nb - 1))
    if p_under < alpha and v < m:
        sug, mom = "binomial", {"p": 1 - v / m, "n": m / (1 - v / m)}
    elif p_over < alpha and v > m:
        sug, mom = "negative_binomial", {"p": m / v, "r": m * m / (v - m)}
    else:
        sug, mom = "poisson", {"rate": m / interval}
    return CountDispersion(c, float(interval), m, v, idx, p_over, p_under, sug, mom,
                           {"start": t0, "alpha": alpha,
                            "test": "(N - 1) s^2 / m ~ chi2(N - 1)"})  # fmt: skip


# --------------------------------------------------------------------------- spacing
@dataclass(frozen=True, eq=False)
class SpaceHeadways:
    """Distance headways at given times (one row per user with a leader in its lane).

    Attributes:
        t: Time (s).
        uid: Follower.
        leader: Road user ahead in the same lane.
        lane: Lane (``-1`` without a lane column).
        s: Follower's ``s`` (m).
        spacing: ``s_leader - s`` (centre to centre, m).
        gap: ``spacing - (L + L_leader) / 2`` (m).
        speed: Follower's ``ds/dt`` (m/s).
        leader_speed: Leader's ``ds/dt`` (m/s).
        n_without_leader: Users inside the range with nobody ahead in their lane.
        settings: Options.
    """

    t: FloatArray
    uid: NDArray[np.int64]
    leader: NDArray[np.int64]
    lane: NDArray[np.int64]
    s: FloatArray
    spacing: FloatArray
    gap: FloatArray
    speed: FloatArray
    leader_speed: FloatArray
    n_without_leader: int
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of spacings."""
        return int(self.t.size)

    def describe(self) -> dict[str, Any]:
        """Counts, mean spacing and gap per lane."""
        per: dict[str, dict[str, float]] = {}
        for g in np.unique(self.lane):
            m = self.lane == g
            per[str(int(g))] = {"n": int(m.sum()), "mean_spacing": float(self.spacing[m].mean()),
                                "mean_gap": float(self.gap[m].mean())}  # fmt: skip
        return {"n": len(self), "n_without_leader": self.n_without_leader, "per_lane": per,
                "settings": self.settings}  # fmt: skip


def space_headways(traj: Any, times: ArrayLike, *, road: Any = None, s_column: str = "s",
                   lane_column: str | None = None, lanes: Sequence[int] | None = None,
                   s_lo: float = -math.inf, s_hi: float = math.inf,
                   uids: ArrayLike | None = None, kinds: Sequence[str] | None = None,
                   max_gap: float | None = None) -> SpaceHeadways:  # fmt: skip
    """Distance headways of ``traj`` at ``times`` (module docstring).

    Positions are interpolated linearly between samples (the segment around each time); the
    lane of a user is that of the segment's first sample; only users in ``[s_lo, s_hi)``
    count, as followers and as leaders. Options as in :func:`.snapshot`.
    """
    from trajflow.flow.edie import _road_s, _segments

    sg = _segments(traj, _road_s(traj, road, s_column), lane_column, lanes, uids, kinds, max_gap)
    u_all, first = np.unique(np.asarray(traj.uid), return_index=True)
    ln_all = np.asarray(traj.length, float)[first]
    out: dict[str, list[Any]] = {k: [] for k in ("t", "uid", "leader", "lane", "s", "sp", "gap",
                                                 "v", "vl")}  # fmt: skip
    alone = 0
    for t in np.atleast_1d(_f(times)):
        on = (sg["ta"] <= t) & (t < sg["tb"])
        dt = sg["tb"][on] - sg["ta"][on]
        s = sg["sa"][on] + (t - sg["ta"][on]) / dt * (sg["sb"][on] - sg["sa"][on])
        v = (sg["sb"][on] - sg["sa"][on]) / dt
        uid, lane = sg["uid"][on], sg["lane"][on]
        ins = (s >= s_lo) & (s < s_hi)
        s, v, uid, lane = s[ins], v[ins], uid[ins], lane[ins]
        o = np.lexsort((-s, lane))
        s, v, uid, lane = s[o], v[o], uid[o], lane[o]
        same = np.r_[False, lane[1:] == lane[:-1]]  # row i has a leader at row i - 1
        alone += int((~same).sum())
        i = np.flatnonzero(same)
        lf = ln_all[np.searchsorted(u_all, uid[i])]
        ll = ln_all[np.searchsorted(u_all, uid[i - 1])]
        for key, val in (("t", np.full(i.size, t)), ("uid", uid[i]), ("leader", uid[i - 1]),
                         ("lane", lane[i]), ("s", s[i]), ("sp", s[i - 1] - s[i]),
                         ("gap", s[i - 1] - s[i] - 0.5 * (lf + ll)), ("v", v[i]),
                         ("vl", v[i - 1])):  # fmt: skip
            out[key].append(val)
    c = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    return SpaceHeadways(c["t"].astype(float), c["uid"].astype(np.int64),
                         c["leader"].astype(np.int64), c["lane"].astype(np.int64),
                         c["s"].astype(float), c["sp"].astype(float), c["gap"].astype(float),
                         c["v"].astype(float), c["vl"].astype(float), alone,
                         {"times": int(np.atleast_1d(_f(times)).size), "s_lo": s_lo,
                          "s_hi": s_hi, "lane_column": lane_column, "s_column": s_column,
                          "road": road is not None, "reference_point": "body centre",
                          "interpolation": "linear"})  # fmt: skip


# --------------------------------------------------------------------------- desired speeds
@dataclass(frozen=True, eq=False)
class DesiredSpeeds:
    """Desired-speed distribution from free (exact) and constrained (censored) speeds.

    Attributes:
        speed: Distinct speeds of free drivers (the product-limit jumps, m/s).
        survival: ``P(desired > speed)`` just after each jump.
        n_free: Free drivers (exact observations).
        n_constrained: Constrained drivers (right censored).
        n_excluded: Passages without a headway (first in a lane) or a finite speed.
        fit: Parametric censored fit (``None`` unless a family was given).
        settings: The constraint rule.
    """

    speed: FloatArray
    survival: FloatArray
    n_free: int
    n_constrained: int
    n_excluded: int
    fit: DistributionFit | None
    settings: dict[str, Any] = field(default_factory=dict)

    def cdf(self, v: ArrayLike) -> FloatArray:
        """Product-limit distribution function at ``v`` (right-continuous step function)."""
        i = np.searchsorted(self.speed, _f(v), side="right")
        s = np.concatenate([[1.0], self.survival])
        out: FloatArray = 1 - s[i]
        return out

    def quantile(self, p: float) -> float:
        """Smallest jump with ``cdf >= p`` (``NaN`` beyond the estimate's reach)."""
        c = 1 - self.survival
        i = int(np.searchsorted(c, p - 1e-12, side="left"))
        return float(self.speed[i]) if i < self.speed.size else math.nan

    def describe(self) -> dict[str, Any]:
        """Counts, quartiles and the fit."""
        return {"n_free": self.n_free, "n_constrained": self.n_constrained,
                "n_excluded": self.n_excluded,
                "quartiles": [self.quantile(q) for q in (0.25, 0.5, 0.75)],
                "survival_at_largest": float(self.survival[-1]) if self.survival.size
                else math.nan, "fit": self.fit.describe() if self.fit else None,
                "settings": self.settings}  # fmt: skip


def _product_limit(v: FloatArray, event: NDArray[np.bool_]) -> tuple[FloatArray, FloatArray]:
    u = np.unique(v[event])
    vs = np.sort(v)
    at_risk = vs.size - np.searchsorted(vs, u, side="left")
    ve = np.sort(v[event])
    d = np.searchsorted(ve, u, side="right") - np.searchsorted(ve, u, side="left")
    surv: FloatArray = np.cumprod(1 - d / at_risk)
    return u, surv


def desired_speeds(data: Any, *, threshold: float = 5.0, constrained: ArrayLike | None = None,
                   model: Any = None, **fit_options: Any) -> DesiredSpeeds:  # fmt: skip
    """Desired speeds from :class:`.SingleVehicleData` (module docstring).

    Args:
        data: Single-vehicle data (``speed`` and ``headway``), or an array of speeds when
            ``constrained`` is given.
        threshold: A driver with time headway ``< threshold`` (s) is constrained.
        constrained: Explicit flags (replaces the headway rule).
        model: Family for a censored parametric fit (e.g. ``"normal"``, ``"lognormal"``).
        **fit_options: Passed to the numerical fit.
    """
    if constrained is None:
        v, h = _f(data.speed), _f(data.headway)
        ok = np.isfinite(v) & np.isfinite(h)
        cons = h < threshold
        rule: dict[str, Any] = {"rule": "time headway below threshold", "threshold": threshold}
    else:
        v = _f(getattr(data, "speed", data))
        cons = np.asarray(constrained, bool)
        ok = np.isfinite(v)
        rule = {"rule": "given flags"}
    v, cons = v[ok], cons[ok]
    if not np.any(~cons):
        raise ValueError("no free drivers")
    u, surv = _product_limit(v, ~cons)
    fit = None
    if model is not None:
        d = _dist(model)
        params, method = _ml(d, v, {}, censored=cons, **fit_options)
        ll = float(np.sum(d.logpdf(v[~cons], params)) + np.sum(np.log(np.clip(
            1 - d.cdf(v[cons], params), _TINY, None))))  # fmt: skip
        k = len(d.params)
        fit = DistributionFit(d.name, params, int(v.size), int((~ok).sum()), ll, 2 * k - 2 * ll,
                              k * math.log(v.size) - 2 * ll, method,
                              {"fixed": {}, "options": dict(fit_options), "censored":
                               int(cons.sum())}, d)  # fmt: skip
    return DesiredSpeeds(u, surv, int((~cons).sum()), int(cons.sum()), int((~ok).sum()), fit,
                         {**rule, "estimator": "product limit (Kaplan-Meier), constrained "
                          "speeds right censored"})  # fmt: skip


# --------------------------------------------------------------------------- dependence
def _rank(a: FloatArray) -> FloatArray:
    o = np.argsort(a, kind="mergesort")
    r = np.empty(a.size)
    r[o] = np.arange(1, a.size + 1)
    sa = a[o]
    i = 0
    while i < a.size:  # average ranks of ties
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return r


def _spearman(a: FloatArray, b: FloatArray) -> dict[str, float]:
    n = a.size
    if n < 4:
        return {"rho": math.nan, "p": math.nan, "n": n}
    ra, rb = _rank(a), _rank(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    z = abs(rho) * math.sqrt(n - 1)
    return {"rho": rho, "p": math.erfc(z / math.sqrt(2)), "n": n}


def headway_dependence(data: Any, max_lag: int = 3) -> dict[str, Any]:
    """Spearman correlations of consecutive headways (lags ``1..max_lag``, within lanes) and of
    headway with speed, from :class:`.SingleVehicleData` (normal-approximation p-values).
    """  # noqa: D205
    h, v, lane = _f(data.headway), _f(data.speed), np.asarray(data.lane)
    lags: dict[str, dict[str, float]] = {}
    for k in range(1, max_lag + 1):
        a, b = h[:-k], h[k:]
        m = (lane[:-k] == lane[k:]) & np.isfinite(a) & np.isfinite(b)
        lags[str(k)] = _spearman(a[m], b[m])
    m = np.isfinite(h) & np.isfinite(v)
    return {"lag": lags, "headway_speed": _spearman(h[m], v[m]),
            "settings": {"correlation": "Spearman", "p_value": "normal approximation",
                         "pairs": "same lane, consecutive passages"}}  # fmt: skip
