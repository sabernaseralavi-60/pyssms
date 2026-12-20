r"""Maximum likelihood of one-step transitions, for deterministic and stochastic models.

The observed next speed ``y_k = v_{k+1}`` is modelled given the observed state
``(s_k, v_k, v_{l,k})`` of step ``k`` (local approach, :mod:`.local`), and steps are treated as
independent (a pseudo-likelihood: serial correlation of real errors makes standard errors too
small, which :class:`LikelihoodFit` records):

* a model with a method ``transition_logpdf(v_next, gap, v, v_lead, dt, sigma, params)`` gives
  its own density, for instance :meth:`trajflow.behavior.car_following.Krauss.transition_logpdf`
  (uniform dawdling with the clip at zero, convolved with a normal error of ``sigma``);
* any other model with a local prediction ``m_k`` (:func:`.local.next_speeds`) gets
  ``y_k ~ N(m_k, sigma^2)``: ``sigma`` (m/s) is the one-step speed error, i.e. acceleration
  noise of standard deviation ``sigma / dt`` plus measurement error.

:func:`fit_likelihood` maximises the log-likelihood over the free parameters (scaled to the unit
cube) and ``log sigma`` with bounded L-BFGS-B from several starts and reports the estimates, the
maximised log-likelihood, AIC and BIC (``k`` = free parameters + ``sigma``) and standard errors from
the observed information: the inverse of the Hessian of the negative log-likelihood by central
differences in physical units. A stencil point outside the bounds (an estimate at a bound) or a
Hessian that is not positive definite gives NaN standard errors and is reported. Evaluations are
counted (``n_evals``) but not budgeted: this is estimation, not an optimizer benchmark (use
:class:`~.problem.Problem` with ``metric="nll"`` for budgeted comparisons).

Starts: the model defaults clipped to the bounds and ``screen`` uniform random points from
``seed`` are evaluated, each with ``sigma`` set to the standard deviation of its one-step
residuals (clipped to ``sigma_bounds``); L-BFGS-B runs from the ``starts`` best of them. The
screen matters for maps with a ``min``: Krauss' likelihood in ``tau`` is flat where the safe
speed never binds and changes abruptly where it does, so a local search from one point can stop
far from the maximum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import CarFollowingModel
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.fitting.local import next_speeds, supports_local
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = ["LikelihoodFit", "fit_likelihood", "transition_logpdf", "transition_nll"]

_LOG2PI = float(np.log(2.0 * np.pi))


def _steps(episodes: Sequence[EpisodeData]) -> list[tuple[FloatArray, ...]]:
    out: list[tuple[FloatArray, ...]] = []
    for e in episodes:
        s, v, vl, y = e.gap[:-1], e.v[:-1], e.leader.v[:-1], e.v[1:]
        ok = np.isfinite(s) & np.isfinite(v) & np.isfinite(vl) & np.isfinite(y)
        out.append((s[ok], np.maximum(v[ok], 0.0), vl[ok], y[ok], np.full(int(ok.sum()), e.dt)))
    return out


def _logpdf(model: CarFollowingModel, steps: list[tuple[FloatArray, ...]],
            p: Mapping[str, float], sigma: float) -> FloatArray:  # fmt: skip
    own = getattr(model, "transition_logpdf", None)
    parts = []
    for s, v, vl, y, dts in steps:
        if y.size == 0:
            continue
        dt = float(dts[0])
        if callable(own):
            parts.append(np.asarray(own(y, s, v, vl, dt, sigma, p), dtype=float))
        else:
            z = (y - next_speeds(model, s, v, vl, dt, p)) / sigma
            parts.append(-0.5 * z * z - np.log(sigma) - 0.5 * _LOG2PI)
    return np.concatenate(parts) if parts else np.zeros(0)


def transition_logpdf(model: CarFollowingModel, episodes: Sequence[EpisodeData],
                      params: Mapping[str, float] | None, sigma: float) -> FloatArray:  # fmt: skip
    """Log densities of all valid one-step transitions (see the module docstring).

    Raises:
        ValueError: ``sigma <= 0`` or a model without a local prediction or density.
    """
    if not sigma > 0:
        raise ValueError("sigma must be > 0")
    if not (supports_local(model) or callable(getattr(model, "transition_logpdf", None))):
        raise ValueError(f"{model.name} defines no one-step transition")
    return _logpdf(model, _steps(episodes), model.check(params), float(sigma))


def transition_nll(model: CarFollowingModel, episodes: Sequence[EpisodeData],
                   params: Mapping[str, float] | None, sigma: float) -> float:  # fmt: skip
    """Negative log-likelihood ``-sum log p(y_k)`` (see :func:`transition_logpdf`)."""
    return float(-transition_logpdf(model, episodes, params, sigma).sum())


@dataclass(frozen=True)
class LikelihoodFit(Describable):
    """Result of :func:`fit_likelihood`.

    Attributes:
        model: Model description.
        params: Complete parameter set at the maximum.
        free: Names of the estimated parameters (``"sigma"`` last when estimated).
        estimates: ``{name: value}`` of the estimated parameters and ``sigma``.
        se: Standard errors from the observed information (NaN where not available).
        nll: Minimised negative log-likelihood.
        n: Number of transitions.
        k: Number of estimated quantities.
        aic: ``2 nll + 2 k``.
        bic: ``2 nll + k log n``.
        at_bound: Estimated quantities whose stencil left the bounds.
        hessian_ok: Whether the Hessian was finite and positive definite.
        converged: Whether the best start reported success.
        message: Optimizer message of the best start.
        n_evals: Likelihood evaluations over all starts.
        starts: Number of starts.
        sigma: Error standard deviation (m/s).
        settings: Bounds, fixed values, seed and notes (JSON-serialisable).
    """

    model: dict[str, Any]
    params: dict[str, float]
    free: tuple[str, ...]
    estimates: dict[str, float]
    se: dict[str, float]
    nll: float
    n: int
    k: int
    aic: float
    bic: float
    at_bound: tuple[str, ...]
    hessian_ok: bool
    converged: bool
    message: str
    n_evals: int
    starts: int
    sigma: float
    settings: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (for run records)."""
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items()}  # fmt: skip


def fit_likelihood(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    free: Sequence[str] | None = None,
    fixed: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    sigma: float | None = None,
    sigma_bounds: tuple[float, float] = (1e-3, 5.0),
    starts: int = 5,
    seed: int = 0,
    maxiter: int = 500,
    screen: int | None = None,
) -> LikelihoodFit:
    """Maximum likelihood estimates of ``free`` (and ``sigma``) on ``episodes``.

    Args:
        model: Car-following model with a one-step transition (module docstring).
        episodes: Observed episodes.
        free: Parameters to estimate (default: all).
        fixed: Values of parameters held fixed (others not free take their defaults).
        bounds: Search bounds of free parameters (default: the model's bounds).
        sigma: Fixed error standard deviation (m/s); ``None`` estimates it.
        sigma_bounds: Bounds of ``sigma`` when estimated (m/s).
        starts: Number of local runs (from the best screened points).
        seed: Seed of the screened points.
        maxiter: Iteration limit of each L-BFGS-B run.
        screen: Random points screened before the local runs (default ``20 x`` the number of
            free parameters).
    """
    from scipy.optimize import minimize

    if not (supports_local(model) or callable(getattr(model, "transition_logpdf", None))):
        raise ValueError(f"{model.name} defines no one-step transition")
    names = tuple(free) if free is not None else model.param_names()
    unknown = sorted(set(names) - set(model.param_names()))
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"free must be distinct parameter names of {model.name}; {unknown}")
    fx = dict(fixed or {})
    if set(fx) & set(names):
        raise ValueError(f"parameters both free and fixed: {sorted(set(fx) & set(names))}")
    base = {k: v for k, v in model.check(fx).items() if k not in names}
    mb = model.bounds()
    ub_ = dict(bounds or {})
    if set(ub_) - set(names):
        raise ValueError("bounds given for parameters that are not free: "
                         f"{sorted(set(ub_) - set(names))}")  # fmt: skip
    lo = np.array([float(ub_.get(n, mb[n])[0]) for n in names])
    hi = np.array([float(ub_.get(n, mb[n])[1]) for n in names])
    if not ((lo >= [mb[n][0] for n in names]).all() and (hi <= [mb[n][1] for n in names]).all()
            and (lo < hi).all()):  # fmt: skip
        raise ValueError("bounds must lie inside the model's bounds with lower < upper")
    s_lo, s_hi = (float(b) for b in sigma_bounds)
    if sigma is not None and not sigma > 0:
        raise ValueError("sigma must be > 0")
    if not (0 < s_lo < s_hi):
        raise ValueError("sigma_bounds must satisfy 0 < lower < upper")
    if int(starts) < 1:
        raise ValueError("starts must be >= 1")
    steps = _steps(episodes)
    n_obs = int(sum(st[3].size for st in steps))
    if n_obs == 0:
        raise ValueError("no valid transitions")
    est_sigma = sigma is None
    d = len(names)
    count = [0]

    def params_of(x: FloatArray) -> dict[str, float]:
        return {**base, **{nm: float(v) for nm, v in zip(names, x, strict=True)}}

    def nll_phys(x: FloatArray, sg: float) -> float:
        count[0] += 1
        try:
            val = float(-_logpdf(model, steps, model.check(params_of(x)), sg).sum())
        except ValueError:
            return 1e300
        return val if np.isfinite(val) else 1e300

    def f(z: FloatArray) -> float:
        x = lo + np.clip(z[:d], 0, 1) * (hi - lo)
        sg = float(np.exp(z[d])) if est_sigma else float(sigma)  # type: ignore[arg-type]
        return nll_phys(x, sg)

    rng = np.random.default_rng(seed)
    dflt = model.defaults()
    u0s = [np.clip((np.array([dflt[n] for n in names]) - lo) / (hi - lo), 0, 1)]
    n_screen = 20 * d if screen is None else int(screen)
    if n_screen < 0:
        raise ValueError("screen must be >= 0")
    u0s += [rng.uniform(size=d) for _ in range(n_screen)]
    zb = [(0.0, 1.0)] * d + ([(np.log(s_lo), np.log(s_hi))] if est_sigma else [])
    cands: list[tuple[float, int, FloatArray]] = []
    for u0 in u0s:
        z0 = u0
        if est_sigma:
            x0 = lo + u0 * (hi - lo)
            try:
                res0 = []
                for s_, v_, vl_, y_, dts in steps:
                    if y_.size:
                        res0.append(y_ - next_speeds(model, s_, v_, vl_, float(dts[0]),
                                                     params_of(x0)))  # fmt: skip
                sd = float(np.std(np.concatenate(res0))) if supports_local(model) else 0.1
            except ValueError:
                sd = 0.1
            sd = float(np.clip(sd if np.isfinite(sd) and sd > 0 else 0.1, s_lo, s_hi))
            z0 = np.r_[u0, np.log(sd)]
        cands.append((f(z0), len(cands), z0))
    cands.sort(key=lambda c: (c[0], c[1]))
    best: Any = None
    for _, _, z0 in cands[: int(starts)]:
        r = minimize(f, z0, method="L-BFGS-B", bounds=zb, options={"maxiter": int(maxiter)})
        if best is None or r.fun < best.fun:
            best = r
    zs = np.asarray(best.x, dtype=float)
    x_hat = lo + np.clip(zs[:d], 0, 1) * (hi - lo)
    sg_hat = float(np.exp(zs[d])) if est_sigma else float(sigma)  # type: ignore[arg-type]
    theta = np.r_[x_hat, sg_hat] if est_sigma else x_hat.copy()
    t_lo = np.r_[lo, s_lo] if est_sigma else lo
    t_hi = np.r_[hi, s_hi] if est_sigma else hi
    labels = (*names, "sigma") if est_sigma else names

    def g(th: FloatArray) -> float:
        return nll_phys(th[:d], float(th[d]) if est_sigma else float(sigma))  # type: ignore[arg-type]

    k = theta.size
    h = np.maximum(1e-4 * (t_hi - t_lo), 1e-8)
    if est_sigma:
        h[-1] = 1e-3 * sg_hat  # relative step: sigma may sit close to its lower bound
    bad = (theta - 2 * h < t_lo) | (theta + 2 * h > t_hi)
    hess = np.full((k, k), np.nan)
    f0 = g(theta)
    for i in range(k):
        for j in range(i, k):
            if bad[i] or bad[j]:
                continue
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            if i == j:
                val = (g(theta + ei) - 2 * f0 + g(theta - ei)) / h[i] ** 2
            else:
                val = (g(theta + ei + ej) - g(theta + ei - ej) - g(theta - ei + ej)
                       + g(theta - ei - ej)) / (4 * h[i] * h[j])  # fmt: skip
            hess[i, j] = hess[j, i] = val
    se = np.full(k, np.nan)
    ok_idx = np.flatnonzero(~bad)
    hess_ok = False
    if ok_idx.size:
        sub = hess[np.ix_(ok_idx, ok_idx)]
        if np.isfinite(sub).all() and np.linalg.eigvalsh(0.5 * (sub + sub.T)).min() > 0:
            hess_ok = bool(ok_idx.size == k)
            se[ok_idx] = np.sqrt(np.diag(np.linalg.inv(sub)))
    nll = float(best.fun)
    return LikelihoodFit(
        model.describe() if hasattr(model, "describe") else {"name": model.name},
        model.check(params_of(x_hat)), tuple(labels),
        {lb: float(v) for lb, v in zip(labels, theta, strict=True)},
        {lb: float(v) for lb, v in zip(labels, se, strict=True)},
        nll, n_obs, int(k), 2 * nll + 2 * k, 2 * nll + k * float(np.log(n_obs)),
        tuple(lb for lb, b in zip(labels, bad, strict=True) if b), hess_ok,
        bool(best.success), str(best.message), int(count[0]), int(starts), sg_hat,
        {"bounds": {n: [float(a), float(b)] for n, a, b in zip(names, lo, hi, strict=True)},
         "sigma_bounds": [s_lo, s_hi], "sigma_fixed": not est_sigma, "fixed": base,
         "seed": int(seed), "maxiter": int(maxiter), "screen": n_screen,
         "density": "model transition_logpdf" if callable(getattr(model, "transition_logpdf",
                                                                  None))
         else "normal around the one-step prediction",
         "note": "steps treated as independent (pseudo-likelihood); serial correlation makes "
                 "standard errors too small"},
    )  # fmt: skip
