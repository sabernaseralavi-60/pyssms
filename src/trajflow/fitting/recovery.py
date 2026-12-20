r"""Parameter-recovery studies: effects of measurement and driver estimation errors.

A recovery study simulates a *known* driver behind given leaders, degrades the observation, and
calibrates the model again under one or several approaches, so the bias and spread of the
estimates show what an error does to calibration (Treiber and Kesting, ch. 17).

**Truth** (:func:`recovery_study`): each template episode's observed leader and initial gap and
speed are kept; the follower is simulated with ``truth_params`` by
:func:`~trajflow.behavior.car_following.simulate_platoon` (one follower), optionally with
acceleration noise (``noise``) and driver estimation errors, temporal and multi-anticipation
(``human``, :class:`~trajflow.behavior.car_following.human.HumanDriver`), so the effect of a
driver who misjudges gaps and speeds is studied by calibrating a model without those errors.
A model with a ``seed`` attribute (Krauss) gets a fresh seed per replication.

**Measurement error** (:func:`measurement_error`): independent normal errors of standard
deviation ``sigma_x`` (m) on the follower's front and the leader's rear positions; speeds are
then the central differences of the (optionally centred moving-average smoothed) noisy
positions, the gap their difference and the acceleration the central difference of the speed,
as when speeds are derived from tracked positions. The differencing is applied at every
``sigma_x``, also 0, so the error levels differ only by the noise.

Each replication ``r`` draws two independent streams from ``SeedSequence(seed)`` (truth and
measurement); the same truth is used for every ``sigma_x`` and approach of that replication.
Approaches: ``"global"`` and ``"local"`` (:func:`~.runner.calibrate`; objectives from
``objectives`` or the defaults gap RMSE and next-speed RMSE) and ``"ml"``
(:func:`~.likelihood.fit_likelihood`).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import CarFollowingModel, LeaderInput
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = ["RECOVERY_APPROACHES", "Recovery", "measurement_error", "recovery_study"]

#: Approaches of :func:`recovery_study`.
RECOVERY_APPROACHES = ("global", "local", "ml")


def _smooth(x: FloatArray, w: int) -> FloatArray:
    if w <= 1:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.r_[np.full(pad, x[0]), x, np.full(pad, x[-1])]
    out: FloatArray = np.asarray(np.convolve(xp, k, mode="valid"), dtype=float)
    return out


def measurement_error(episode: EpisodeData, sigma_x: float, seed: Any = None,
                      smooth: int = 1) -> EpisodeData:  # fmt: skip
    """``episode`` observed with position errors (see the module docstring).

    Args:
        episode: The true episode.
        sigma_x: Standard deviation of the position errors (m, ``>= 0``).
        seed: Seed of the errors.
        smooth: Odd window (samples) of a centred moving average of the noisy positions before
            differencing (1: none).
    """
    if not (np.isfinite(sigma_x) and sigma_x >= 0):
        raise ValueError("sigma_x must be finite and >= 0")
    if smooth < 1 or smooth % 2 == 0:
        raise ValueError("smooth must be an odd integer >= 1")
    rng = np.random.default_rng(seed)
    n, dt = episode.v.size, episode.dt
    xf = _smooth(episode.x + sigma_x * rng.standard_normal(n), smooth)
    xl = _smooth(episode.leader.x_rear + sigma_x * rng.standard_normal(n), smooth)
    vf, vl = np.gradient(xf, dt), np.gradient(xl, dt)
    return EpisodeData(episode.episode, episode.follower, LeaderInput(episode.leader.t, xl, vl),
                       xf, vf, xl - xf, np.gradient(vf, dt))  # fmt: skip


@dataclass(frozen=True)
class Recovery(Describable):
    """Rows of a recovery study and their summary.

    Attributes:
        truth: True parameters (complete).
        free: Estimated parameters.
        rows: One per (replication, ``sigma_x``, approach): estimates, objective or nll,
            evaluations.
        settings: Study settings (JSON-serialisable).
    """

    truth: dict[str, float]
    free: tuple[str, ...]
    rows: list[dict[str, Any]]
    settings: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> list[dict[str, Any]]:
        """Per approach, ``sigma_x`` and parameter: mean, bias, relative bias, SD, RMSE."""
        out = []
        keys = sorted({(r["approach"], r["sigma_x"]) for r in self.rows})
        for ap, sx in keys:
            sel = [r for r in self.rows if r["approach"] == ap and r["sigma_x"] == sx]
            for p in self.free:
                est = np.array([r["estimates"][p] for r in sel], dtype=float)
                est = est[np.isfinite(est)]
                tv = self.truth[p]
                if est.size == 0:
                    continue
                bias = float(est.mean() - tv)
                out.append({"approach": ap, "sigma_x": sx, "param": p, "truth": tv,
                            "n": int(est.size), "mean": float(est.mean()), "bias": bias,
                            "rel_bias": bias / tv if tv else float("nan"),
                            "sd": float(est.std(ddof=1)) if est.size > 1 else float("nan"),
                            "rmse": float(np.sqrt(np.mean((est - tv) ** 2)))})  # fmt: skip
        return out


def _truth_episode(model: CarFollowingModel, ep: EpisodeData, params: Mapping[str, float],
                   noise: Any, human: Any, seed: Any) -> EpisodeData:  # fmt: skip
    from trajflow.behavior.car_following.simulation import simulate_platoon

    m = model
    if hasattr(model, "seed"):
        m = copy.copy(model)
        m.seed = int(np.random.default_rng(seed).integers(2**31))
    kw: dict[str, Any] = {"noise": noise, "human": human, "seed": seed}
    if noise is None and human is None:
        kw = {}
    pl = simulate_platoon(m, ep.leader, 1, params=dict(params), gaps=[float(ep.gap[0])],
                          speeds=[ep.v0], **kw)  # fmt: skip
    return EpisodeData(ep.episode, ep.follower, ep.leader, pl.x[:, 1], pl.v[:, 1],
                       pl.gap[:, 0], pl.a[:, 0])  # fmt: skip


def recovery_study(
    model: CarFollowingModel,
    templates: Sequence[EpisodeData],
    truth_params: Mapping[str, float],
    free: Sequence[str],
    sigmas: Sequence[float] = (0.0,),
    approaches: Sequence[str] = ("global", "local"),
    n_rep: int = 5,
    seed: int = 0,
    optimizer: Any = "nelder-mead",
    budget: int = 300,
    objectives: Mapping[str, Any] | None = None,
    noise: Any = None,
    human: Any = None,
    smooth: int = 1,
    ml_starts: int = 3,
) -> Recovery:
    """Recover ``free`` from simulated observations (see the module docstring).

    Args:
        model: Model used both for the truth and for calibration.
        templates: Episodes giving the leaders and initial states.
        truth_params: True parameters (others take the defaults).
        free: Parameters to estimate (the others are fixed at their true values).
        sigmas: Position error levels (m).
        approaches: Subset of :data:`RECOVERY_APPROACHES`.
        n_rep: Replications.
        seed: Seed of the study.
        optimizer: Optimizer of ``"global"`` and ``"local"`` (start from the defaults).
        budget: Evaluations per calibration.
        objectives: ``{approach: objective}`` overriding the defaults.
        noise: Acceleration noise of the truth (:class:`~trajflow.behavior.car_following.Noise`).
        human: Driver extensions of the truth (estimation errors, anticipation).
        smooth: Smoothing window of :func:`measurement_error`.
        ml_starts: Starts of :func:`~.likelihood.fit_likelihood`.
    """
    from trajflow.fitting.likelihood import fit_likelihood
    from trajflow.fitting.runner import calibrate

    bad = sorted(set(approaches) - set(RECOVERY_APPROACHES))
    if bad or not approaches:
        raise ValueError(f"approaches must be a non-empty subset of {RECOVERY_APPROACHES}")
    if n_rep < 1 or not templates:
        raise ValueError("need n_rep >= 1 and at least one template episode")
    truth = model.check(truth_params)
    names = tuple(free)
    fixed = {k: v for k, v in truth.items() if k not in names}
    objs = dict(objectives or {})
    rows = []
    reps = np.random.SeedSequence(seed).spawn(int(n_rep))
    for r, ss in enumerate(reps):
        s_truth, s_meas = ss.spawn(2)
        tseeds = s_truth.spawn(len(templates))
        true_eps = [_truth_episode(model, ep, truth, noise, human, int(ts.generate_state(1)[0]))
                    for ep, ts in zip(templates, tseeds, strict=True)]  # fmt: skip
        mseeds = s_meas.spawn(len(sigmas))
        for sx, ms in zip(sigmas, mseeds, strict=True):
            es = ms.spawn(len(true_eps))
            obs = [measurement_error(e, float(sx), q, smooth)
                   for e, q in zip(true_eps, es, strict=True)]  # fmt: skip
            for ap in approaches:
                if ap == "ml":
                    fit = fit_likelihood(model, obs, free=names, fixed=fixed, starts=ml_starts,
                                         seed=r)  # fmt: skip
                    est = {p: fit.estimates[p] for p in names}
                    rows.append({"rep": r, "sigma_x": float(sx), "approach": ap,
                                 "estimates": est, "value": fit.nll, "value_kind": "nll",
                                 "sigma": fit.sigma, "n_evals": fit.n_evals})  # fmt: skip
                    continue
                res = calibrate(model, obs, objs.get(ap), optimizer, budget, seeds=(r,),
                                free=names, fixed=fixed, init="defaults",
                                approach=ap)  # fmt: skip
                b = res.best
                rows.append({"rep": r, "sigma_x": float(sx), "approach": ap,
                             "estimates": {p: b.best_params[p] for p in names},
                             "value": b.best_value, "value_kind": res.config["objective"]["name"],
                             "n_evals": b.n_evals})  # fmt: skip
    settings = {
        "model": model.describe() if hasattr(model, "describe") else model.name,
        "n_templates": len(templates), "sigmas": [float(s) for s in sigmas],
        "approaches": list(approaches), "n_rep": int(n_rep), "seed": int(seed),
        "optimizer": optimizer if isinstance(optimizer, str) else getattr(optimizer, "name", ""),
        "budget": int(budget), "smooth": int(smooth),
        "noise": None if noise is None else vars(noise).copy(),
        "human": None if human is None else vars(human).copy(),
        "init": "defaults", "fixed": fixed,
    }  # fmt: skip
    return Recovery(truth, names, rows, settings)
