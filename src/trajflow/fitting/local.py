r"""Local (one-step) predictions of car-following models from the observed state.

Global calibration (:class:`~.problem.Problem` with ``approach="global"``) simulates the follower
over the whole episode against its observed leader, so errors accumulate along the trajectory.
Local calibration (Treiber and Kesting, *Traffic Flow Dynamics*, ch. 17) predicts **one step** at
a time from the *observed* state ``(s_k, v_k, v_{l,k})``:

* acceleration models: ``a_k = a(s_k, v_k, v_{l,k})`` and ``v'_{k+1} = max(0, v_k + a_k dt)``;
* map models that offer ``next_speed(gap, v, v_lead, dt, params)`` (vectorised; for stochastic
  maps such as :class:`~trajflow.behavior.car_following.Krauss` its expected value):
  ``v'_{k+1} = next_speed(s_k, v_k, v_{l,k}, dt)`` and ``a_k = (v'_{k+1} - v_k) / dt``;
* other map models (Gipps, Newell, Wiedemann: native delays or regime memory) are refused.

:func:`one_step` returns a :class:`~trajflow.behavior.car_following.Comparison` whose measures are
``speed`` (predicted against observed ``v_{k+1}``) and ``acceleration`` (predicted ``a_k``
against the observed finite difference ``(v_{k+1} - v_k) / dt``, not the provider's
acceleration column, so both sides refer to the same step). The ``gap`` measure is NaN (a
one-step gap error is the speed error times ``dt/2`` and adds nothing), so a local objective
uses ``measure="speed"`` or ``"acceleration"``. The last sample has no successor and is NaN.
Steps with a non-finite input are excluded. A collision cannot occur in one-step prediction.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import CarFollowingModel
from trajflow.behavior.car_following.compare import Comparison
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.geometry import FloatArray

__all__ = ["next_speeds", "one_step", "supports_local"]


def supports_local(model: Any) -> bool:
    """Whether ``model`` has an acceleration form or a ``next_speed`` map."""
    from trajflow.behavior.car_following.analysis import has_acceleration

    return bool(has_acceleration(model) or callable(getattr(model, "next_speed", None)))


def next_speeds(model: CarFollowingModel, gap: FloatArray, v: FloatArray, v_lead: FloatArray,
                dt: float, params: Mapping[str, float]) -> FloatArray:  # fmt: skip
    """One-step predicted speeds from the given states (see the module docstring).

    Raises:
        ValueError: The model supports no local prediction.
    """
    from trajflow.behavior.car_following.analysis import _acc, has_acceleration

    p = model.check(params)
    if has_acceleration(model):
        out: FloatArray = np.maximum(0.0, v + _acc(model, gap, v, v_lead, p) * dt)
        return out
    ns = getattr(model, "next_speed", None)
    if not callable(ns):
        raise ValueError(f"{model.name} has no acceleration form and no next_speed map; "
                         "local calibration is not defined for it")  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        res: FloatArray = np.asarray(ns(gap, v, v_lead, dt, p), dtype=float)
    return res


def one_step(model: CarFollowingModel, episode: EpisodeData,
             params: Mapping[str, float] | None = None) -> Comparison:  # fmt: skip
    """One-step predictions of ``episode`` as a comparison (see the module docstring)."""
    p = model.check(params)
    dt = episode.dt
    s, v, vl = episode.gap[:-1], episode.v[:-1], episode.leader.v[:-1]
    ok = np.isfinite(s) & np.isfinite(v) & np.isfinite(vl)
    pred = np.full(s.size, np.nan)
    if ok.any():
        pred[ok] = next_speeds(model, s[ok], np.maximum(v[ok], 0.0), vl[ok], dt, p)
    nan = np.full(episode.v.size, np.nan)
    v_sim = np.r_[pred, np.nan]
    a_sim = np.r_[(pred - v) / dt, np.nan]
    a_obs = np.r_[np.diff(episode.v) / dt, np.nan]
    v_obs = np.r_[episode.v[1:], np.nan]
    return Comparison(episode.episode, episode.leader.t,
                      {"gap": nan, "speed": v_obs, "acceleration": a_obs},
                      {"gap": nan.copy(), "speed": v_sim, "acceleration": a_sim},
                      False, float("nan"))  # fmt: skip
