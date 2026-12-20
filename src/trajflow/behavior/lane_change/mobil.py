r"""MOBIL lane-change decisions (Kesting, Treiber and Helbing, 2007) on any acceleration model.

For a subject ``c`` that considers a target lane, with ``n`` the new follower (behind ``c`` in
the target lane) and ``o`` the old follower (behind ``c`` in the current lane), and accelerations
``a`` before and ``ã`` after the change, all given by one car-following model:

* safety: ``ã_n >= -b_safe`` (the new follower need not brake harder than ``b_safe``);
* incentive: ``ã_c - a_c + p ((ã_n - a_n) + (ã_o - a_o)) > a_th + a_bias``,

with politeness ``p``, threshold ``a_th`` and bias ``a_bias`` (positive values make the change
harder, negative easier; use it for keep-right rules, e.g. ``+a_bias`` to the left and
``-a_bias`` to the right). The change is chosen when both hold.

Situations use clear (bumper-to-bumper) gaps and speeds:

* current lane: leader of ``c`` (``gap_cl``, ``v_cl``), old follower (``gap_oc``: from ``o`` to
  ``c``, ``v_o``);
* target lane: leader (``gap_tl``: from ``c`` to it, ``v_tl``), new follower (``gap_nc``: from
  ``n`` to ``c``, ``v_n``);
* ``length``: length of ``c`` (m), needed for the old follower's gap after the change
  (``gap_oc + length + gap_cl``) and the new follower's gap before it
  (``gap_nc + length + gap_tl``).

A missing vehicle is NaN: a missing leader means a free road (gap ``FREE_GAP``, same speed),
a missing follower contributes no term. Every quantity is vectorised. The model must have an
acceleration form (IDM, OVM, or a registered model); Gipps and Newell have none.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following import CarFollowingModel, Param, get_model
from trajflow.registry import Registry
from trajflow.summary import Describable

__all__ = ["FREE_GAP", "LANE_CHANGE_MODELS", "MOBIL", "MOBILDecision", "Situation"]

#: Gap (m) used for a missing leader (free road).
FREE_GAP = 1.0e4

FloatArray = Any


@dataclass(frozen=True)
class Situation(Describable):
    """Neighbourhood of one subject for one target lane (arrays of equal shape; NaN = none)."""

    v: ArrayLike
    length: ArrayLike
    gap_cl: ArrayLike
    v_cl: ArrayLike
    gap_tl: ArrayLike
    v_tl: ArrayLike
    gap_nc: ArrayLike
    v_n: ArrayLike
    gap_oc: ArrayLike
    v_o: ArrayLike

    def arrays(self) -> dict[str, FloatArray]:
        """Broadcast float arrays."""
        names = list(self.__dataclass_fields__)
        arr = np.broadcast_arrays(*[np.asarray(getattr(self, k), float) for k in names])
        out = dict(zip(names, (np.array(a) for a in arr), strict=True))
        if (~np.isfinite(out["v"])).any() or (out["v"] < 0).any():
            raise ValueError("the subject's speed must be finite and >= 0")
        if (~np.isfinite(out["length"])).any() or (out["length"] < 0).any():
            raise ValueError("the subject's length must be finite and >= 0")
        return out


@dataclass(frozen=True)
class MOBILDecision(Describable):
    """Result of :meth:`MOBIL.decide` (arrays of the situation's shape).

    Attributes:
        change: Safe and with enough incentive.
        safe: Safety criterion met.
        incentive: Left side of the incentive criterion (m/s^2).
        threshold: ``a_th + a_bias`` (m/s^2).
        gain_subject: ``ã_c - a_c``.
        gain_new_follower: ``ã_n - a_n`` (0 without a new follower).
        gain_old_follower: ``ã_o - a_o`` (0 without an old follower).
        a_new_follower: ``ã_n`` (``+inf`` without a new follower).
    """

    change: Any
    safe: Any
    incentive: Any
    threshold: float
    gain_subject: Any
    gain_new_follower: Any
    gain_old_follower: Any
    a_new_follower: Any


class MOBIL:
    """MOBIL on an acceleration model (see the module docstring).

    Args:
        model: Car-following model (instance or registered name) with an acceleration form.
        model_params: Its parameters (defaults filled in and checked).
        params: MOBIL parameters (:attr:`params` schema; defaults filled in and checked).
    """

    name = "MOBIL"
    reference = "Kesting, Treiber and Helbing (2007), Transp. Res. Rec. 1999, 86-94"
    params = (
        Param("p", "-", 0.5, 0.0, 1.0, "politeness factor"),
        Param("a_th", "m/s^2", 0.1, 0.0, 2.0, "changing threshold"),
        Param("b_safe", "m/s^2", 4.0, 0.5, 9.0, "largest safe braking imposed on the new follower"),
        Param("a_bias", "m/s^2", 0.0, -2.0, 2.0, "bias against (+) or for (-) this direction"),
    )

    def __init__(self, model: CarFollowingModel | str = "idm",
                 model_params: Mapping[str, float] | None = None,
                 params: Mapping[str, float] | None = None) -> None:  # fmt: skip
        """Check the model and both parameter sets."""
        m = get_model(model) if isinstance(model, str) else model
        if m.update != "acceleration":
            raise TypeError(f"MOBIL needs an acceleration model; {m.name} has none")
        self.model = m
        self.model_params = m.check(model_params)
        given = dict(params or {})
        names = [p.name for p in self.params]
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise KeyError(f"MOBIL: unknown parameters {unknown}; known: {names}")
        out = {p.name: float(given.get(p.name, p.default)) for p in self.params}
        for p in self.params:
            if not (np.isfinite(out[p.name]) and p.lower <= out[p.name] <= p.upper):
                raise ValueError(f"MOBIL: {p.name} = {out[p.name]} outside [{p.lower}, {p.upper}]")
        self.mobil_params = out

    def _acc(self, gap: FloatArray, v: FloatArray, vl: FloatArray) -> FloatArray:
        free = ~np.isfinite(gap)
        g = np.where(free, FREE_GAP, np.maximum(gap, 0.1))
        lead = np.where(free | ~np.isfinite(vl), v, vl)
        return np.asarray(self.model.acceleration(g, v, lead, self.model_params), float)

    def decide(self, s: Situation) -> MOBILDecision:
        """Safety, incentive and decision for every situation."""
        a = s.arrays()
        mp = self.mobil_params
        v, ln = a["v"], a["length"]
        a_c = self._acc(a["gap_cl"], v, a["v_cl"])
        at_c = self._acc(a["gap_tl"], v, a["v_tl"])
        has_n = np.isfinite(a["gap_nc"]) & np.isfinite(a["v_n"])
        vn = np.where(has_n, a["v_n"], 0.0)
        gap_n_before = a["gap_nc"] + ln + a["gap_tl"]  # inf when no target leader
        a_n = np.where(has_n, self._acc(gap_n_before, vn, a["v_tl"]), 0.0)
        at_n = np.where(has_n, self._acc(np.where(has_n, a["gap_nc"], 1.0), vn, v), np.inf)
        has_o = np.isfinite(a["gap_oc"]) & np.isfinite(a["v_o"])
        vo = np.where(has_o, a["v_o"], 0.0)
        a_o = np.where(has_o, self._acc(np.where(has_o, a["gap_oc"], 1.0), vo, v), 0.0)
        gap_o_after = a["gap_oc"] + ln + a["gap_cl"]
        at_o = np.where(has_o, self._acc(gap_o_after, vo, a["v_cl"]), 0.0)
        g_c, g_n, g_o = at_c - a_c, np.where(has_n, at_n - a_n, 0.0), at_o - a_o
        inc = g_c + mp["p"] * (g_n + g_o)
        thr = mp["a_th"] + mp["a_bias"]
        safe = at_n >= -mp["b_safe"]
        return MOBILDecision(safe & (inc > thr), safe, inc, thr, g_c, g_n, g_o, at_n)

    def describe(self) -> dict[str, Any]:
        """Name, reference, parameters and the car-following model."""
        return {
            "model": self.name,
            "reference": self.reference,
            "params": [p.__dict__.copy() for p in self.params],
            "values": dict(self.mobil_params),
            "car_following": {**self.model.describe(), "values": dict(self.model_params)},
        }


def _validate(cls: Any) -> None:
    if not (callable(cls) and hasattr(cls, "decide") and hasattr(cls, "params")):
        raise TypeError("a lane-change model needs 'params' and decide(situation)")


#: Rule-based lane-change models by name; extend with ``LANE_CHANGE_MODELS.register`` or the
#: entry-point group ``trajflow.lane_change_models``.
LANE_CHANGE_MODELS: Registry[Any] = Registry("lane-change model", "trajflow.lane_change_models",
                                             _validate)  # fmt: skip
LANE_CHANGE_MODELS._builtin("mobil", MOBIL)
