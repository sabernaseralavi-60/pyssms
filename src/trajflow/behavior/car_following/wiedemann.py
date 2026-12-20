r"""Wiedemann action-point car-following models (W-74 and W-99), deterministic.

Both follow the consistent formulation of Treiber and Kesting (2025, Sect. 13.9), which builds on
Higgs and Abbas (W-74) and Aghabayk et al. (W-99) and corrects their inconsistencies; the
multiplicative noise terms of the originals are omitted (add noise through
:mod:`.simulation`). With the approaching rate ``dv = v - v_l`` (positive when closing in) and
the clear gap ``s``:

**Regime boundaries.** W-74: ``s_AX = AX``, ``s_ABX = s_AX + BX sqrt(min(v, v_l))``,
``s_SDX = s_AX + EX (s_ABX - s_AX)``, ``dv_SDV = ((s - s_AX)/CX)^2``,
``dv_CLDV = ((s - s_AX)/CX2)^2``, ``dv_OPDV = -((s - s_AX)/OPDV)^2`` (the book's
``-OPDVmult dv_CLDV`` with ``OPDVmult = (CX2/OPDV)^2``; Table 13.3 gives ``OPDV`` in the unit of
``CX``). W-99: ``s_AX = CC0``, ``s_ABX = CC0 + CC1 min(v, v_l)``, ``s_SDX = s_ABX + CC2``,
``dv_SDV = (s - s_SDX)/CC3 - CC4``, ``dv_CLDV = CC6 s^2 - CC4``,
``dv_OPDV = -CC6 s^2 - CC5 H(v - CC5)`` (``H`` the unit step).

**Regimes** (:meth:`Wiedemann74.classify`; decided in this order):

* ``"collision"``: ``s < s_AX`` and ``dv > 0``;
* ``"braking"``: ``s <= s_ABX``;
* ``"closing_in"``: ``dv > dv_CLDV`` and ``dv > dv_SDV``; ``"approaching"``: ``dv > dv_SDV``;
* ``"following"``: ``s <= s_SDX`` and ``dv_OPDV <= dv <= dv_SDV``;
* ``"free"``: otherwise.

The book names the SDV boundary as the border between following (or free driving) and
approaching; CLDV only separates closing in from approaching, whose accelerations are identical.

**Accelerations** (the book's recommended consistent forms; the interface has no leader
acceleration, so ``dv_l/dt = 0``):

* free: ``a0 (1 - v/v0)`` (both variants; the book recommends the W-74 free acceleration for
  W-99 too, so ``CC9`` is not a parameter and ``CC8`` is ``a0``);
* approaching, closing in and braking:
  ``-b0 - H(dv + dv0) (dv + dv0)^2 / (2 max(s - s_AX, 0.1 m))``;
* following: ``+b0`` when the regime was entered from free driving, ``-b0`` when entered from
  approaching, closing in, braking or collision; kept while the vehicle stays in the regime (the
  action-point memory). At the start of a simulation inside the regime, ``-b0`` if ``dv > 0``,
  else ``+b0``;
* collision: ``-b_max``; every acceleration is limited to ``>= -b_max``.

W-99's ``b0`` is ``CC7``. The models are of the map type (the following acceleration depends on
the regime history); the update is the ballistic scheme of :mod:`.base`. The indifference zone
means there is no unique equilibrium: the equilibrium methods raise :class:`ValueError`, so
platoons need explicit initial gaps.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import (
    CarFollowingModel,
    LeaderInput,
    Param,
    Simulation,
    _finish,
)
from trajflow.behavior.car_following.models import MODELS
from trajflow.geometry import FloatArray

__all__ = ["REGIMES", "Wiedemann74", "Wiedemann99"]

#: Regime labels (codes 0..5 in this order).
REGIMES = ("free", "approaching", "closing_in", "following", "braking", "collision")
_FREE, _APPR, _CLOS, _FOLL, _BRAKE, _COLL = range(6)


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


class _Wiedemann(CarFollowingModel):
    update = "map"
    _b0: ClassVar[str] = "b0"

    def _bounds(self, s: FloatArray, v: FloatArray, vl: FloatArray, p: Mapping[str, float]
                ) -> tuple[FloatArray, ...]:  # fmt: skip
        raise NotImplementedError

    def boundaries(self, gap: ArrayLike, v: ArrayLike, v_lead: ArrayLike,
                   params: Mapping[str, float] | None = None) -> dict[str, FloatArray]:  # fmt: skip
        """``s_AX, s_ABX, s_SDX`` (m) and ``dv_SDV, dv_CLDV, dv_OPDV`` (m/s), vectorised."""
        p = self.check(params)
        s, vv, vl = np.broadcast_arrays(_f(gap), _f(v), _f(v_lead))
        names = ("s_AX", "s_ABX", "s_SDX", "dv_SDV", "dv_CLDV", "dv_OPDV")
        return dict(zip(names, self._bounds(s, vv, vl, p), strict=True))

    def _classify(self, s: FloatArray, v: FloatArray, vl: FloatArray, p: Mapping[str, float]
                  ) -> FloatArray:  # fmt: skip
        ax, abx, sdx, sdv, cldv, opdv = self._bounds(s, v, vl, p)
        dv = v - vl
        out = np.full(s.shape, _FREE)
        out = np.where((s <= sdx) & (dv >= opdv) & (dv <= sdv), _FOLL, out)
        out = np.where(dv > sdv, np.where(dv > cldv, _CLOS, _APPR), out)
        out = np.where(s <= abx, _BRAKE, out)
        out = np.where((s < ax) & (dv > 0), _COLL, out)
        res: FloatArray = out.astype(float)
        return res

    def classify(self, gap: ArrayLike, v: ArrayLike, v_lead: ArrayLike,
                 params: Mapping[str, float] | None = None) -> np.ndarray[Any, Any]:  # fmt: skip
        """Regime label of each state (memoryless part; see the module docstring)."""
        p = self.check(params)
        s, vv, vl = np.broadcast_arrays(_f(gap), _f(v), _f(v_lead))
        codes = self._classify(s, vv, vl, p).astype(int)
        out: np.ndarray[Any, Any] = np.asarray(REGIMES, dtype=object)[codes]
        return out

    def _accel(self, code: int, sign: float, s: float, v: float, vl: float,
               p: Mapping[str, float]) -> float:  # fmt: skip
        ax = float(self._bounds(np.array(s), np.array(v), np.array(vl), p)[0])
        b0, bmax = p[self._b0], p["b_max"]
        if code == _COLL:
            return -bmax
        if code == _FREE:
            a = p["a0"] * (1 - v / p["v0"])
        elif code == _FOLL:
            a = sign * b0
        else:
            w = v - vl + p["dv0"]
            a = -b0 - (w * w / (2 * max(s - ax, 0.1)) if w >= 0 else 0.0)
        return max(a, -bmax)

    def equilibrium_gap(self, v: ArrayLike, params: Mapping[str, float] | None = None
                        ) -> FloatArray:  # fmt: skip
        """Refused: the indifference zone has no unique equilibrium."""
        raise ValueError(f"{self.name} has no unique equilibrium gap (indifference zone)")

    def equilibrium_speed(self, gap: ArrayLike, params: Mapping[str, float] | None = None
                          ) -> FloatArray:  # fmt: skip
        """Refused: the indifference zone has no unique equilibrium."""
        raise ValueError(f"{self.name} has no unique equilibrium speed (indifference zone)")

    def regimes(self, sim: Simulation, leader: LeaderInput) -> np.ndarray[Any, Any]:
        """Memoryless regime labels along a simulation against ``leader`` (for inspection)."""
        return self.classify(np.maximum(sim.gap, 0.0), sim.v, leader.v, sim.params)

    def simulate(
        self, leader: LeaderInput, x0: float, v0: float,
        params: Mapping[str, float] | None = None, scheme: str = "ballistic",
    ) -> Simulation:  # fmt: skip
        """Run against ``leader`` with the ballistic scheme and the regime memory."""
        p = self.check(params)
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        n, dt = leader.t.size, leader.dt
        x, v, a = np.empty(n), np.empty(n), np.empty(n)
        x[0], v[0] = float(x0), float(v0)
        prev, sign = -1, 0.0
        for k in range(n - 1):
            s, vl = float(leader.x_rear[k] - x[k]), float(leader.v[k])
            code = int(self._classify(np.array(s), np.array(v[k]), np.array(vl), p))
            if code == _FOLL and prev != _FOLL:
                if prev == _FREE:
                    sign = 1.0
                elif prev < 0:
                    sign = -1.0 if v[k] > vl else 1.0
                else:
                    sign = -1.0
            ak = self._accel(code, sign, s, float(v[k]), vl, p)
            prev = code
            a[k] = ak
            vn = v[k] + ak * dt
            if vn >= 0:
                x[k + 1] = x[k] + v[k] * dt + 0.5 * ak * dt * dt
            else:
                x[k + 1] = x[k] - 0.5 * v[k] * v[k] / ak
            v[k + 1] = max(vn, 0.0)
        a[-1] = a[-2]
        return _finish(self.name, p, "ballistic", leader, x, v, a)


class Wiedemann74(_Wiedemann):
    """Wiedemann-74 (city traffic), deterministic; see the module docstring.

    Defaults are the typical values of Treiber and Kesting (2025, Table 13.3).
    """

    name = "Wiedemann74"
    reference = (
        "Wiedemann, R. (1974). Simulation des Strassenverkehrsflusses. Schriftenreihe des "
        "Instituts fuer Verkehrswesen 8, Universitaet Karlsruhe; formulation of Treiber, M., "
        "Kesting, A. (2025). Traffic Flow Dynamics, 2nd ed., Sect. 13.9.1."
    )
    params = (
        Param("v0", "m/s", 100 / 3.6, 1.0, 70.0, "desired speed"),
        Param("a0", "m/s^2", 3.5, 0.5, 6.0, "free-flow acceleration at zero speed"),
        Param("AX", "m", 3.5, 0.5, 10.0, "standstill gap s_AX"),
        Param("BX", "m^(1/2) s^(1/2)", 4.0, 0.5, 10.0, "factor of sqrt(min(v, v_l)) in s_ABX"),
        Param("EX", "-", 2.5, 1.1, 5.0, "relative size of the following zone (s_SDX)"),
        Param("CX", "(m s)^(1/2)", 40.0, 5.0, 100.0, "SDV boundary (perception threshold)"),
        Param("CX2", "(m s)^(1/2)", 32.0, 5.0, 100.0, "CLDV boundary (closing in)"),
        Param("OPDV", "(m s)^(1/2)", 48.0, 5.0, 150.0, "OPDV boundary (opening)"),
        Param("b0", "m/s^2", 0.25, 0.01, 1.0, "acceleration magnitude when following"),
        Param("dv0", "m/s", 4.0, 0.0, 10.0, "virtual approaching rate when braking"),
        Param("b_max", "m/s^2", 9.0, 1.0, 15.0, "maximum deceleration"),
    )

    def _bounds(self, s: FloatArray, v: FloatArray, vl: FloatArray, p: Mapping[str, float]
                ) -> tuple[FloatArray, ...]:  # fmt: skip
        ax = np.full(np.shape(s), p["AX"])
        abx = ax + p["BX"] * np.sqrt(np.maximum(np.minimum(v, vl), 0.0))
        sdx = ax + p["EX"] * (abx - ax)
        r = np.maximum(s - ax, 0.0)
        return ax, abx, sdx, (r / p["CX"]) ** 2, (r / p["CX2"]) ** 2, -((r / p["OPDV"]) ** 2)


class Wiedemann99(_Wiedemann):
    """Wiedemann-99 (freeways), deterministic; see the module docstring.

    Defaults are the typical values of Treiber and Kesting (2025, Table 13.3); ``CC3`` has the
    book's sign (positive) and ``CC8`` is the free-flow acceleration ``a0``.
    """

    name = "Wiedemann99"
    reference = (
        "Wiedemann, R. (1999), as documented by Aghabayk, K. et al.; formulation of Treiber, M., "
        "Kesting, A. (2025). Traffic Flow Dynamics, 2nd ed., Sect. 13.9.2."
    )
    _b0 = "CC7"
    params = (
        Param("v0", "m/s", 120 / 3.6, 1.0, 70.0, "desired speed"),
        Param("a0", "m/s^2", 3.5, 0.5, 6.0, "free-flow acceleration at zero speed (CC8)"),
        Param("CC0", "m", 1.5, 0.1, 10.0, "standstill gap"),
        Param("CC1", "s", 0.9, 0.1, 3.0, "minimum time gap"),
        Param("CC2", "m", 10.0, 0.0, 30.0, "gap range of the following zone"),
        Param("CC3", "s", 8.0, 1.0, 30.0, "approaching time at SDV"),
        Param("CC4", "m/s", -1.5, -5.0, 0.0, "width of the following zone to approaching"),
        Param("CC5", "m/s", 0.6, 0.0, 5.0, "width of the following zone to free driving"),
        Param("CC6", "1/(m s)", 0.0012, 0.0, 0.02, "curvature of the CLDV/OPDV boundaries"),
        Param("CC7", "m/s^2", 0.25, 0.01, 1.0, "acceleration magnitude when following"),
        Param("dv0", "m/s", 4.0, 0.0, 10.0, "virtual approaching rate when braking"),
        Param("b_max", "m/s^2", 9.0, 1.0, 15.0, "maximum deceleration"),
    )

    def _bounds(self, s: FloatArray, v: FloatArray, vl: FloatArray, p: Mapping[str, float]
                ) -> tuple[FloatArray, ...]:  # fmt: skip
        ax = np.full(np.shape(s), p["CC0"])
        abx = ax + p["CC1"] * np.maximum(np.minimum(v, vl), 0.0)
        sdx = abx + p["CC2"]
        sdv = (s - sdx) / p["CC3"] - p["CC4"]
        cldv = p["CC6"] * s * s - p["CC4"]
        opdv = -p["CC6"] * s * s - p["CC5"] * (v >= p["CC5"])
        return ax, abx, sdx, sdv, cldv, opdv


for _cls in (Wiedemann74, Wiedemann99):
    MODELS._builtin(_cls.name.lower(), _cls)
