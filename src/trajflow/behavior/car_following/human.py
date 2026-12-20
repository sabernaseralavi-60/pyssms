r"""Human-driver extensions of any acceleration model (Treiber and Kesting 2025, Sect. 13.3-13.5).

:class:`HumanDriver` adds to the multi-vehicle engine of :mod:`.simulation` (platoon and ring
road), on top of the reaction time ``T_r`` and the acceleration noise
(:class:`~.simulation.Noise`) that the engine already has:

* **Estimation errors** of the gap and of the leader's speed (13.4, 13.6):
  ``ln s_est = ln s + V_s eta_s`` and ``v_l,est = v_l - s sigma_r eta_l``, with ``eta_s``,
  ``eta_l`` independent Ornstein-Uhlenbeck processes of unit variance and persistence time
  ``tau_e`` (one pair per driver and anticipated vehicle; ``tau_e = 0``: white noise). The own
  speed is known.
* **Temporal anticipation** (13.8, 13.9), active with a reaction time: the driver projects the
  state at ``t - T_r`` forward by ``T_r``, with a constant acceleration for the own vehicle
  (``v_prog = v + T_r a``, ``a`` realised at ``t - T_r``) and constant speeds for the others
  (``s_prog = s_est - T_r (v - v_l,est)``). The acceleration of the current step is not yet known,
  so where ``t - T_r`` falls inside it the previous step's acceleration is used.
* **Multi-anticipation** over ``n_a`` vehicles ahead (13.10-13.14): the acceleration function is
  split into ``a_free(v) = f(FREE_GAP, v, v)`` and ``a_int = f - a_free``, and
  ``a = a_free(v) + c(v) sum_j a_int(s_ij, v, v_j)`` with the total gap ``s_ij`` to the ``j``-th
  vehicle ahead (sum of the gaps in between, vehicle lengths excluded). ``c(v)`` keeps the
  equilibrium (the fundamental diagram) unchanged:
  ``c(v) sum_j a_int(j s_e(v), v, v) = a_int(s_e(v), v, v)``; it is tabulated on a speed grid for
  every parameter set and number of available leaders (for the IDM it is the constant
  ``1 / sum 1/j^2``). Vehicles with fewer than ``n_a`` vehicles ahead use those available.

With all extensions off (``n_a = 1``, no errors, ``anticipation=False``) the engine gives
exactly the plain model. :func:`hdm` returns the settings of the Human Driver Model (IDM with the
typical values of Table 13.1), for ``simulate_platoon("idm", leader, n, **hdm(), seed=...)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import GAP_FLOOR, CarFollowingModel
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = ["HumanDriver", "hdm"]


@dataclass(frozen=True)
class HumanDriver(Describable):
    """Human-driver extensions (see the module docstring).

    Attributes:
        n_a: Number of anticipated vehicles ahead (``>= 1``).
        anticipation: Temporal anticipation (effective only with a reaction time).
        V_s: Variation coefficient of the gap estimate (``>= 0``; typical 0.1).
        sigma_r: Standard deviation of the estimated inverse TTC (1/s, ``>= 0``; typical 0.01).
        tau_e: Persistence time of the estimation errors (s, ``>= 0``; typical 20).
    """

    n_a: int = 1
    anticipation: bool = True
    V_s: float = 0.0
    sigma_r: float = 0.0
    tau_e: float = 20.0

    def __post_init__(self) -> None:
        """Check the values."""
        if not (isinstance(self.n_a, (int, np.integer)) and self.n_a >= 1):
            raise ValueError("n_a must be an integer >= 1")
        if not (self.V_s >= 0 and self.sigma_r >= 0 and self.tau_e >= 0):
            raise ValueError("V_s, sigma_r and tau_e must be >= 0")


def hdm(n_a: int = 5) -> dict[str, Any]:
    """Keyword settings of the Human Driver Model (Treiber and Kesting 2025, Table 13.1).

    Reaction time 0.6 s, ``n_a`` anticipated vehicles (5), ``V_s = 0.1``,
    ``sigma_r = 0.01 /s``, ``tau_e = 20 s``, acceleration noise 0.1 m/s^2 with persistence 1 s.
    Use with the IDM: ``simulate_platoon("idm", leader, n, **hdm(), seed=1)``.
    """
    from trajflow.behavior.car_following.simulation import Noise

    return {"reaction_time": 0.6, "noise": Noise(0.1, 1.0),
            "human": HumanDriver(n_a=n_a, anticipation=True, V_s=0.1, sigma_r=0.01,
                                 tau_e=20.0)}  # fmt: skip


def _c_table(m: CarFollowingModel, p: Any, n_a: int, vgrid: FloatArray) -> FloatArray:
    """``c(v)`` for 1..n_a leaders on ``vgrid`` (rows: number of leaders)."""
    from trajflow.behavior.car_following.analysis import FREE_GAP, equilibrium_gap

    out = np.ones((n_a, vgrid.size))
    if n_a == 1:
        return out
    se = np.asarray(equilibrium_gap(m, vgrid, p), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        afree = np.asarray(m._acceleration(np.full(vgrid.size, FREE_GAP), vgrid, vgrid, p), float)
        ints = [np.asarray(m._acceleration(j * se, vgrid, vgrid, p), float) - afree
                for j in range(1, n_a + 1)]  # fmt: skip
    total = np.zeros(vgrid.size)
    for k in range(n_a):
        total = total + ints[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            c = ints[0] / total
        ok = np.isfinite(se) & np.isfinite(c) & (total < -1e-12) & (c > 0)
        if ok.any():
            out[k] = np.interp(vgrid, vgrid[ok], c[ok])
    return out


class _Human:
    """Acceleration with the human-driver extensions for ``n`` vehicles."""

    def __init__(self, f: Any, m: CarFollowingModel, plist: list[dict[str, float]],
                 human: HumanDriver, dt: float, tr: float, seed: Any) -> None:  # fmt: skip
        from trajflow.behavior.car_following.analysis import desired_speed

        self.f, self.h, self.dt, self.tr = f, human, dt, tr
        n, na = len(plist), human.n_a
        keys: dict[tuple[tuple[str, float], ...], int] = {}
        self.key = np.empty(n, dtype=int)
        tabs: list[FloatArray] = []
        self.grids: list[FloatArray] = []
        for i, q in enumerate(plist):
            kq = tuple(sorted(q.items()))
            if kq not in keys:
                keys[kq] = len(tabs)
                vmax = desired_speed(m, q)
                vmax = 70.0 if not (np.isfinite(vmax) and 0 < vmax < 70.0) else float(vmax)
                vg: FloatArray = np.linspace(0.0, vmax, 121, dtype=float)
                self.grids.append(vg)
                tabs.append(_c_table(m, q, na, vg))
            self.key[i] = keys[kq]
        self.tabs = tabs
        child = np.random.SeedSequence(seed).spawn(2)[1]
        self.rng = np.random.default_rng(child)
        self.es = self.rng.standard_normal((n, na))
        self.el = self.rng.standard_normal((n, na))
        self.r = math.exp(-dt / human.tau_e) if human.tau_e > 0 else 0.0
        self.errors = human.V_s > 0 or human.sigma_r > 0

    def c(self, v: FloatArray, navail: Any) -> FloatArray:
        out = np.ones(v.size)
        for i in range(v.size):
            na = int(navail[i])
            if na > 1:
                k = self.key[i]
                out[i] = float(np.interp(v[i], self.grids[k], self.tabs[k][na - 1]))
        return out

    def _advance(self) -> None:
        if not self.errors:
            return
        r = self.r
        w = math.sqrt(1 - r * r)
        self.es = r * self.es + w * self.rng.standard_normal(self.es.shape)
        self.el = r * self.el + w * self.rng.standard_normal(self.el.shape)

    def __call__(self, idx: Any, gaps: FloatArray, vlead: FloatArray, avail: Any,
                 v: FloatArray, a_del: FloatArray) -> FloatArray:  # fmt: skip
        """Acceleration from delayed true gaps ``(n, n_a)``, leader speeds and own speeds."""
        from trajflow.behavior.car_following.analysis import FREE_GAP

        h = self.h
        s = np.where(avail, np.maximum(gaps, GAP_FLOOR), FREE_GAP)
        if self.errors:
            s_est = s * np.exp(h.V_s * self.es)
            vl_est = np.maximum(vlead - s * h.sigma_r * self.el, 0.0)
        else:
            s_est, vl_est = s, vlead
        if h.anticipation and self.tr > 0:
            vp = np.maximum(v + self.tr * a_del, 0.0)
            s_est = s_est - self.tr * (v[:, None] - vl_est)
        else:
            vp = v
        s_est = np.where(avail, np.maximum(s_est, GAP_FLOOR), FREE_GAP)
        vl_est = np.where(avail, vl_est, vp[:, None])
        afree = self.f(idx, np.full(vp.size, FREE_GAP), vp, vp)
        total = np.zeros(vp.size)
        for j in range(s_est.shape[1]):
            aj = self.f(idx, s_est[:, j], vp, vl_est[:, j]) - afree
            total = total + np.where(avail[:, j], aj, 0.0)
        navail = np.asarray(avail).sum(axis=1)
        out: FloatArray = afree + self.c(vp, navail) * total
        self._advance()
        return out


class _AccHistory:
    """Realised accelerations for the temporal anticipation (``a`` at ``t - T_r``)."""

    def __init__(self, n: int, dt: float, tr: float) -> None:
        self.j = int(math.floor(tr / dt + 1e-9))
        self.frac = tr / dt - self.j
        self.rows: list[FloatArray] = []
        self.n = n

    def push(self, a: FloatArray) -> None:
        self.rows.append(np.asarray(a, dtype=float).copy())
        if len(self.rows) > self.j + 3:
            self.rows.pop(0)

    def _get(self, back: int) -> FloatArray:
        # back = 0 is the current (unknown) step: use the previous one
        back = max(back, 1)
        if back > len(self.rows):
            return np.zeros(self.n)
        return self.rows[-back]

    def delayed(self) -> FloatArray:
        a = self._get(self.j)
        if self.frac == 0:
            return a
        return (1 - self.frac) * a + self.frac * self._get(self.j + 1)


def platoon_neighbours(
    lead_x: float, lead_v: float, x: FloatArray, v: FloatArray, lengths: FloatArray, n_a: int
) -> tuple[FloatArray, FloatArray, Any]:
    """Total gaps, speeds and availability of the ``n_a`` vehicles ahead of each follower.

    ``lead_x`` is the leader's rear, ``x`` the followers' fronts (front to back).
    """
    n = x.size
    pos = np.r_[lead_x, x]
    vel = np.r_[lead_v, v]
    cum = np.r_[0.0, np.cumsum(np.r_[0.0, lengths])]  # cum[r] = sum of lengths of 0..r-1
    me = np.arange(1, n + 1)
    S = np.full((n, n_a), np.inf)
    VL = np.zeros((n, n_a))
    avail = np.zeros((n, n_a), bool)
    for j in range(1, n_a + 1):
        q = me - j
        ok = q >= 0
        qq = np.where(ok, q, 0)
        S[:, j - 1] = np.where(ok, pos[qq] - pos[me] - (cum[me] - cum[qq]), np.inf)
        VL[:, j - 1] = np.where(ok, vel[qq], 0.0)
        avail[:, j - 1] = ok
    return S, VL, avail


def ring_neighbours(gaps: FloatArray, v: FloatArray, n_a: int
                    ) -> tuple[FloatArray, FloatArray, Any]:  # fmt: skip
    """Total gaps and speeds of the ``n_a`` vehicles ahead on a ring (``gaps[i]``: to ``i-1``)."""
    n = gaps.size
    i = np.arange(n)
    S = np.empty((n, n_a))
    VL = np.empty((n, n_a))
    acc = np.zeros(n)
    for j in range(n_a):
        acc = acc + gaps[(i - j) % n]
        S[:, j] = acc
        VL[:, j] = v[(i - j - 1) % n]
    return S, VL, np.ones((n, n_a), bool)
