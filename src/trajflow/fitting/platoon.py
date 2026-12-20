r"""Platoon calibration data: an observed leader followed by a chain of observed followers.

In platoon calibration (Treiber and Kesting, *Traffic Flow Dynamics*, ch. 17) only the first
vehicle is taken from the data; every follower ``i`` is simulated behind the *simulated*
follower ``i - 1`` (:func:`~trajflow.behavior.car_following.simulate_platoon`, closed loop), so a
parameter set must reproduce how disturbances propagate through the platoon, not only one
follower's response. One parameter set is used for the whole platoon (the platoon's average
driver); driver heterogeneity is studied by calibrating each follower alone (``"global"`` or
``"local"``).

:class:`PlatoonData` holds, on one regular grid, the leader input (rear position and speed of
vehicle 0), the observed gaps, speeds and accelerations of followers ``1..n`` and their lengths
(the length of follower ``i < n`` places the rear that follower ``i + 1`` follows). It comes from
a simulated :class:`~trajflow.behavior.car_following.Platoon` (:meth:`PlatoonData.from_platoon`,
for tests and recovery studies) or from follower-leader observations (:func:`platoon_data`): a
chain ``u0, u1, ..., un`` where each ``u_i`` follows ``u_{i-1}``; the common samples of all
links are used, and if they are not one contiguous run on the grid, the longest run.
:func:`platoon_comparisons` simulates a parameter set and aligns each follower with its data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import CarFollowingModel, LeaderInput
from trajflow.behavior.car_following.compare import Comparison
from trajflow.following import FollowingPairs
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = ["PlatoonData", "platoon_comparisons", "platoon_data"]


@dataclass(frozen=True)
class PlatoonData(Describable):
    """Observed platoon (see the module docstring).

    Attributes:
        episode: Identifier of the platoon (used as the episode number in run records).
        uids: ``(u0, u1, ..., un)``; the leader first.
        leader: Vehicle 0 (rear position and speed) on the common grid.
        gap: Observed gaps ``(n_t, n)`` of followers 1..n (m).
        v: Observed speeds ``(n_t, n)`` (m/s).
        a: Observed accelerations ``(n_t, n)`` (m/s^2; NaN where unknown).
        lengths: Follower lengths ``(n,)`` (m).
    """

    episode: int
    uids: tuple[int, ...]
    leader: LeaderInput
    gap: FloatArray
    v: FloatArray
    a: FloatArray
    lengths: FloatArray

    def __post_init__(self) -> None:
        """Check shapes."""
        nt = self.leader.t.size
        for k in ("gap", "v", "a"):
            arr = np.asarray(getattr(self, k), dtype=float)
            if arr.ndim != 2 or arr.shape[0] != nt or arr.shape[1] < 1:
                raise ValueError(f"{k} must have shape (n_t, n) with n_t = {nt}")
            object.__setattr__(self, k, arr)
        n = self.gap.shape[1]
        if self.v.shape != self.gap.shape or self.a.shape != self.gap.shape:
            raise ValueError("gap, v and a must have the same shape")
        lens = np.asarray(self.lengths, dtype=float).reshape(-1)
        if lens.size != n or not (np.isfinite(lens).all() and (lens > 0).all()):
            raise ValueError(f"lengths must be {n} positive values")
        object.__setattr__(self, "lengths", lens)
        if len(self.uids) != n + 1:
            raise ValueError(f"uids must have {n + 1} entries (leader first)")
        if not (np.isfinite(self.gap[0]).all() and np.isfinite(self.v[0]).all()):
            raise ValueError("the first sample must give every follower's gap and speed")

    @property
    def n(self) -> int:
        """Number of followers."""
        return int(self.gap.shape[1])

    @property
    def dt(self) -> float:
        """Time step (s)."""
        return self.leader.dt

    @classmethod
    def from_platoon(cls, platoon: Any, episode: int = 0) -> PlatoonData:
        """Data of a simulated :class:`~trajflow.behavior.car_following.Platoon`."""
        leader = LeaderInput(platoon.t, platoon.x[:, 0], platoon.v[:, 0])
        n = platoon.gap.shape[1]
        return cls(int(episode), tuple(range(n + 1)), leader, platoon.gap, platoon.v[:, 1:],
                   platoon.a, platoon.lengths)  # fmt: skip


def _longest_run(t: FloatArray, dt: float) -> FloatArray:
    if t.size < 2:
        return t
    breaks = np.flatnonzero(np.abs(np.diff(t) - dt) > 1e-6 * dt) + 1
    runs = np.split(t, breaks)
    best: FloatArray = max(runs, key=lambda r: r.size)
    return best


def platoon_data(pairs: FollowingPairs, chain: Sequence[int], lengths: ArrayLike,
                 episode: int = 0) -> PlatoonData:  # fmt: skip
    """Platoon of the chain ``u0, u1, ..., un`` (see the module docstring).

    Args:
        pairs: Follower-leader observations (:func:`trajflow.following.following_pairs`).
        chain: Vehicle uids, the leader first; each follows the one before.
        lengths: Lengths of ``u1..un`` (m).
        episode: Identifier of the platoon.

    Raises:
        ValueError: A link without observations, or fewer than two common samples.
    """
    uids = tuple(int(u) for u in chain)
    if len(uids) < 2:
        raise ValueError("chain must hold a leader and at least one follower")
    links = []
    for lead, fol in zip(uids[:-1], uids[1:], strict=True):
        rows = np.flatnonzero((pairs.follower == fol) & (pairs.leader == lead))
        if rows.size == 0:
            raise ValueError(f"no observations of {fol} following {lead}")
        links.append(rows[np.argsort(pairs.t[rows], kind="stable")])
    t_all = [np.round(pairs.t[r], 9) for r in links]
    common = t_all[0]
    for tt in t_all[1:]:
        common = np.intersect1d(common, tt)
    if common.size < 2:
        raise ValueError("the links share fewer than two samples")
    dt = float(np.min(np.diff(common)))
    common = _longest_run(common, dt)
    if common.size < 2:
        raise ValueError("no two consecutive common samples")
    cols: dict[str, list[FloatArray]] = {"gap": [], "v": [], "a": []}
    first: dict[str, FloatArray] = {}
    for i, (rows, tt) in enumerate(zip(links, t_all, strict=True)):
        idx = rows[np.searchsorted(tt, common)]
        cols["gap"].append(pairs.gap[idx].astype(float))
        cols["v"].append(pairs.v_f[idx].astype(float))
        cols["a"].append(pairs.a_f[idx].astype(float))
        if i == 0:
            first = {"v_l": pairs.v_l[idx].astype(float), "v_f": pairs.v_f[idx].astype(float),
                     "gap": pairs.gap[idx].astype(float)}  # fmt: skip
    t = common.astype(float)
    x1 = np.r_[0.0, np.cumsum(0.5 * (first["v_f"][1:] + first["v_f"][:-1]) * np.diff(t))]
    leader = LeaderInput(t, x1 + first["gap"], first["v_l"])
    return PlatoonData(int(episode), uids, leader, np.column_stack(cols["gap"]),
                       np.column_stack(cols["v"]), np.column_stack(cols["a"]),
                       np.asarray(lengths, dtype=float))  # fmt: skip


def platoon_comparisons(model: CarFollowingModel, data: PlatoonData,
                        params: Mapping[str, float] | None = None,
                        scheme: str | None = None) -> list[Comparison]:  # fmt: skip
    """Simulate the platoon with one parameter set; one comparison per follower.

    The followers start at their observed gaps and speeds; ``scheme`` ``None`` uses the platoon
    default (``"ballistic"``; map models use their native update). The comparison of follower
    ``i`` has episode number ``i`` (1-based).
    """
    from trajflow.behavior.car_following.simulation import simulate_platoon

    p = model.check(params)
    sim = simulate_platoon(model, data.leader, data.n, params=p, gaps=data.gap[0],
                           speeds=np.maximum(data.v[0], 0.0), length=data.lengths,
                           scheme=scheme or "ballistic")  # fmt: skip
    out = []
    for i in range(data.n):
        obs = {"gap": data.gap[:, i], "speed": data.v[:, i], "acceleration": data.a[:, i]}
        simd = {"gap": sim.gap[:, i], "speed": sim.v[:, i + 1], "acceleration": sim.a[:, i]}
        out.append(Comparison(i + 1, sim.t, obs, simd, bool(sim.collided[i]),
                              float(sim.t_collision[i])))  # fmt: skip
    return out
