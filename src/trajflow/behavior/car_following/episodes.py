r"""Inputs for car-following simulation from observed follower-leader episodes.

An episode of :func:`trajflow.following.following_pairs` gives, at each time stamp, the clear gap
and both speeds along the follower's heading. :func:`episode_data` turns it into the
lane coordinate of :mod:`.base`:

* the follower's front position ``x`` is the trapezoidal integral of its observed speed, starting
  at 0 (a *derived* quantity: positions along a curved path are not used);
* the leader's rear position is ``x_rear = x + gap``, so that the observed gap is reproduced
  exactly; its time derivative equals the leader speed only up to measurement noise;
* the leader speed is the observed ``v_l``.

The episode must lie on a regular grid (no missing time stamps); choose ``max_step`` of
:func:`~trajflow.following.following_pairs` equal to the sampling interval, or split episodes at
gaps.

**Data sets with different sampling rates.** NGSIM is sampled at 10 Hz, the LevelX data sets
(highD, inD, rounD, exiD, uniD) at 25 Hz. The time step of an episode is also the simulation step
and the unit of the pooled objectives, so models compared on such data sets must first be put on
one grid: :func:`resample` (one episode) and :func:`common_grid` (several sets, by default on the
coarsest step). ``method="mean"`` averages the samples of each window ``[t_k - dt/2, t_k + dt/2)``
(a box filter, which also acts against aliasing when the step grows) and leaves an episode that is
already on the target step unchanged; ``"linear"`` interpolates. The follower position is then
re-integrated from the resampled speed and the leader's rear is ``x + gap``, as in
:func:`episode_data`. Resampling does not make the data sets equal in other respects (noise,
smoothing by the provider, how accelerations were obtained); those must be reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from trajflow.behavior.car_following.base import LeaderInput
from trajflow.following import FollowingPairs
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = ["RESAMPLING", "EpisodeData", "common_grid", "episode_data", "grid_step", "resample"]

#: Resampling methods of :func:`resample`.
RESAMPLING = ("mean", "linear")


@dataclass(frozen=True)
class EpisodeData(Describable):
    """Observed follower and leader of one episode in the lane coordinate.

    Attributes:
        episode: Episode number in the source :class:`~trajflow.following.FollowingPairs`.
        follower: Follower ``uid``.
        leader: Leader input for :meth:`CarFollowingModel.simulate`.
        x: Follower front position (m), integrated from ``v`` (derived).
        v: Observed follower speed (m/s).
        gap: Observed clear gap (m).
        a: Observed follower acceleration (m/s^2; NaN where the source gives none).
    """

    episode: int
    follower: int
    leader: LeaderInput
    x: FloatArray
    v: FloatArray
    gap: FloatArray
    a: FloatArray

    @property
    def dt(self) -> float:
        """Time step (s)."""
        return self.leader.dt

    @property
    def x0(self) -> float:
        """Initial follower position (0)."""
        return float(self.x[0])

    @property
    def v0(self) -> float:
        """Initial observed follower speed (m/s), clipped at 0."""
        return max(float(self.v[0]), 0.0)


def episode_data(pairs: FollowingPairs, episode: int) -> EpisodeData:
    """Observed data of ``episode`` (see the module docstring).

    Raises:
        KeyError: No such episode.
        ValueError: Fewer than two samples, or an irregular time grid.
    """
    rows = np.flatnonzero(pairs.episode == episode)
    if rows.size == 0:
        raise KeyError(f"no episode {episode}")
    t = pairs.t[rows]
    v = pairs.v_f[rows].astype(float)
    x = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    gap = pairs.gap[rows].astype(float)
    leader = LeaderInput(t, x + gap, pairs.v_l[rows].astype(float))
    return EpisodeData(int(episode), int(pairs.follower[rows[0]]), leader, x, v, gap,
                       pairs.a_f[rows].astype(float))  # fmt: skip


def _rebuild(ep: EpisodeData, t: FloatArray, v: FloatArray, gap: FloatArray, vl: FloatArray,
             a: FloatArray) -> EpisodeData:  # fmt: skip
    x = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))] + ep.x0
    return EpisodeData(ep.episode, ep.follower, LeaderInput(t, x + gap, vl), x, v, gap, a)


def resample(ep: EpisodeData, dt: float, method: str = "mean") -> EpisodeData:
    """``ep`` on the grid ``t0 + k dt``; see the module docstring.

    With ``"linear"`` the grid covers ``[t0, t_end]``. With ``"mean"`` only complete windows are
    kept (a window may stick out of the data by at most half a source step), because a window
    cut by the end of the episode would average one side only and shift the value in time; so
    25 Hz to 10 Hz loses the first and the last target sample, and an episode already on the
    target step is returned unchanged. Inside a window the samples are averaged with equal
    weights; for 25 Hz to 10 Hz they lie symmetrically about the window centre.

    Args:
        ep: Episode on its own regular grid.
        dt: Target step (s). ``method="mean"`` needs ``dt >=`` the episode's step.
        method: ``"mean"`` (window average; NaN values are ignored, a window of NaN stays NaN)
            or ``"linear"`` (interpolation; a NaN neighbour gives NaN).

    Raises:
        ValueError: Bad step or method, or fewer than two target samples.
    """
    if method not in RESAMPLING:
        raise ValueError(f"method must be one of {RESAMPLING}")
    dt = float(dt)
    t = ep.leader.t
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError("dt must be finite and > 0")
    if method == "mean" and dt < ep.dt * (1 - 1e-6):
        raise ValueError(f"method 'mean' cannot refine the step {ep.dt} s to {dt} s; use 'linear'")
    n = int(np.floor((t[-1] - t[0]) / dt + 1e-9)) + 1
    k_all = np.arange(n)
    if method == "mean":  # keep complete windows only (half a source step of slack)
        tk_all, h, tol = t[0] + dt * k_all, ep.dt, 1e-9
        full = (tk_all - dt / 2 >= t[0] - h / 2 - tol) & (tk_all + dt / 2 <= t[-1] + h / 2 + tol)
        k_all = k_all[full]
    if k_all.size < 2:
        raise ValueError(f"episode {ep.episode} is shorter than two steps of {dt} s")
    tk = t[0] + dt * k_all
    cols = (ep.v, ep.gap, ep.leader.v, ep.a)
    if method == "linear":
        out = [np.interp(tk, t, c) for c in cols]
    else:
        k = np.floor((t - t[0]) / dt + 0.5 + 1e-9).astype(int)
        out = []
        for c in cols:
            ok = np.isfinite(c) & (k <= k_all[-1])
            s = np.bincount(k[ok], weights=c[ok], minlength=n)[k_all]
            m = np.bincount(k[ok], minlength=n)[k_all]
            out.append(np.where(m > 0, s / np.maximum(m, 1), np.nan))
    v, gap, vl, a = out
    return _rebuild(ep, tk, v, gap, vl, a)


def grid_step(episodes: Sequence[EpisodeData]) -> float:
    """The common time step (s) of ``episodes``.

    Raises:
        ValueError: No episode, or steps that differ (relative tolerance 1e-6); then put them on
            one grid with :func:`common_grid`.
    """
    if not episodes:
        raise ValueError("no episodes")
    steps = np.array([e.dt for e in episodes])
    if np.abs(steps - steps[0]).max() > 1e-6 * steps[0]:
        found = sorted({round(float(s), 9) for s in steps})
        raise ValueError(f"episodes have different time steps {found} s; put them on one grid "
                         "first (car_following.common_grid)")  # fmt: skip
    return float(steps[0])


def common_grid(
    *sets: Sequence[EpisodeData], dt: float | None = None, method: str = "mean"
) -> list[list[EpisodeData]]:
    """Put several sets of episodes (for instance one per data set) on one time step.

    Args:
        *sets: Sets of episodes; each set may itself mix steps.
        dt: Target step (s); default the coarsest step found (0.1 s for NGSIM with highD).
        method: See :func:`resample`.

    Returns:
        The sets in the same order, every episode on the step ``dt``.
    """
    eps = [e for s in sets for e in s]
    if not eps:
        raise ValueError("no episodes")
    target = float(dt) if dt is not None else max(e.dt for e in eps)
    return [[resample(e, target, method) for e in s] for s in sets]


def split_in_time(ep: EpisodeData, test_share: float = 0.3, embargo: float = 0.0
                  ) -> tuple[EpisodeData, EpisodeData]:  # fmt: skip
    """Chronological split of one episode: the first part to calibrate, the last to test.

    The test part holds the last ``ceil(test_share * n)`` samples; the training part ends at
    least ``embargo`` seconds before the test part begins. The test part is simulated from its
    own first observed state, so no information flows from training into testing except the
    parameters. Car-following data are time series: never split samples at random.

    Raises:
        ValueError: A part would have fewer than two samples.
    """
    if not 0 < test_share < 1 or embargo < 0:
        raise ValueError("test_share in (0, 1) and embargo >= 0 required")
    t = ep.leader.t
    n_test = int(np.ceil(test_share * t.size))
    t0 = t[t.size - n_test]
    tr = np.flatnonzero(t <= t0 - embargo + 1e-9 * ep.dt)
    tr = tr[tr < t.size - n_test]
    te = np.arange(t.size - n_test, t.size)
    if tr.size < 2 or te.size < 2:
        raise ValueError("each part needs at least two samples")

    def part(i: Any) -> EpisodeData:
        lead = LeaderInput(t[i], ep.leader.x_rear[i], ep.leader.v[i])
        return EpisodeData(ep.episode, ep.follower, lead, ep.x[i], ep.v[i], ep.gap[i], ep.a[i])

    return part(tr), part(te)
