r"""Follower-leader observations from trajectories that name the vehicle ahead.

Car-following analyses (the measures of :mod:`trajflow.ssm1d`, car-following models and their
calibration) need, for every time stamp, a follower, its leader and the quantities between them.
:func:`following_pairs` builds them from the ``leader_id`` extra column that the readers fill from
the source (highD ``precedingId``, exiD ``leadId``, NGSIM *Preceding Vehicle*; see
:mod:`trajflow.trajectories`). The leader is therefore **the one the data set names**; nothing here
decides who follows whom.

Definitions (all along the follower's heading ``u = (cos h_F, sin h_F)`` at that time stamp):

* ``along = (p_L - p_F) . u`` and ``lateral = |(p_L - p_F) x u|`` from the body centres (m);
* ``gap = along - (length_L + length_F) / 2``: the clear distance between the rear of the leader
  and the front of the follower (m), the ``gap`` of :mod:`trajflow.ssm1d`. It assumes both bodies
  are aligned with ``u``; on a curve or during a lane change it is an approximation;
* ``v_f = v_F . u`` and ``v_l = v_L . u`` (m/s); ``a_f``, ``a_l`` likewise from the ``ax``/``ay``
  columns when present, else NaN. These are *observed* where the source gives them and are not
  smoothed here;
* an **episode** is a run of time stamps with the same follower and leader in which consecutive
  time stamps are at most ``max_step`` apart.

These are the definitions used by ``tools/levelx_ssm1d.py`` for the published descriptive runs,
except that the direction is the follower's heading at each row (that script used the sign of the
mean x speed for highD, which has no heading column). Rows are dropped where the leader has no row
at the same time stamp, where ``gap <= min_gap`` (overlap, or the leader behind), where
``gap > max_gap``, and, if ``lateral_max`` is given, where ``lateral`` exceeds the half-sum of the
widths plus ``lateral_max``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.geometry import FloatArray, IntArray
from trajflow.summary import Describable
from trajflow.trajectories import Trajectories

__all__ = ["FollowingPairs", "episode_table", "following_pairs"]


@dataclass(frozen=True)
class FollowingPairs(Describable):
    """Follower-leader observations, one per row, sorted by follower, leader and time.

    Attributes:
        follower: Follower ``uid``.
        leader: Leader ``uid``.
        t: Time (s).
        gap: Clear gap rear(L) to front(F) along the follower's heading (m).
        lateral: Lateral offset of the leader's centre from the follower's axis (m, >= 0).
        v_f: Follower speed along its heading (m/s).
        v_l: Leader speed along the follower's heading (m/s).
        a_f: Follower acceleration along its heading (m/s^2; NaN without ``ax``/``ay``).
        a_l: Leader acceleration along the follower's heading (m/s^2; NaN without ``ax``/``ay``).
        episode: Episode number (0, 1, ...; see the module docstring).
        row_f: Row of the follower in the source :class:`~trajflow.trajectories.Trajectories`.
        row_l: Row of the leader in the source.
    """

    follower: IntArray
    leader: IntArray
    t: FloatArray
    gap: FloatArray
    lateral: FloatArray
    v_f: FloatArray
    v_l: FloatArray
    a_f: FloatArray
    a_l: FloatArray
    episode: IntArray
    row_f: IntArray
    row_l: IntArray

    def __len__(self) -> int:
        """Number of observations."""
        return int(self.t.shape[0])

    def select(self, mask: ArrayLike) -> FollowingPairs:
        """Rows where ``mask`` is true; episode numbers are kept as they are."""
        m = np.asarray(mask, dtype=bool)
        return FollowingPairs(**{f.name: getattr(self, f.name)[m] for f in fields(self)})

    def longer_than(self, min_duration: float) -> FollowingPairs:
        """Only the episodes lasting at least ``min_duration`` s (last minus first time stamp)."""
        tab = episode_table(self)
        keep = tab["episode"][tab["duration"] >= min_duration]
        return self.select(np.isin(self.episode, keep))


def following_pairs(
    traj: Trajectories,
    leader_column: str = "leader_id",
    min_gap: float = 0.0,
    max_gap: float = 200.0,
    lateral_max: float | None = None,
    max_step: float | None = None,
) -> FollowingPairs:
    """Follower-leader observations of every row whose leader is named and observed.

    Args:
        traj: Trajectories with an extra column ``leader_column`` (``-1`` = no leader), for
            example from :func:`trajflow.io.read_levelx` with ``extra_columns=("precedingId",)``.
            ``ax``/``ay`` columns, when present, give the accelerations.
        leader_column: Name of the column with the leader's ``uid``.
        min_gap: Rows with ``gap <= min_gap`` are dropped (m).
        max_gap: Rows with ``gap > max_gap`` are dropped (m).
        lateral_max: If given, rows whose ``lateral`` exceeds the half-sum of the two widths plus
            this value (m) are dropped (useful where the named leader may be in another lane).
        max_step: Largest time step (s) inside one episode; default 1.5 times ``traj.dt`` (with
            a single time stamp ``traj.dt`` is NaN and every pair is one episode).

    Returns:
        A :class:`FollowingPairs` sorted by follower, leader and time.

    Raises:
        KeyError: If ``traj`` has no column ``leader_column``.
    """
    lead_all = np.asarray(traj.column(leader_column), dtype=np.int64)
    # exact (uid, time stamp) lookup through an integer key: time stamps -> their rank
    times, t_rank = np.unique(traj.t, return_inverse=True)
    n_t = np.int64(max(times.size, 1))
    key = traj.uid.astype(np.int64) * n_t + t_rank
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    cand = np.flatnonzero(lead_all >= 0)
    want = lead_all[cand] * n_t + t_rank[cand]
    pos = np.minimum(np.searchsorted(sorted_key, want), max(key.size - 1, 0))
    hit = sorted_key[pos] == want if key.size else np.zeros(0, dtype=bool)
    row_l = np.where(hit, order[pos], -1)
    ok = row_l >= 0
    rf, rl = cand[ok], row_l[ok]
    ux, uy = np.cos(traj.heading[rf]), np.sin(traj.heading[rf])
    dx, dy = traj.x[rl] - traj.x[rf], traj.y[rl] - traj.y[rf]
    along = dx * ux + dy * uy
    lateral = np.abs(dy * ux - dx * uy)
    gap = along - (traj.length[rl] + traj.length[rf]) / 2.0
    keep = (gap > min_gap) & (gap <= max_gap)
    if lateral_max is not None:
        keep &= lateral <= (traj.width[rl] + traj.width[rf]) / 2.0 + lateral_max
    rf, rl, ux, uy, gap, lateral = rf[keep], rl[keep], ux[keep], uy[keep], gap[keep], lateral[keep]
    s = np.lexsort((traj.t[rf], lead_all[rf], traj.uid[rf]))
    rf, rl, ux, uy, gap, lateral = rf[s], rl[s], ux[s], uy[s], gap[s], lateral[s]
    if "ax" in traj.columns and "ay" in traj.columns:
        ax, ay = np.asarray(traj.columns["ax"], float), np.asarray(traj.columns["ay"], float)
        a_f, a_l = ax[rf] * ux + ay[rf] * uy, ax[rl] * ux + ay[rl] * uy
    else:
        a_f = a_l = np.full(rf.size, np.nan)
    fol, lea, t = traj.uid[rf], traj.uid[rl], traj.t[rf]
    step = 1.5 * traj.dt if max_step is None else max_step
    new = np.ones(rf.size, dtype=bool)
    if rf.size:
        new[1:] = (fol[1:] != fol[:-1]) | (lea[1:] != lea[:-1]) | (np.diff(t) > step)
    episode = np.cumsum(new) - 1
    return FollowingPairs(
        follower=fol, leader=lea, t=t, gap=gap, lateral=lateral,
        v_f=traj.vx[rf] * ux + traj.vy[rf] * uy, v_l=traj.vx[rl] * ux + traj.vy[rl] * uy,
        a_f=np.asarray(a_f, float), a_l=np.asarray(a_l, float), episode=episode.astype(np.int64),
        row_f=rf.astype(np.int64), row_l=rl.astype(np.int64),
    )  # fmt: skip


def episode_table(pairs: FollowingPairs) -> dict[str, NDArray[Any]]:
    """Summary of the episodes of ``pairs``, one entry per episode.

    Returns:
        Arrays ``episode``, ``follower``, ``leader``, ``t_start``, ``t_end``, ``duration`` (s),
        ``n`` (observations) and ``min_gap`` (m).
    """
    ep = pairs.episode
    if ep.size == 0:
        z = np.zeros(0)
        return {k: z for k in ("episode", "follower", "leader", "t_start", "t_end", "duration",
                               "n", "min_gap")}  # fmt: skip
    ids, first, counts = np.unique(ep, return_index=True, return_counts=True)
    last = first + counts - 1  # rows of one episode are contiguous (sorted output)
    return {
        "episode": ids, "follower": pairs.follower[first], "leader": pairs.leader[first],
        "t_start": pairs.t[first], "t_end": pairs.t[last],
        "duration": pairs.t[last] - pairs.t[first], "n": counts,
        "min_gap": np.minimum.reduceat(pairs.gap, first),
    }  # fmt: skip
