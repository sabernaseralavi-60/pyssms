"""Follower-leader extraction (Phase 1, slice 1.3): synthetic cases with known answers."""

import numpy as np
import pytest

from trajflow.following import episode_table, following_pairs
from trajflow.trajectories import from_arrays


def _platoon(heading=0.0, n=11, dt=0.1, with_acc=True, gap0=20.0):
    """Leader (uid 7) ahead of follower (uid 3) on a straight line at ``heading``."""
    t = np.arange(n) * dt
    u = np.array([np.cos(heading), np.sin(heading)])
    s_l = gap0 + 4.5 + 15.0 * t  # leader centre along the path (lengths 4.5 and 4.5)
    s_f = 18.0 * t + 0.5 * 1.0 * t**2  # follower accelerates at 1 m/s^2
    v_l, v_f = np.full(n, 15.0), 18.0 + 1.0 * t
    rows = [
        (t, np.full(n, 7), s_l, v_l, np.zeros(n), np.full(n, -1)),
        (t, np.full(n, 3), s_f, v_f, np.ones(n), np.full(n, 7)),
    ]
    tt, uid, s, v, a, lead = (np.concatenate(c) for c in zip(*rows, strict=True))
    cols = {"leader_id": lead}
    if with_acc:
        cols |= {"ax": a * u[0], "ay": a * u[1]}
    return from_arrays(
        tt, uid, s * u[0], s * u[1], heading=np.full(tt.size, heading), vx=v * u[0],
        vy=v * u[1], length=4.5, width=1.8, columns=cols,
    )  # fmt: skip


@pytest.mark.parametrize("heading", [0.0, 0.7, np.pi, -2.0])
def test_gap_speeds_and_accelerations_any_heading(heading):
    p = following_pairs(_platoon(heading))
    t = np.arange(11) * 0.1
    assert len(p) == 11 and set(p.follower) == {3} and set(p.leader) == {7}
    np.testing.assert_allclose(p.t, t)
    np.testing.assert_allclose(p.gap, 20.0 + 15.0 * t - 18.0 * t - 0.5 * t**2, atol=1e-9)
    np.testing.assert_allclose(p.lateral, 0.0, atol=1e-9)
    np.testing.assert_allclose(p.v_f, 18.0 + t, atol=1e-9)
    np.testing.assert_allclose(p.v_l, 15.0, atol=1e-9)
    np.testing.assert_allclose(p.a_f, 1.0, atol=1e-9)
    np.testing.assert_allclose(p.a_l, 0.0, atol=1e-9)
    assert set(p.episode) == {0}


def test_no_accelerations_gives_nan_and_rows_point_back():
    tr = _platoon(with_acc=False)
    p = following_pairs(tr)
    assert np.isnan(p.a_f).all() and np.isnan(p.a_l).all()
    assert (tr.uid[p.row_f] == 3).all() and (tr.uid[p.row_l] == 7).all()
    np.testing.assert_array_equal(tr.t[p.row_f], tr.t[p.row_l])


def test_filters_gap_lateral_and_missing_leader_rows():
    tr = _platoon(gap0=1.0)  # gap shrinks from 1 m and becomes negative
    p = following_pairs(tr)
    assert (p.gap > 0).all() and len(p) < 11
    assert len(following_pairs(_platoon(), max_gap=19.0)) < 11
    # leader shifted sideways by 3 m: kept by default, dropped with a lateral limit
    sh = _platoon()
    y = np.where(sh.uid == 7, sh.y + 3.0, sh.y)
    side = from_arrays(sh.t, sh.uid, sh.x, y, sh.heading, sh.vx, sh.vy, 4.5, 1.8,
                       columns=dict(sh.columns))  # fmt: skip
    assert len(following_pairs(side)) == 11
    assert len(following_pairs(side, lateral_max=0.5)) == 0
    # leader observed only at half of the time stamps
    keep = (sh.uid == 3) | (np.round(sh.t * 10) % 2 == 0)
    assert len(following_pairs(sh.select(keep))) == 6


def test_episodes_split_on_gap_in_time_and_on_leader_change():
    tr = _platoon(n=21)
    drop = (tr.uid == 3) & (np.round(tr.t * 10) >= 8) & (np.round(tr.t * 10) <= 11)
    p = following_pairs(tr.select(~drop))
    tab = episode_table(p)
    assert tab["episode"].tolist() == [0, 1]
    np.testing.assert_allclose(tab["t_start"], [0.0, 1.2])
    np.testing.assert_allclose(tab["duration"], [0.7, 0.8])
    assert tab["n"].tolist() == [8, 9]
    assert len(p.longer_than(0.75)) == 9
    assert len(following_pairs(tr.select(~drop), max_step=1.0).longer_than(1.9)) == 17


def test_requires_leader_column_and_handles_empty():
    tr = _platoon()
    bare = from_arrays(tr.t, tr.uid, tr.x, tr.y)
    with pytest.raises(KeyError, match="leader_id"):
        following_pairs(bare)
    none = from_arrays(tr.t, tr.uid, tr.x, tr.y, columns={"leader_id": np.full(len(tr), -1)})
    p = following_pairs(none)
    assert len(p) == 0 and episode_table(p)["n"].size == 0
