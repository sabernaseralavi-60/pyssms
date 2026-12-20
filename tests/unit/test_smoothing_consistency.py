import json

import numpy as np
import pytest

from trajflow.preprocessing import SMOOTHERS, savitzky_golay, sema, smooth_trajectories
from trajflow.quality import consistency, internal_consistency
from trajflow.trajectories import from_arrays


def test_savitzky_golay_exact_on_polynomials():
    t = np.arange(0.0, 5.0, 0.1)
    x = 1.0 + 2.0 * t - 0.5 * t**2 + 0.1 * t**3
    assert np.allclose(savitzky_golay(x, 11, 3), x, atol=1e-9)
    assert np.allclose(savitzky_golay(x, 11, 3, 1, 0.1), 2.0 - t + 0.3 * t**2, atol=1e-8)
    assert np.allclose(savitzky_golay(x, 11, 3, 2, 0.1), -1.0 + 0.6 * t, atol=1e-6)
    for bad in ({"window": 10}, {"window": 3, "order": 3}, {"deriv": 4}):
        with pytest.raises(ValueError):
            savitzky_golay(x, **{"window": 11, "order": 3, **bad})
    with pytest.raises(ValueError):
        savitzky_golay(x[:5], 11, 3)


def test_savitzky_golay_matches_scipy_interior():
    signal = pytest.importorskip("scipy.signal")
    v = np.random.default_rng(0).normal(size=200)
    ours = savitzky_golay(v, 15, 2)
    ref = signal.savgol_filter(v, 15, 2, mode="interp")
    assert np.allclose(ours, ref, atol=1e-10)


def test_sema_kernel_and_ends():
    v = np.r_[np.zeros(50), 1.0, np.zeros(50)]  # impulse
    out = sema(v, 0.1, 0.5)
    w = out[20:81]
    assert np.allclose(w, w[::-1])  # symmetric
    assert out[50 + 3] / out[50] == pytest.approx(np.exp(-0.3 / 0.5))
    const = np.full(30, 4.0)
    assert np.allclose(sema(const, 0.1, 1.0), 4.0)  # normalised at the ends
    assert np.allclose(sema(const, 0.1, 1.0, causal=True), 4.0)
    c = sema(v, 0.1, 0.5, causal=True)
    assert (c[:50] == 0).all() and c[50] > 0  # no future samples
    with pytest.raises(ValueError):
        sema(v, 0.0, 1.0)


def test_internal_consistency_exact_and_drift():
    t = np.arange(0.0, 20.0, 0.1)
    x = 5.0 * t + 0.25 * t**2
    v, a = 5.0 + 0.5 * t, np.full(t.size, 0.5)
    r = internal_consistency(t, x, v, a)
    assert r["speed_rmse"] < 1e-9 and r["position_drift_max"] < 1e-9
    assert r["accel_rmse"] < 1e-9 and r["speed_drift_max"] < 1e-9 and r["jerk_p99"] < 1e-9
    biased = internal_consistency(t, x, v + 0.2)  # speed bias -> linear position drift
    assert biased["position_drift_final"] == pytest.approx(0.2 * t[-1], rel=1e-6)
    assert "accel_rmse" not in biased
    assert np.isnan(internal_consistency(t[:2], x[:2], v[:2])["speed_rmse"])


def _noisy_traj(noise=0.3, n=2):
    rng = np.random.default_rng(1)
    t = np.arange(0.0, 30.0, 0.1)
    tt, uu, xx, yy, vx = [], [], [], [], []
    for i in range(n):
        x = 10 * i + 15.0 * t + 0.1 * t**2
        tt.append(t), uu.append(np.full(t.size, i + 1))
        xx.append(x + rng.normal(0, noise, t.size)), yy.append(np.full(t.size, 3.5 * i))
        vx.append(np.gradient(xx[-1], t))
    ct = np.concatenate(tt)
    return from_arrays(ct, np.concatenate(uu), np.concatenate(xx), np.concatenate(yy),
                       heading=np.zeros(ct.size), vx=np.concatenate(vx),
                       vy=np.zeros(ct.size), length=4.5, width=1.8, kind="car",
                       source="synthetic")  # fmt: skip


@pytest.mark.parametrize("method,kw", [("moving_average", {"window": 9}), ("sema", {"tau": 0.5}),
                                       ("savitzky_golay", {"window": 21, "order": 2})])
def test_smoothing_improves_consistency(method, kw):
    raw = _noisy_traj()
    sm = smooth_trajectories(raw, causal=False, method=method, **kw)
    before, after = consistency(raw), consistency(sm)
    assert after["n_tracks"] == before["n_tracks"] == 2
    assert after["jerk_p99"]["p50"] < 0.5 * before["jerk_p99"]["p50"]
    assert after["position_drift_max"]["p50"] < before["position_drift_max"]["p50"]
    assert sm.meta["smoothing"]["method"] == method
    true_v = 15.0 + 0.2 * np.unique(raw.t)
    err = np.abs(sm.vx[sm.uid == 1][20:-20] - true_v[20:-20]).mean()
    assert err < 0.5
    json.dumps(after)


def test_smoothing_options_and_short_tracks():
    raw = _noisy_traj()
    assert SMOOTHERS == ("moving_average", "sema", "savitzky_golay")
    with pytest.raises(ValueError):
        smooth_trajectories(raw, method="savitzky_golay")  # causal by default
    with pytest.raises(ValueError):
        smooth_trajectories(raw, method="kalman")
    sm = smooth_trajectories(raw, causal=False, method="savitzky_golay", window=401)
    assert sm.meta["smoothing"]["unsmoothed_tracks"] == 2 and np.array_equal(sm.x, raw.x)
    causal = smooth_trajectories(raw, causal=True, method="sema", tau=0.5)
    assert causal.meta["smoothing"] == {"method": "sema", "causal": True, "tau": 0.5}
    assert consistency(raw, min_rows=10_000)["n_tracks"] == 0
