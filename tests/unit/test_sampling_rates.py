"""Fair comparison across data sets with different sampling rates (NGSIM 10 Hz, LevelX 25 Hz)."""

import numpy as np
import pytest

from trajflow.behavior.car_following import (
    IDM,
    EpisodeData,
    LeaderInput,
    common_grid,
    grid_step,
    resample,
)
from trajflow.fitting import Objective, Problem, calibrate, compare_settings, evaluate

P = {"v0": 30.0, "T": 1.2, "s0": 2.5, "a": 1.4, "b": 2.0, "delta": 4.0}


def _episode(dt, dur=30.0, ep=0, nan_a=False):
    """The same smooth leader motion sampled at step dt; the follower is IDM itself."""
    t = np.round(np.arange(0, dur + dt / 2, dt), 9)
    v = 20 + 3 * np.sin(2 * np.pi * t / 15)
    x = 40 + 20 * t - 3 * 15 / (2 * np.pi) * (np.cos(2 * np.pi * t / 15) - 1)
    lead = LeaderInput(t, x, v)
    s = IDM().simulate(lead, 0.0, 19.0, P)
    a = s.a.copy()
    if nan_a:
        a[::3] = np.nan
    return EpisodeData(ep, 1, lead, s.x, s.v, s.gap, a)


def test_grid_step_rejects_mixed_rates():
    ngsim, highd = _episode(0.1), _episode(0.04)
    assert grid_step([ngsim]) == pytest.approx(0.1) and highd.dt == pytest.approx(0.04)
    with pytest.raises(ValueError, match="different time steps"):
        grid_step([ngsim, highd])
    with pytest.raises(ValueError, match="different time steps"):
        Problem(IDM(), [ngsim, highd], Objective(), budget=5)
    with pytest.raises(ValueError, match="different time steps"):
        evaluate(IDM(), [ngsim, highd], P)


def test_resample_mean_is_identity_on_the_same_step():
    e = _episode(0.1)
    r = resample(e, 0.1)
    for f in ("v", "gap", "a", "x"):
        assert np.allclose(getattr(r, f), getattr(e, f))
    assert np.allclose(r.leader.x_rear, e.leader.x_rear)


def test_resample_25hz_to_10hz_non_integer_ratio():
    e = _episode(0.04)
    r = resample(e, 0.1)
    assert r.dt == pytest.approx(0.1) and r.leader.t.size == 299  # end windows incomplete
    assert r.leader.t[0] == pytest.approx(0.1) and r.leader.t[-1] == pytest.approx(29.9)
    # window means of a smooth signal stay close to the signal at the window centre
    assert np.abs(r.gap - np.interp(r.leader.t, e.leader.t, e.gap)).max() < 0.01
    assert np.allclose(r.leader.x_rear - r.x, r.gap)  # observed gap reproduced exactly
    lin = resample(e, 0.1, "linear")
    assert np.allclose(lin.gap, np.interp(lin.leader.t, e.leader.t, e.gap))


def test_resample_missing_values_and_errors():
    e = _episode(0.04, nan_a=True)
    r = resample(e, 0.1)
    assert np.isfinite(r.a).all()  # NaN ignored within each window
    with pytest.raises(ValueError, match="cannot refine"):
        resample(_episode(0.1), 0.04)
    assert resample(_episode(0.1), 0.04, "linear").dt == pytest.approx(0.04)
    for bad in ({"dt": 0.0}, {"dt": np.nan}, {"dt": 0.1, "method": "cubic"}, {"dt": 100.0}):
        with pytest.raises(ValueError):
            resample(e, **bad)


def test_common_grid_and_fair_calibration_across_rates():
    ngsim = [_episode(0.1, ep=k) for k in range(2)]
    highd = [_episode(0.04, ep=k) for k in range(2)]
    a, b = common_grid(ngsim, highd)
    assert all(e.dt == pytest.approx(0.1) for e in a + b) and len(a) == len(b) == 2
    with pytest.raises(ValueError):
        common_grid()
    assert common_grid(ngsim, dt=0.2)[0][0].dt == pytest.approx(0.2)
    # the same behaviour sampled at two rates gives nearly the same objective on one grid
    fa = evaluate(IDM(), a, P)["rmse_gap"]
    fb = evaluate(IDM(), b, P)["rmse_gap"]
    assert fa < 1e-9 and fb < 0.05
    kw = {"optimizer": "random", "budget": 20, "free": ["T"], "seeds": (0,)}
    ra, rb = calibrate(IDM(), a, **kw), calibrate(IDM(), b, **kw)
    assert ra.config["dt"] == rb.config["dt"] == pytest.approx(0.1)
    assert ra.data["dt"] == pytest.approx(0.1)
    assert compare_settings(ra, rb) == {}
    rc = calibrate(IDM(), ngsim, **{**kw, "budget": 30})
    rd = calibrate(IDM(), highd, **kw)
    diff = compare_settings(rc, rd)
    assert set(diff) == {"dt", "budget"}
    assert compare_settings(rc, rd, keys=("objective",)) == {}
    with pytest.raises(ValueError):
        compare_settings(rc)
