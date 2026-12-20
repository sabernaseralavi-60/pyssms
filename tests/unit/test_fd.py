"""Fundamental diagrams: model library, fitting, bootstrap and stationary periods."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from trajflow.behavior.car_following.base import Param  # noqa: E402
from trajflow.flow import (  # noqa: E402
    FD_MODELS,
    FDModel,
    FDPoints,
    Region,
    VirtualDetector,
    bootstrap_fd,
    cumulative_counts,
    fit_fd,
    passages,
    stationary_periods,
    stochastic_fd,
)
from trajflow.flow.fd import Greenshields, _bin_weights  # noqa: E402
from trajflow.testing import (  # noqa: E402
    ConformanceError,
    check_fd_model,
    synthetic_fd_points,
    synthetic_stream,
)


@pytest.mark.parametrize("name", sorted(FD_MODELS))
def test_builtin_models_conform(name):
    r = check_fd_model(FD_MODELS[name])
    assert r["capacity"] > 0 and r["critical_density"] > 0


def test_closed_form_capacities_match_numeric():
    for cls in FD_MODELS.values():
        m = cls()
        assert m.capacity() == pytest.approx(FDModel.capacity(m), rel=1e-6)


def test_noisy_recovery_speed_and_flow_targets():
    truth = {"vf": 28.0, "kj": 0.12}
    pts = synthetic_fd_points("greenshields", truth, n=3000, noise=1.0, seed=3)
    for target in ("speed", "flow"):
        f = fit_fd(pts, "greenshields", target=target)
        assert f.params["vf"] == pytest.approx(28.0, rel=0.03)
        assert f.params["kj"] == pytest.approx(0.12, rel=0.03)
    assert f.rmse > 0
    json.dumps(f.describe())


def test_fixed_parameter_and_density_bin_weights():
    pts = synthetic_fd_points("triangular", n=400, noise=0.5, seed=1)
    f = fit_fd(pts, "triangular", fixed={"kj": 0.13}, weights="density_bins")
    assert f.params["kj"] == 0.13
    assert f.params["vf"] == pytest.approx(30.0, rel=0.03)
    k = np.r_[np.full(90, 0.01), np.full(10, 0.09)]
    w = _bin_weights(k, 2)
    assert w[:90].sum() == pytest.approx(w[90:].sum())


def test_quantile_curves_cover_the_scatter():
    pts = synthetic_fd_points("greenshields", n=4000, noise=2.0, seed=5)
    fits = stochastic_fd(pts, "greenshields", quantiles=(0.1, 0.5, 0.9))
    for tau, f in fits.items():
        below = np.mean(pts.speed <= f.predict(pts.density))
        assert below == pytest.approx(tau, abs=0.03)
        assert f.loss == "quantile"
    k = np.array([0.03, 0.06])
    assert np.all(fits[0.9].predict(k) > fits[0.5].predict(k))


def test_bootstrap_interval_contains_truth():
    pts = synthetic_fd_points("underwood", {"vf": 30.0, "kc": 0.03}, n=600, noise=1.5, seed=2,
                              k_max=0.1)  # fmt: skip
    b = bootstrap_fd(pts, "underwood", n_boot=60, by_group=False, seed=1)
    lo, hi = b.intervals["capacity"]
    assert lo < 30 * 0.03 / np.e < hi
    assert b.n_failed == 0 and b.samples["vf"].size == 60
    json.dumps(b.describe())


def test_registry_accepts_plugins_and_rejects_invalid():
    class Linear2(Greenshields):
        name = "linear2"

    FD_MODELS.register("linear2", Linear2)
    try:
        assert FD_MODELS["linear2"] is Linear2
        check_fd_model(Linear2)
    finally:
        FD_MODELS.unregister("linear2")
    with pytest.raises(TypeError):
        FD_MODELS.register("bad", type("Bad", (), {"params": ()}))

    class Rising(FDModel):
        name = "rising"
        params = (Param("a", "m/s", 1.0, 0.1, 10.0, "slope"),)

        def speed(self, k, params=None):
            return self.check(params)["a"] * np.asarray(k, float) * 100

    with pytest.raises(ConformanceError):
        check_fd_model(Rising)


def test_points_from_detector_aggregates_and_arrays():
    tr = synthetic_stream(np.arange(0, 600, 2.0), 20.0, s_range=(-10, 300))
    sv = passages(tr, VirtualDetector((100.0, 5.0), (100.0, -5.0)))
    pts = FDPoints.from_aggregates(sv.aggregate(60.0, start=60.0, end=540.0))
    assert np.allclose(pts.density, 0.5 / 20) and np.allclose(pts.speed, 20)
    p2 = FDPoints.from_arrays([0.02, 0.04], flow=[0.5, 0.6])
    assert p2.speed.tolist() == pytest.approx([25.0, 15.0])
    with pytest.raises(ValueError):
        FDPoints.from_arrays([0.02], flow=[0.5], speed=[20])
    assert FDPoints.concat([p2, p2]).group.tolist() == [0, 1, 2, 3]


def test_edie_points_of_stationary_states_recover_greenshields():
    m, truth = Greenshields(), {"vf": 30.0, "kj": 0.12}
    parts = []
    for k in np.linspace(0.01, 0.1, 10):
        v = float(m.speed(k, truth))
        h = 1 / (k * v)
        tr = synthetic_stream(np.arange(-400, 900, h), v, s_range=(-10, 410), dt=0.1)
        parts.append(FDPoints.from_regions(tr, [Region.rectangle(100, 100 + 40 * h, 0, 400)]))
    pts = FDPoints.concat(parts)
    assert np.allclose(pts.flow, pts.density * m.speed(pts.density, truth), rtol=1e-6)
    f = fit_fd(pts, "greenshields")
    assert f.params == pytest.approx(truth, rel=1e-4)


def test_stationary_periods_split_at_a_change_of_demand():
    rng = np.random.default_rng(4)
    a = np.r_[np.cumsum(rng.exponential(1 / 0.3, 400)), 0.0]
    a = np.sort(a[a < 900])
    a = np.r_[a, 900 + np.cumsum(rng.exponential(1 / 0.7, 700))]
    a = a[a < 1800]
    tr = synthetic_stream(a, 25.0, s_range=(-10, 410), dt=0.2)
    c = cumulative_counts(tr, [0, 200, 400], t0=30.0)
    p = stationary_periods(c, 30.0, window=4, end=1800.0)
    assert len(p) >= 2
    assert np.any(np.abs(p.end - 900) < 130) or np.any(np.abs(p.start - 900) < 130)
    slow = p.rate[p.end <= 960]
    fast = p.rate[p.start >= 840]
    assert slow.size and fast.size
    assert np.allclose(slow, 0.3, rtol=0.2) and np.allclose(fast, 0.7, rtol=0.2)
    pts = FDPoints.from_regions(tr, p.regions(0, 400))
    assert np.allclose(pts.speed, 25.0)
    json.dumps(p.describe())
