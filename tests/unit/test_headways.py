import json
import math

import numpy as np
import pytest

from trajflow.behavior.car_following.base import Param
from trajflow.context import RoadCoordinates
from trajflow.flow import (
    DISTRIBUTIONS,
    VirtualDetector,
    compare_distributions,
    count_dispersion,
    desired_speeds,
    fit_distribution,
    goodness_of_fit,
    headway_dependence,
    passages,
    space_headways,
)
from trajflow.flow.headways import Distribution
from trajflow.testing import ConformanceError, check_distribution, synthetic_stream

pytest.importorskip("scipy")


@pytest.mark.parametrize("name", sorted(DISTRIBUTIONS))
def test_builtin_families_conform(name):
    rep = check_distribution(DISTRIBUTIONS[name])
    assert rep["name"] == name


def test_closed_form_recovery():
    rng = np.random.default_rng(3)
    f = fit_distribution(rng.exponential(1 / 0.4, 20000), "exponential")
    assert f.params["lam"] == pytest.approx(0.4, rel=0.03) and f.method == "closed-form ML"
    f = fit_distribution(0.8 + rng.exponential(2.0, 20000), "shifted_exponential")
    assert f.params["tau"] == pytest.approx(0.8, abs=1e-3)
    assert f.params["lam"] == pytest.approx(0.5, rel=0.03)
    f = fit_distribution(rng.lognormal(0.5, 0.4, 20000), "lognormal")
    assert f.params["mu"] == pytest.approx(0.5, abs=0.01)
    assert f.params["sigma"] == pytest.approx(0.4, rel=0.02)
    f = fit_distribution(rng.gamma(3.0, 1 / 1.5, 20000), "gamma")
    assert f.params["a"] == pytest.approx(3.0, rel=0.04)
    assert f.params["lam"] == pytest.approx(1.5, rel=0.04)
    assert f.aic == pytest.approx(4 - 2 * f.loglik)
    assert f.bic == pytest.approx(2 * math.log(f.n) - 2 * f.loglik)


def test_erlang_profile_finds_integer_shape():
    x = np.random.default_rng(1).gamma(3, 1 / 0.5, 10000)
    f = fit_distribution(x, "erlang")
    assert f.params["k"] == 3.0
    with pytest.raises(ValueError):
        DISTRIBUTIONS["erlang"]().check({"k": 2.5})


def test_fixed_parameters_and_exclusions():
    x = np.r_[np.random.default_rng(2).gamma(2, 1.0, 3000), [np.nan, -1.0, 0.0]]
    f = fit_distribution(x, "gamma", fixed={"a": 2.0})
    assert f.params["a"] == 2.0 and f.n_excluded == 3 and f.n == 3000
    assert f.params["lam"] == pytest.approx(1.0, rel=0.05)
    assert f.aic == pytest.approx(2 - 2 * f.loglik)


def test_cowan_m3_tail_method():
    d = DISTRIBUTIONS["cowan_m3"]()
    x = d.sample(40000, {"phi": 0.4, "lam": 0.35, "h0": 1.2}, 5)
    f = fit_distribution(x, "cowan_m3", threshold=5.0)
    assert f.params["h0"] == pytest.approx(1.2)
    assert f.params["phi"] == pytest.approx(0.4, abs=0.02)
    assert f.params["lam"] == pytest.approx(0.35, rel=0.04)
    assert math.isnan(f.aic) and "h* = 5" in f.method


def test_branston_recovery_and_model_choice():
    d = DISTRIBUTIONS["branston"]()
    true = {"phi": 0.6, "lam": 0.25, "mu": 0.3, "sigma": 0.25}
    x = d.sample(6000, true, 7)
    f = fit_distribution(x, "branston")
    assert f.params["phi"] == pytest.approx(0.6, abs=0.06)
    assert f.params["lam"] == pytest.approx(0.25, rel=0.12)
    assert f.params["mu"] == pytest.approx(0.3, abs=0.04)
    cmp = compare_distributions(x, ("exponential", "lognormal", "branston"))
    assert cmp.best == "branston"
    json.dumps(cmp.describe(), default=float)


def test_buckley_density_and_free_part():
    d = DISTRIBUTIONS["buckley"]()
    p = {"phi": 0.0, "lam": 0.3, "mu": 0.5, "sigma": 0.3}
    h = np.linspace(0.01, 60, 20001)
    f = d.pdf(h, p)
    assert np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(h)) == pytest.approx(1.0, abs=2e-3)
    # far beyond the empty zone the free density is exponential with rate lam
    tail = np.log(d.pdf(np.array([20.0, 30.0]), p))
    assert (tail[0] - tail[1]) / 10 == pytest.approx(0.3, rel=1e-3)


def test_goodness_of_fit_accepts_true_and_rejects_wrong_family():
    rng = np.random.default_rng(11)
    x = rng.exponential(3.0, 400)
    g = goodness_of_fit(fit_distribution(x, "exponential"), x, n_boot=99, seed=1)
    assert g.ks_p > 0.05 and g.ad_p > 0.05 and g.chi2_df == 8 and g.n_failed == 0
    y = rng.lognormal(0.7, 0.3, 400)
    g = goodness_of_fit(fit_distribution(y, "exponential"), y, n_boot=99, seed=1)
    assert g.ks_p < 0.05 and g.ad_p < 0.05 and g.chi2_p < 1e-6
    json.dumps(g.describe())


def test_compare_picks_lognormal_and_keeps_failures():
    y = np.random.default_rng(4).lognormal(0.7, 0.4, 3000)
    cmp = compare_distributions(y, ("exponential", "gamma", "lognormal", "cowan_m3"),
                                options={"cowan_m3": {"threshold": 1e6}})
    assert cmp.best == "lognormal"
    assert cmp.rows[-1]["model"] == "cowan_m3" and cmp.rows[-1]["error"]


def test_count_dispersion_identifies_arrival_processes():
    rng = np.random.default_rng(0)
    pois = np.cumsum(rng.exponential(2.0, 5000))
    r = count_dispersion(pois, 60.0)
    assert r.suggestion == "poisson" and r.index == pytest.approx(1.0, abs=0.25)
    regular = np.cumsum(1.8 + 0.4 * rng.random(5000))
    assert count_dispersion(regular, 60.0).suggestion == "binomial"
    # platoons of 1-6 vehicles 1 s apart, platoons Poisson
    starts = np.cumsum(rng.exponential(12.0, 1500))
    plat = np.concatenate([s + np.arange(rng.integers(1, 7)) for s in starts])
    r = count_dispersion(plat, 60.0)
    assert r.suggestion == "negative_binomial" and r.moments["r"] > 0
    with pytest.raises(ValueError):
        count_dispersion([1.0, 2.0], 60.0)


def test_space_headways_on_a_platoon_are_exact():
    v, h, L = 20.0, 2.0, 5.0
    arr = np.arange(0, 120, h)
    tr = synthetic_stream(arr, v, np.where(np.arange(arr.size) % 2, 2, 1), length=L)
    times = np.array([60.01, 70.03])
    sh = space_headways(tr, times, lane_column="lane_id", s_lo=0, s_hi=500)
    assert len(sh) > 0
    np.testing.assert_allclose(sh.spacing, 2 * v * h, atol=1e-9)  # same lane every 2nd car
    np.testing.assert_allclose(sh.gap, 2 * v * h - L, atol=1e-9)
    np.testing.assert_allclose(sh.speed, v)
    assert sh.n_without_leader == 2 * times.size  # the front car of each lane, each time
    one = space_headways(tr, times, s_lo=0, s_hi=500)  # no lane column: one lane
    np.testing.assert_allclose(one.spacing, v * h, atol=1e-9)
    assert sh.describe()["per_lane"]["1"]["mean_spacing"] == pytest.approx(80.0)


def test_desired_speeds_censoring_removes_bias():
    rng = np.random.default_rng(8)
    n = 6000
    desired = rng.normal(30.0, 3.0, n)
    # half the drivers follow a leader whose speed is independent of their desired speed;
    # a follower drives min(desired, leader) and is censored when the leader is slower
    leader = rng.normal(28.0, 3.0, n)
    follows = rng.random(n) < 0.5
    cons = follows & (leader < desired)
    obs = np.where(cons, leader, desired)
    r = desired_speeds(obs, constrained=cons, model="normal")
    assert r.n_free + r.n_constrained == n
    assert r.quantile(0.5) == pytest.approx(30.0, abs=0.3)
    assert r.fit.params["mu"] == pytest.approx(30.0, abs=0.2)
    assert r.fit.params["sd"] == pytest.approx(3.0, abs=0.2)
    assert np.median(obs) < 29.0  # naive estimate biased low
    assert r.cdf(np.array([0.0, 100.0])).tolist() == [0.0, pytest.approx(1.0)]
    json.dumps(r.describe())


def test_desired_speeds_from_single_vehicle_data():
    arr = np.array([0.0, 1.0, 10.0, 11.5, 30.0])
    tr = synthetic_stream(arr, np.array([30.0, 25.0, 32.0, 28.0, 31.0]))
    rc = RoadCoordinates.from_axis((1.0, 0.0))
    sv = passages(tr, VirtualDetector.across(rc, 250.0))
    r = desired_speeds(sv, threshold=5.0)
    # headways at s = 250 m: the first is NaN; cars 2 and 4 follow closely
    assert (r.n_free, r.n_constrained, r.n_excluded) == (2, 2, 1)
    assert r.settings["threshold"] == 5.0


def test_headway_dependence():
    rng = np.random.default_rng(6)

    class D:
        pass

    iid = D()
    iid.headway = rng.exponential(2.0, 4000)
    iid.speed = rng.normal(30, 2, 4000)
    iid.lane = np.zeros(4000, int)
    r = headway_dependence(iid)
    assert abs(r["lag"]["1"]["rho"]) < 0.05 and r["lag"]["1"]["p"] > 0.001
    ar = D()
    e = rng.normal(size=4000)
    z = np.zeros(4000)
    for i in range(1, 4000):
        z[i] = 0.6 * z[i - 1] + e[i]
    ar.headway, ar.speed, ar.lane = np.exp(z), iid.speed, iid.lane
    assert headway_dependence(ar)["lag"]["1"]["rho"] > 0.4


def test_registry_extension_and_validation():
    class Uniform(Distribution):
        name = "uniform_test"
        params = (Param("b", "s", 5.0, 0.1, 100.0, "upper end"),)

        def logpdf(self, x, params=None):
            p, x = self.check(params), np.asarray(x, float)
            return np.where((x >= 0) & (x <= p["b"]), -math.log(p["b"]), -np.inf)

        def cdf(self, x, params=None):
            p = self.check(params)
            return np.clip(np.asarray(x, float) / p["b"], 0, 1)

        def sample(self, n, params=None, seed=0):
            return np.random.default_rng(seed).uniform(0, self.check(params)["b"], n)

        def fit(self, x, fixed=None, **options):
            return {"b": float(np.max(x))}, "ML (maximum)"

    DISTRIBUTIONS.register("uniform_test", Uniform)
    try:
        assert check_distribution(Uniform)["fit"]["b"] == pytest.approx(5.0, rel=0.01)
        assert fit_distribution([1.0, 2.0, 4.0], "uniform_test").params["b"] == 4.0
    finally:
        DISTRIBUTIONS.unregister("uniform_test")
    with pytest.raises(TypeError):
        DISTRIBUTIONS.register("bad", type("Bad", (), {"params": ()}))

    class Wrong(Uniform):
        def cdf(self, x, params=None):
            return 0.5 * super().cdf(x, params)

    with pytest.raises(ConformanceError):
        check_distribution(Wrong)
