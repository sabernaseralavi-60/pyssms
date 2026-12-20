import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from trajflow.behavior.gap_acceptance import (  # noqa: E402
    GAP_ESTIMATORS,
    AcceptanceModel,
    Greenshields,
    MaximumLikelihood,
    ProbitAcceptance,
    Raff,
    acceptance_choice_data,
    crossing_times,
    offered_gaps,
)
from trajflow.behavior.lane_change import MNL  # noqa: E402
from trajflow.testing import check_gap_estimator, synthetic_gaps  # noqa: E402
from trajflow.trajectories import from_arrays  # noqa: E402


def test_crossing_times_interpolation_direction_and_vertices():
    t = np.arange(0.0, 5.0)
    x = np.r_[np.arange(5.0) * 2.0 - 4.0, 4.0 - np.arange(5.0) * 2.0, np.full(5, 10.0)]
    tr = from_arrays(np.tile(t, 3), np.repeat([1, 2, 3], 5), x, np.zeros(15))
    # vertical line x = 1 from y = -1 to y = 1; uid 1 moves +x, uid 2 moves -x, uid 3 never
    out = crossing_times(tr, (1.0, -1.0), (1.0, 1.0))
    assert out["uid"].tolist() == [1, 2] or out["uid"].tolist() == [2, 1]
    assert np.allclose(np.sort(out["t"]), [1.5, 2.5])  # uid 2 at 1.5, uid 1 at 2.5
    fwd = crossing_times(tr, (1.0, -1.0), (1.0, 1.0), direction=1)
    bwd = crossing_times(tr, (1.0, -1.0), (1.0, 1.0), direction=-1)
    assert fwd["uid"].size == 1 and bwd["uid"].size == 1 and fwd["uid"][0] != bwd["uid"][0]
    on = crossing_times(tr, (0.0, -1.0), (0.0, 1.0), uids=[1])  # a sample exactly on the line
    assert out["t"].dtype.kind == "f" and np.allclose(on["t"], [2.0])
    assert crossing_times(tr, (1.0, 5.0), (1.0, 6.0))["t"].size == 0  # outside the segment


def test_offered_gaps_definitions_and_censoring():
    c = np.array([12.0, 13.0, 20.0, 30.0, 95.0])
    obs = offered_gaps(
        subject=[1, 2, 3, 4, 5, 6],
        arrival=[10.0, 25.0, 2.0, 21.0, 31.0, 50.0],
        departure=[13.5, 25.5, 14.0, np.nan, 96.0, 40.0],
        conflicts=c,
        observed=(5.0, 100.0),
        covariates={"v": [1, 2, 3, 4, 5, 6]},
    )
    st = dict(zip(obs.subjects["subject"].tolist(), obs.subjects["status"].tolist(), strict=True))
    assert st == {
        1: "accepted_gap",
        2: "accepted_lag",
        3: "left_censored",
        4: "right_censored",
        5: "accepted_gap",
        6: "invalid",
    }
    s1 = obs.subset(obs.subject == 1)
    assert s1.kind.tolist() == ["lag", "gap", "gap"]
    assert np.allclose(s1.size, [2.0, 1.0, 7.0]) and s1.accepted.tolist() == [False, False, True]
    assert np.allclose(s1.wait, [0.0, 2.0, 3.0]) and s1.n_rejected_before.tolist() == [0, 1, 2]
    s2 = obs.subset(obs.subject == 2)
    assert s2.kind.tolist() == ["lag"] and s2.size[0] == pytest.approx(5.0) and s2.accepted[0]
    s4 = obs.subset(obs.subject == 4)  # rejected until the window ends; open gap is no row
    assert s4.accepted.sum() == 0 and np.allclose(s4.size, [9.0, 65.0])
    s5 = obs.subset(obs.subject == 5)  # accepted gap closes after t1: lower bound
    assert s5.size_censored.tolist() == [False, True] and s5.size[-1] == pytest.approx(5.0)
    assert np.isnan(s5.end[-1]) and s5.covariates["v"].tolist() == [5, 5]
    d = obs.describe()
    assert d["status"]["left_censored"] == 1 and d["rows"]["gap"]["size_censored"] == 1
    json.dumps(d)
    ps = obs.per_subject()
    i = ps["subject"].tolist().index(1)
    assert ps["max_rejected"][i] == 2.0 and ps["accepted"][i] == 7.0 and ps["n_rejected"][i] == 2
    assert obs.column("lag").sum() == 4 and obs.column("v").size == len(obs)
    with pytest.raises(KeyError):
        obs.column("nope")
    per = offered_gaps([1], [10.0], [13.5], {1: [11.0, 15.0]}, observed=(0.0, 50.0))
    assert per.size.tolist() == [1.0, 4.0]
    with pytest.raises(ValueError):
        offered_gaps([1], [1.0], [2.0], c, observed=(5.0, 1.0))


def _obs(sizes, accepted, kinds=None):
    n = len(sizes)
    kinds = ["lag"] * n if kinds is None else kinds
    from trajflow.behavior.gap_acceptance import GapObservations

    z = np.zeros(n)
    return GapObservations(
        np.arange(n),
        np.array(kinds),
        np.zeros(n, np.int64),
        np.asarray(sizes, float),
        np.asarray(accepted, bool),
        z,
        z,
        np.zeros(n, bool),
        z,
        np.zeros(n, np.int64),
    )


def test_raff_and_greenshields_by_hand():
    # accepted 3, 4, 6; rejected 1, 2, 5: A(t) - R(t) crosses 0 between 2 and 3
    r = Raff().fit(_obs([3, 4, 6, 1, 2, 5], [1, 1, 1, 0, 0, 0]))
    # at t=2: A=0, R=1 (only 5 > 2) -> D=-1; at t=3: A=1, R=1 -> D=0 -> t = 3
    assert r.critical_gap == pytest.approx(3.0)
    assert r.details["n_accepted"] == 3 and r.details["n_rejected"] == 3
    with pytest.raises(ValueError):
        Raff().fit(_obs([1, 2], [1, 1]))
    g = Greenshields(bin_width=1.0, min_count=1).fit(
        _obs([0.5, 0.6, 1.5, 1.6, 2.5, 2.6], [0, 0, 0, 1, 1, 1])
    )
    # shares 0 (centre 0.5), 0.5 (1.5), 1 (2.5): first reaches 0.5 at 1.5
    assert g.critical_gap == pytest.approx(1.5) and g.details["monotone"]
    json.dumps(g.describe())


def test_maximum_likelihood_recovers_distribution():
    obs, truth = synthetic_gaps(n_subjects=800, seed=1)
    r = MaximumLikelihood().fit(obs)
    d = r.details
    assert d["converged"] and d["n_inconsistent"] == 0
    assert abs(d["mu"] - truth["mu"]) < 4 * d["se_mu"]
    assert abs(np.log(d["sigma"]) - np.log(truth["sigma"])) < 4 * d["se_log_sigma"]
    assert abs(r.critical_gap - truth["median"]) < 4 * r.se
    rn = MaximumLikelihood("normal").fit(obs)
    assert abs(rn.critical_gap - truth["mean"]) < 0.3
    with pytest.raises(ValueError):
        MaximumLikelihood("gamma")


def test_ml_inconsistent_and_right_censored_counted():
    c = np.array([10.0, 12.0, 20.0, 21.0, 40.0])
    obs = offered_gaps(
        [1, 2, 3, 4], [9.0, 9.5, 11.0, 39.0], [20.0, 9.6, np.nan, 39.5], c, observed=(0.0, 60.0)
    )
    # 1: rejected lag 1 and gap 2, accepted gap 1 -> inconsistent
    with pytest.warns(RuntimeWarning, match="singular"):  # sigma not identified here
        r = MaximumLikelihood().fit(obs)
    assert r.details["n_inconsistent"] == 1 and r.details["n_right_censored"] == 1
    assert r.details["hessian_singular"] and np.isnan(r.se)
    with pytest.warns(RuntimeWarning):
        assert MaximumLikelihood(right_censored=False).fit(obs).details["n_right_censored"] == 0


def test_acceptance_models_against_statsmodels_and_mnl():
    sm = pytest.importorskip("statsmodels.api")
    obs, _ = synthetic_gaps(n_subjects=600, seed=2)
    attrs = ["size", "wait", "lag"]
    X = np.column_stack([np.ones(len(obs))] + [obs.column(a) for a in attrs])
    y = obs.accepted.astype(float)
    for model, ref in ((AcceptanceModel(attrs), sm.Logit), (ProbitAcceptance(attrs), sm.Probit)):
        r = model.fit(obs)
        s = ref(y, X).fit(disp=0)
        assert r.converged
        assert np.allclose(r.coef, s.params, atol=1e-6)
        assert np.allclose(r.se, s.bse, rtol=1e-4)
        assert r.loglik == pytest.approx(s.llf, abs=1e-6)
        assert r.loglik_null == pytest.approx(s.llnull, abs=1e-6)
        cg, se = r.critical_gap_at(0.5)
        p = r.predict_proba(obs)
        assert 0 < p.min() and p.max() <= 1 and np.isfinite(se) and 3 < cg < 6
        json.dumps(r.describe())
    m = MNL().fit(acceptance_choice_data(obs, attrs))
    lg = AcceptanceModel(attrs).fit(obs)
    assert np.allclose(m.coef, lg.coef, atol=1e-6) and m.names[0] == "asc_accept"
    assert np.allclose(m.se_robust, lg.se_robust, rtol=1e-5)  # both clustered by subject


def test_acceptance_errors_and_censored_rows():
    with pytest.raises(ValueError, match="all offers"):
        AcceptanceModel().fit(_obs([1, 2, 3], [1, 1, 1]))
    with pytest.raises(ValueError, match="link"):
        AcceptanceModel(link="cauchit")
    with pytest.raises(TypeError):
        AcceptanceModel("size")
    with pytest.raises(ValueError, match="collinear"):
        AcceptanceModel(["size", "size"]).fit(_obs([1, 2, 3, 4], [0, 1, 0, 1]))
    obs = offered_gaps([1, 2], [10.0, 11.0], [10.5, 30.0], [12.0, 14.0, 29.0], observed=(0.0, 31.0))
    r = AcceptanceModel().fit(obs)
    assert r.n_size_censored == 1


def test_registry_and_conformance():
    for name in ("raff", "greenshields", "maximum_likelihood", "logit", "probit"):
        assert name in GAP_ESTIMATORS
        rep = check_gap_estimator(GAP_ESTIMATORS[name]())
        assert 2.5 < rep["critical_gap"] < 6.5
    with pytest.raises(TypeError):
        GAP_ESTIMATORS.register("x", 1)
