import json
import warnings

import numpy as np
import pytest

pytest.importorskip("scipy")

from trajflow.behavior.lane_change import (  # noqa: E402
    CHOICE_MODELS,
    MNL,
    ChoiceData,
    NestedLogit,
    NLResult,
    cross_validate_choice,
    likelihood_ratio,
    nested_probabilities,
)
from trajflow.behavior.lane_change.nested import _core, _nest_codes, _prep, _scores  # noqa: E402
from trajflow.ml import GroupCV  # noqa: E402
from trajflow.testing import (  # noqa: E402
    check_choice_model,
    synthetic_choices,
    synthetic_nested_choices,
)

NESTS = {"change": ["left", "right"], "stay": ["stay"]}


@pytest.fixture(scope="module")
def nl_data():
    return synthetic_nested_choices(lam=0.5, n=4000, seed=1)


def test_exact_gradient_matches_finite_differences(nl_data):
    d, _, nests = nl_data
    nest, names = _nest_codes(d, nests)
    pr = _prep(d, nest, len(names))
    X, codes, S, y = d.X, d._codes, d.n_situations, d.chosen
    b, lam = np.array([-0.5, 0.3, -0.7, -1.1]), np.array([0.6, 1.0])

    def ll(b, lam):
        return _core(X, codes, S, pr, b, lam)["lp"][y].sum()

    c = _core(X, codes, S, pr, b, lam)
    gb, gl = _scores(X, codes, S, y, pr, lam, c, 2)
    h = 1e-6
    num_b = [(ll(b + e, lam) - ll(b - e, lam)) / (2 * h) for e in np.eye(4) * h]
    num_l = (ll(b, lam + [h, 0]) - ll(b, lam - [h, 0])) / (2 * h)
    assert np.allclose(gb.sum(0), num_b, rtol=1e-6)
    assert gl.sum(0)[0] == pytest.approx(num_l, rel=1e-6)


def test_probabilities_sum_to_one_and_lambda_one_is_mnl(nl_data):
    d, true, nests = nl_data
    b = np.array([true[n] for n in d.names])
    p = nested_probabilities(d, nests, b, {"change": 0.4})
    assert np.allclose(np.bincount(d._codes, weights=p), 1.0)
    p1 = nested_probabilities(d, nests, b, {})
    assert np.allclose(p1, _mnl_p(d, b))
    m = MNL().fit(d)
    r = NestedLogit(nests, fixed={"change": 1.0}).fit(d)
    assert r.names == m.names
    assert np.allclose(r.coef, m.coef, atol=1e-6)
    assert r.loglik == pytest.approx(m.loglik, abs=1e-8)
    assert np.allclose(r.se, m.se, rtol=1e-5) and np.allclose(r.se_robust, m.se_robust, rtol=1e-5)


def _mnl_p(d, b):
    from trajflow.behavior.lane_change.choice import _probs

    return _probs(d.X, d._codes, d.n_situations, b)[0]


def test_recovers_known_parameters(nl_data):
    d, true, nests = nl_data
    r = NestedLogit(nests).fit(d)
    assert isinstance(r, NLResult) and r.converged and not r.at_bound
    assert r.names[-1] == "lambda_change" and r.n_beta == 4
    for row in r.table():
        assert abs(row["coef"] - true[row["name"]]) < 4 * row["se"], row
    lam_row = r.table()[-1]
    assert lam_row["null"] == 1.0 and lam_row["z"] < -5  # lambda far from 1
    both = np.bincount(d._codes, weights=d.alternative != "stay") == 2  # left and right
    assert r.n_informative["change"] == int(both.sum())
    assert r.lambdas["stay"] == 1.0 and r.fixed == {"stay": 1.0}
    lr = likelihood_ratio(MNL().fit(d), r, boundary=True)
    assert lr["df"] == 1 and lr["p"] < 1e-6
    json.dumps(r.describe())
    ev = r.evaluate(d)
    assert ev["loglik"] == pytest.approx(r.loglik, abs=1e-6)


def test_mnl_data_puts_lambda_on_the_bound_with_a_warning():
    d, _ = synthetic_choices()
    with pytest.warns(RuntimeWarning, match="on a bound"):
        r = NestedLogit(NESTS).fit(d)
    assert r.at_bound == ("change",) and r.lambdas["change"] == pytest.approx(1.0)
    assert np.isnan(r.se[-1]) and np.isfinite(r.se[:-1]).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rep = check_choice_model(NestedLogit(NESTS))
    assert "lambda_change" in rep["coef"]


def test_identification_and_nest_errors(nl_data):
    d, _, _ = nl_data
    with pytest.raises(ValueError, match="in no nest"):
        NestedLogit({"change": ["left"], "stay": ["stay"]}).fit(d)
    with pytest.raises(ValueError, match="two nests"):
        NestedLogit({"a": ["left", "right"], "b": ["stay", "left"]}).fit(d)
    with pytest.raises(TypeError):
        NestedLogit({"a": "left"})
    with pytest.raises(ValueError, match="unknown nests"):
        NestedLogit(NESTS, fixed={"x": 1.0})
    with pytest.raises(ValueError, match="bounds"):
        NestedLogit(NESTS, bounds=(1.0, 0.5))
    with pytest.raises(ValueError, match="not identified"):  # one nest holding everything
        NestedLogit({"all": ["left", "right", "stay"]}).fit(d)
    # only one of left/right ever available with stay: lambda_change has no information
    keep = np.flatnonzero(np.bincount(d._codes, weights=d.alternative != "stay") < 2)
    with pytest.raises(ValueError, match="not identified"):
        NestedLogit(NESTS).fit(d.subset(keep))
    assert NestedLogit(NESTS, fixed={"change": 0.5}).fit(d.subset(keep)).names == d.names


def test_weights_and_cross_validation(nl_data):
    d, _, nests = nl_data
    cols = {
        "s": d.situation,
        "alt": d.alternative,
        "ch": d.chosen,
        "x1": d.X[:, 0],
        "x2": d.X[:, 1],
        "g": d.group,
        "w": np.full(d.situation.size, 2.0),
    }
    dw = ChoiceData.from_columns(
        cols, "s", "alt", "ch", ["x1", "x2"], reference="stay", group="g", weight="w"
    )
    r, rw = NestedLogit(nests).fit(d), NestedLogit(nests).fit(dw)
    assert np.allclose(r.coef, rw.coef, atol=1e-5)
    assert rw.loglik == pytest.approx(2 * r.loglik, rel=1e-8)
    cv = cross_validate_choice(NestedLogit(nests), d, GroupCV("chooser", 3, seed=0))
    assert len(cv["folds"]) == 3 and "lambda_change" in cv["folds"][0]["coef"]
    assert cv["aggregate"]["test_loglik_per_situation"]["mean"] < 0


def test_registered():
    assert CHOICE_MODELS["nested_logit"] is NestedLogit
    with pytest.raises(ValueError, match="different situations"):
        d, _ = synthetic_choices(n=300)
        likelihood_ratio(MNL().fit(d), MNL().fit(d.subset(np.arange(100))))
