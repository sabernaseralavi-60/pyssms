"""Biogeme adapters: cross-checks against the own MNL/NL and recovery of known parameters.

Skipped when the optional extra ``choice`` (biogeme) is not installed (as in CI).
"""

import json
import os
import warnings

import numpy as np
import pytest

pytest.importorskip("biogeme")

from trajflow.behavior.lane_change import (  # noqa: E402
    CHOICE_MODELS,
    MNL,
    BiogemeLatentClass,
    BiogemeMixedLogit,
    BiogemeMNL,
    BiogemeNestedLogit,
    NestedLogit,
    compare_choice_models,
)
from trajflow.behavior.lane_change.biogeme_adapter import to_wide  # noqa: E402
from trajflow.ml import GroupCV  # noqa: E402
from trajflow.testing import (  # noqa: E402
    synthetic_choices,
    synthetic_nested_choices,
    synthetic_panel_choices,
)


def _by_name(res):
    return dict(zip(res.names, res.coef, strict=True)), dict(zip(res.names, res.se, strict=True))


def test_wide_format():
    d, _ = synthetic_choices(n=50)
    df, alts = to_wide(d)
    assert alts == ["left", "right", "stay"] and len(df) == 50
    assert set(df["CHOICE"]) <= {1, 2, 3}
    av = df[["av_1", "av_2", "av_3"]].to_numpy()
    assert (av[:, 2] == 1).all() and av.sum() == d.situation.size
    assert (np.diff(df["ID"]) >= 0).all()


def test_mnl_and_nested_logit_agree_with_own_implementation(tmp_path):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        d, _, nests = synthetic_nested_choices(n=3000, seed=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pairs = [
                (MNL().fit(d), BiogemeMNL().fit(d)),
                (NestedLogit(nests).fit(d), BiogemeNestedLogit(nests).fit(d)),
            ]
    finally:
        os.chdir(cwd)
    assert list(tmp_path.iterdir()) == []  # Biogeme wrote nothing into the working folder
    for own, bg in pairs:
        assert own.names == bg.names and bg.converged
        c_own, s_own = _by_name(own)
        c_bg, s_bg = _by_name(bg)
        for n in own.names:
            assert c_bg[n] == pytest.approx(c_own[n], abs=1e-5), n
            assert s_bg[n] == pytest.approx(s_own[n], rel=1e-3), n
        assert bg.loglik == pytest.approx(own.loglik, abs=1e-6)
        assert bg.loglik_null == pytest.approx(own.loglik_null)
        assert np.allclose(bg.predict_proba(d), own.predict_proba(d), atol=1e-6)
        json.dumps(bg.describe())


def test_mixed_logit_panel_recovers_random_coefficient():
    d, true = synthetic_panel_choices(sd=1.0, n_choosers=300, per=8, seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = BiogemeMixedLogit(["x1"], draws=200, seed=1).fit(d)
    c, s = _by_name(r)
    assert r.converged and "sd_x1" in r.names
    assert abs(abs(c["sd_x1"]) - true["sd_x1"]) < 4 * s["sd_x1"]
    for n in ("x1", "x2", "asc_left", "asc_right"):
        assert abs(c[n] - true[n]) < 4 * s[n], n
    assert r.loglik > MNL().fit(d).loglik + 10  # heterogeneity found
    p = r.predict_proba(d)
    assert np.allclose(np.bincount(d._codes, weights=p), 1.0)
    assert r.n_groups == 300


def test_latent_class_and_comparison_on_same_splits():
    d, _ = synthetic_panel_choices(sd=1.0, n_choosers=200, per=8, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = BiogemeLatentClass(2, class_specific=["x1"]).fit(d)
        out = compare_choice_models(
            {"mnl": (MNL(), d), "lc": (BiogemeLatentClass(2, ["x1"]), d)},
            GroupCV("chooser", 2, seed=0),
        )
    assert {"x1_class1", "x1_class2", "gamma_class2", "x2"} <= set(r.names)
    assert sum(r.shares.values()) == pytest.approx(1.0)
    assert np.allclose(np.bincount(d._codes, weights=r.predict_proba(d)), 1.0)
    assert r.loglik > MNL().fit(d).loglik
    assert set(out["models"]) == {"mnl", "lc"}
    json.dumps(r.describe())


def test_refusals_and_registry():
    d, _ = synthetic_choices(n=200)
    with pytest.raises(ValueError, match="unknown attributes"):
        BiogemeMixedLogit(["nope"]).fit(d)
    with pytest.raises(ValueError, match="no random"):
        BiogemeMixedLogit([])
    with pytest.raises(TypeError):
        BiogemeMixedLogit("x1")
    with pytest.raises(ValueError, match="2 or more"):
        BiogemeLatentClass(1)
    for name in (
        "biogeme_mnl",
        "biogeme_nested_logit",
        "biogeme_mixed_logit",
        "biogeme_latent_class",
    ):
        assert name in CHOICE_MODELS


def test_gap_acceptance_as_panel_mixed_logit():
    from trajflow.behavior.gap_acceptance import acceptance_choice_data
    from trajflow.testing import synthetic_gaps

    obs, _ = synthetic_gaps(n_subjects=300, seed=5)
    d = acceptance_choice_data(obs, ["size"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mx = BiogemeMixedLogit(["asc_accept"], draws=100, seed=0).fit(d)
    # drivers differ in their critical gap: a random constant per driver fits better
    assert mx.loglik > MNL().fit(d).loglik and mx.n_groups == 300
