"""behavior.lane_change: event detection, MOBIL, choice data and MNL."""

import json
import warnings

import numpy as np
import pytest

from trajflow.behavior.lane_change import (
    CHOICE_MODELS,
    DETECTORS,
    MNL,
    MOBIL,
    ChoiceData,
    Situation,
    cross_validate_choice,
    detect_lane_changes,
    frame_handedness,
)
from trajflow.testing import check_choice_model, synthetic_choices
from trajflow.trajectories import from_arrays

DT = 0.04


def _track(y_of_t, lane_of_t, dur=20.0, uid=1, speed=25.0, t0=0.0, drop=None, extra=None):
    t = t0 + np.arange(0, dur, DT)
    if drop is not None:
        t = t[(t < drop[0]) | (t > drop[1])]
    x = speed * (t - t0)
    y = np.array([y_of_t(s - t0) for s in t])
    lanes = np.array([lane_of_t(s - t0, yy) for s, yy in zip(t, y, strict=True)])
    cols = {"lane_id": lanes, **(extra(t - t0, y) if extra else {})}
    return t, np.full(t.size, uid), x, y, cols


def _lc(s, at=10.0, width=3.5, dur=4.0):
    """Smooth cosine lane change of ``width`` m centred at ``at`` s."""
    u = np.clip((s - (at - dur / 2)) / dur, 0, 1)
    return width * (1 - np.cos(np.pi * u)) / 2


def _traj(*tracks, meta=None):
    parts = list(zip(*tracks, strict=True))
    t, uid, x, y = (np.concatenate(p) for p in parts[:4])
    cols = {k: np.concatenate([c[k] for c in parts[4]]) for k in parts[4][0]}
    return from_arrays(t, uid, x, y, length=4.5, width=1.8, meta=meta, columns=cols)


def _by_y(s, y):
    return 1 if y < 1.75 else 2


# ---------------------------------------------------------------- events
def test_one_clean_left_change_and_definitions():
    tr = _traj(_track(_lc, _by_y))
    ev = detect_lane_changes(tr)
    assert len(ev) == 1 and ev.side[0] == "left" and (ev.from_lane[0], ev.to_lane[0]) == (1, 2)
    assert abs(ev.t_cross[0] - 10.0) < DT and ev.shift[0] > 2.5
    assert 8.0 - 0.3 < ev.t_start[0] < 9.0 and 11.0 < ev.t_end[0] < 12.0 + 0.3
    assert tr.t[ev.row_before[0]] < ev.t_cross[0] < tr.t[ev.row_after[0]]
    assert sum(ev.rejected.values()) == 0
    d = ev.describe()
    json.dumps(d)
    assert d["by_side"] == {"left": 1} and d["settings"]["handedness"] == "right"
    # an image frame (y down): the same motion is to the right
    assert detect_lane_changes(tr, handedness="left").side[0] == "right"
    right = _traj(_track(lambda s: -_lc(s), lambda s, y: 1 if y > -1.75 else 0))
    assert detect_lane_changes(right).side[0] == "right"


def test_noise_cases_are_rejected_and_counted():
    flick = _traj(_track(lambda s: 0.0, lambda s, y: 2 if 6.0 <= s < 6.2 else 1))
    ev = detect_lane_changes(flick)
    assert len(ev) == 0 and ev.rejected["flicker"] == 1
    no_shift = _traj(_track(lambda s: 0.0, lambda s, y: 1 if s < 10 else 2))
    ev = detect_lane_changes(no_shift)
    assert len(ev) == 0 and ev.rejected["no_shift"] == 1
    gap = _traj(_track(_lc, _by_y, drop=(9.5, 10.5)))
    ev = detect_lane_changes(gap)
    assert len(ev) == 0 and ev.rejected["gap"] == 1
    early = _traj(_track(lambda s: _lc(s, at=0.3, dur=0.5), _by_y))
    ev = detect_lane_changes(early)
    assert len(ev) == 0 and ev.rejected["boundary"] >= 1
    # a short run in the middle of a double change is merged: 1 -> 3 in one event
    two = _traj(
        _track(
            lambda s: _lc(s, width=7.0, dur=3.0),
            lambda s, y: 1 if y < 3.3 else (2 if y < 3.7 else 3),
        )
    )
    ev = detect_lane_changes(two)
    assert len(ev) == 1 and (ev.from_lane[0], ev.to_lane[0]) == (1, 3) and ev.n_merged[0] == 1
    # two road users, settings recorded
    both = _traj(_track(_lc, _by_y, uid=1), _track(lambda s: 0.0, lambda s, y: 1, uid=2))
    ev = detect_lane_changes(both, min_dwell=0.5)
    assert ev.uid.tolist() == [1] and ev.settings["min_dwell"] == 0.5


def test_flag_detector_and_lane_relative_lateral():
    def extra(s, y):
        flag = np.zeros(s.size, int)
        flag[np.argmax(y >= 1.75)] = 1
        lane = np.where(y < 1.75, 0.0, 3.5)
        return {
            "laneChange": flag,
            "lanelet": np.where(y < 1.75, 11, 12),
            "offset": y - lane,
        }  # lane-relative, positive left, jumps at the crossing

    tr = _traj(_track(_lc, _by_y, extra=extra))
    ev = detect_lane_changes(tr, "flag", lane_column="lanelet")
    assert len(ev) == 1 and (ev.from_lane[0], ev.to_lane[0]) == (11, 12)
    ev2 = detect_lane_changes(tr, "flag", lateral_column="offset")
    assert ev2.side[0] == "left" and ev2.shift[0] == pytest.approx(ev.shift[0], abs=0.3)
    ev3 = detect_lane_changes(tr, "flag", lateral_column="offset", lateral_left_positive=False)
    assert ev3.side[0] == "right"
    assert detect_lane_changes(tr, "flag").from_lane[0] == -1


def test_detector_registry_and_handedness():
    class EveryLaneIdTimesTen:
        name = "times_ten"
        settings = {}

        def runs(self, traj):
            return np.asarray(traj.column("lane_id")) * 10

    DETECTORS.register("times_ten", EveryLaneIdTimesTen)
    try:
        ev = detect_lane_changes(_traj(_track(_lc, _by_y)), "times_ten")
        assert (ev.from_lane[0], ev.to_lane[0]) == (10, 20) and ev.settings["method"] == "times_ten"
    finally:
        DETECTORS.unregister("times_ten")
    with pytest.raises(TypeError):
        DETECTORS.register("bad", object())
    tr = _traj(_track(_lc, _by_y), meta={"catalog": {"dataset": "highD"}})
    assert frame_handedness(tr) == "left"
    assert frame_handedness(_traj(_track(_lc, _by_y), meta={"layout": "xCenter"})) == "right"
    with pytest.raises(ValueError):
        detect_lane_changes(tr, handedness="up")


# ---------------------------------------------------------------- MOBIL
def _sit(**kw):
    base = {
        "v": 25.0,
        "length": 4.5,
        "gap_cl": 20.0,
        "v_cl": 15.0,
        "gap_tl": np.nan,
        "v_tl": np.nan,
        "gap_nc": np.nan,
        "v_n": np.nan,
        "gap_oc": np.nan,
        "v_o": np.nan,
    }
    base.update(kw)
    return Situation(**base)


def test_mobil_incentive_safety_politeness():
    m = MOBIL("idm")
    d = m.decide(_sit())
    assert d.change and d.safe and d.gain_subject > 0  # slow leader, empty target lane
    same = m.decide(_sit(gap_tl=20.0, v_tl=15.0))
    assert same.incentive == pytest.approx(0.0) and not same.change
    unsafe = m.decide(_sit(gap_nc=2.0, v_n=35.0))
    assert not unsafe.safe and not unsafe.change and unsafe.a_new_follower < -4.0
    # a new follower that would have to brake lowers the incentive more with more politeness
    s = _sit(gap_nc=25.0, v_n=28.0)
    rude, polite = MOBIL(params={"p": 0.0}).decide(s), MOBIL(params={"p": 1.0}).decide(s)
    assert polite.incentive < rude.incentive and rude.gain_new_follower < 0
    # an old follower behind gains when the subject leaves
    o = m.decide(_sit(gap_cl=100.0, v_cl=25.0, gap_oc=10.0, v_o=25.0))
    assert o.gain_old_follower > 0
    # vectorised, bias raises the threshold
    vec = MOBIL(params={"a_bias": 1.5}).decide(_sit(gap_cl=np.array([5.0, 80.0]), v_cl=20.0))
    assert vec.change.shape == (2,) and vec.threshold == pytest.approx(1.6)
    json.dumps(m.describe())


def test_mobil_input_checks():
    with pytest.raises(TypeError, match="acceleration"):
        MOBIL("gipps")
    with pytest.raises(KeyError):
        MOBIL(params={"q": 1.0})
    with pytest.raises(ValueError):
        MOBIL(params={"p": 2.0})
    with pytest.raises(ValueError):
        MOBIL().decide(_sit(v=-1.0))


# ---------------------------------------------------------------- choice
def test_mnl_recovers_and_matches_statsmodels():
    rep = check_choice_model(MNL())
    assert rep["loglik"] < 0
    data, true = synthetic_choices()
    res = MNL().fit(data)
    assert res.converged and res.n_groups == 600
    assert res.n_excluded == int((data.sizes() == 1).sum()) > 0
    assert 0 < res.rho2 < 1 and res.rho2_adj < res.rho2 and res.bic > res.aic
    json.dumps(res.describe())
    sm = pytest.importorskip("statsmodels.discrete.conditional_models")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sm.ConditionalLogit(data.chosen.astype(float), data.X, groups=data.situation).fit(
            disp=0
        )
    np.testing.assert_allclose(res.coef, ref.params, atol=1e-4)
    np.testing.assert_allclose(res.se, ref.bse, rtol=1e-3)
    assert res.loglik == pytest.approx(ref.llf, abs=1e-4)


def _rows(sit, alt, x, ch, g=None):
    d = {"s": sit, "a": alt, "x": x, "c": ch}
    if g is not None:
        d["g"] = g
    return d


def test_choice_data_validation_and_identification():
    with pytest.raises(ValueError, match="exactly one"):
        ChoiceData.from_columns(_rows([0, 0], ["l", "s"], [1, 2], [1, 1]), "s", "a", "c", ["x"])
    with pytest.raises(ValueError, match="twice"):
        ChoiceData.from_columns(_rows([0, 0], ["l", "l"], [1, 2], [1, 0]), "s", "a", "c", ["x"])
    with pytest.raises(ValueError, match="reference"):
        ChoiceData.from_columns(
            _rows([0, 0], ["l", "s"], [1, 2], [1, 0]), "s", "a", "c", ["x"], reference="r"
        )
    # speed of the chooser on every alternative: not identified
    sit = np.repeat(np.arange(50), 2)
    alt = np.tile(["l", "s"], 50)
    speed = np.repeat(np.random.default_rng(0).normal(size=50), 2)
    ch = np.tile([1, 0], 50)
    d = ChoiceData.from_columns(_rows(sit, alt, speed, ch), "s", "a", "c", ["x"], constants=False)
    with pytest.raises(ValueError, match="constant within"):
        MNL().fit(d)
    d2 = ChoiceData(sit, alt, np.column_stack([alt == "l", 2.0 * (alt == "l")]), ("a", "b"), ch)
    with pytest.raises(ValueError, match="collinear"):
        MNL().fit(d2)
    # separation: x perfectly predicts -> warning, not converged
    x = np.where(alt == "l", 1.0, 0.0) * np.where(ch == 1, 1.0, 0.0) + np.tile([0.0, 0.5], 50)
    with pytest.warns(RuntimeWarning, match="converge"):
        r = MNL(max_iter=15).fit(ChoiceData(sit, alt, x[:, None], ("x",), ch))
    assert not r.converged


def test_single_alternative_situations_excluded_and_subset_design():
    data, _ = synthetic_choices(n=400)
    extra = ChoiceData(
        np.r_[data.situation, [10_000]],
        np.r_[data.alternative, ["stay"]],
        np.r_[data.X, np.zeros((1, 4))],
        data.names,
        np.r_[data.chosen, [True]],
        np.r_[data.group, [9999]],
        None,
        "stay",
    )
    res = MNL().fit(extra)
    n1 = int((data.sizes() == 1).sum())
    assert res.n_excluded == n1 + 1 and res.n_situations == 400 - n1
    assert extra.describe()["choice_set_sizes"][1] == n1 + 1
    dsg = data.design()
    assert dsg.n == 400 and dsg.protect == ("chooser",)
    with pytest.raises(ValueError, match="attributes differ"):
        res.evaluate(
            ChoiceData(data.situation, data.alternative, data.X[:, :2], ("x1", "x2"), data.chosen)
        )


def test_cross_validated_choice_respects_choosers():
    from trajflow.ml import GroupCV, LeakageError, RowCV

    data, true = synthetic_choices(n=1500)
    cv = cross_validate_choice(MNL(), data, GroupCV("chooser", 3))
    assert len(cv["folds"]) == 3
    assert cv["aggregate"]["test_hit_rate"]["mean"] > 0.5
    assert all(abs(f["coef"]["x1"] - true["x1"]) < 0.25 for f in cv["folds"])
    json.dumps(cv)
    with pytest.raises(LeakageError):
        cross_validate_choice(MNL(), data, RowCV(3))


def test_choice_model_registry():
    assert isinstance(CHOICE_MODELS["MNL"](), MNL)
    with pytest.raises(TypeError):
        CHOICE_MODELS.register("x", 1)
