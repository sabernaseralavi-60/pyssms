"""Choice situations, decision rules, alternative-specific coefficients, weights, comparison."""

import json

import numpy as np
import pytest

from trajflow.behavior.lane_change import (
    DECISION_RULES,
    DROPS,
    MNL,
    MOBIL,
    MOBIL_ATTRIBUTES,
    BeforeCrossing,
    ChoiceData,
    ClassifierChoice,
    LaneChangeEvents,
    LaneTopology,
    ManeuverStart,
    MOBILChoice,
    Situation,
    alternative_specific,
    choice_metrics,
    choice_situations,
    compare_choice_models,
    detect_lane_changes,
)
from trajflow.ml import GroupCV
from trajflow.testing import ConformanceError, check_decision_rule, synthetic_choices
from trajflow.trajectories import from_arrays

DT = 0.1
V = 25.0
LW = 3.5  # lane width; lanes 1 (right), 2, 3 (left) at y = 0, 3.5, 7 (right-handed, +x travel)


def _road(extra_vehicles=(), change=True, dur=40.0):
    """Subject 1 in lane 2 moves left to lane 3 around t = 20 s (cosine over 4 s)."""
    t = np.arange(0, dur, DT)
    rows = []

    def add(uid, x0, y_of_t, speed=V):
        y = np.array([y_of_t(s) for s in t])
        lane = 1 + np.floor(y / LW + 0.5).astype(int)
        rows.append((t, np.full(t.size, uid), x0 + speed * t, y, lane))

    def lc(s):
        u = np.clip((s - 18.0) / 4.0, 0, 1)
        return LW + (LW * (1 - np.cos(np.pi * u)) / 2 if change else 0.0)

    add(1, 0.0, lc)
    add(2, 30.0, lambda s: LW)  # leader, lane 2
    add(3, -20.0, lambda s: 2 * LW)  # lag, lane 3
    add(4, 50.0, lambda s: 0.0)  # leader, lane 1
    for uid, x0, lane in extra_vehicles:
        add(uid, x0, lambda s, y=(lane - 1) * LW: y)
    cols = [np.concatenate(c) for c in zip(*rows, strict=True)]
    return from_arrays(
        cols[0],
        cols[1],
        cols[2],
        cols[3],
        vx=np.full(cols[0].size, V),
        vy=np.zeros(cols[0].size),
        length=4.5,
        width=1.8,
        columns={"lane_id": cols[4]},
    )


def _topo(tr, **kw):
    return LaneTopology.from_lanes(tr, {1: [1, 2, 3]}, **kw)


# ---------------------------------------------------------------- topology
def test_topology_order_adjacency_and_extent():
    tr = _road()
    top = _topo(tr)
    assert top.order[1] == (3, 2, 1)  # driver's left first
    assert top.adjacent(2, "left") == 3 and top.adjacent(2, "right") == 1
    assert top.adjacent(3, "left") is None and top.direction(9) is None
    assert np.allclose(top.axis[1], (1.0, 0.0))
    assert top.extent[1] == top.section[1]
    json.dumps(top.describe())
    with pytest.raises(ValueError, match="disagrees"):
        _topo(tr, order_given=True)  # [1, 2, 3] is right to left here
    assert LaneTopology.from_lanes(tr, {1: [3, 2, 1]}, order_given=True).order[1] == (3, 2, 1)


def test_auxiliary_lane_exists_only_where_occupied():
    tr = _road()
    m = (tr.uid == 4) & (tr.t > 20)  # lane 1 used only during the first 20 s
    lane = np.asarray(tr.column("lane_id")).copy()
    tr2 = tr.select(~m)
    top = LaneTopology.from_lanes(tr2, {1: [1, 2, 3]}, kinds={1: "auxiliary"})
    lo, hi = top.extent[1]
    assert hi < top.section[1][1] - 100 and top.exists(1, lo + 1) and not top.exists(1, hi + 1)
    assert lane.size == len(tr)


def test_highd_markings_order_both_directions():
    t = np.arange(0, 20, 0.04)
    rows = []
    for uid, y, sign in ((1, 2.0, -1), (2, 6.0, -1), (3, 14.0, 1), (4, 18.0, 1)):
        x = 200 + sign * 30 * t
        rows.append(
            (
                t,
                np.full(t.size, uid),
                x,
                np.full(t.size, y),
                sign * 30.0,
                np.full(t.size, {2.0: 2, 6.0: 3, 14.0: 5, 18.0: 6}[y]),
            )
        )
    c = [
        np.concatenate([r[i] if i != 4 else np.full(t.size, r[4]) for r in rows]) for i in range(6)
    ]
    meta = {
        "layout": "highD",
        "recording": {"upperLaneMarkings": "0;4;8", "lowerLaneMarkings": "12;16;20"},
    }
    tr = from_arrays(
        c[0],
        c[1],
        c[2],
        c[3],
        vx=c[4],
        vy=np.zeros(c[0].size),
        length=4.5,
        width=1.8,
        meta=meta,
        columns={"lane_id": c[5]},
    )
    top = LaneTopology.from_highd(tr)
    # image frame (y down, left-handed): the median (y = 10) is on the driver's left
    assert top.order == {1: (3, 2), 2: (5, 6)} and top.handedness == "left"
    with pytest.raises(ValueError, match="markings"):
        LaneTopology.from_highd(from_arrays([0.0], [1], [0.0], [0.0], columns={"lane_id": [2]}))


def test_ngsim_topology_needs_local_frame_and_known_site():
    tr = _road()
    with pytest.raises(ValueError, match="no lane coding"):
        LaneTopology.from_ngsim(tr, site="Peachtree")
    with pytest.raises(ValueError, match="local"):
        LaneTopology.from_ngsim(tr, site="US-101")


# ---------------------------------------------------------------- decision rules
def test_decision_rules_and_conformance():
    for name in ("start", "before_cross"):
        check_decision_rule(DECISION_RULES[name]())
    with pytest.raises(ValueError):
        BeforeCrossing(0.0)

    class Late:
        name, settings = "late", {}

        def times(self, ev):
            return ev.t_cross + 1.0

    with pytest.raises(ConformanceError, match="after the crossing"):
        check_decision_rule(Late())
    DECISION_RULES.register("test_late", Late, overwrite=True)
    assert DECISION_RULES["test_late"]().name == "late"


# ---------------------------------------------------------------- situations
def test_change_situation_attributes():
    tr = _road()
    ev = detect_lane_changes(tr, handedness="right")
    assert len(ev) == 1 and ev.side[0] == "left"
    cs = choice_situations(tr, ev, _topo(tr), max_range=80.0)
    c = cs.columns
    ch = c["stratum"] == "change"
    assert set(c["alternative"][ch]) == {"left", "stay", "right"}
    assert c["alternative"][ch & c["chosen"]].tolist() == ["left"]
    row = {a: np.flatnonzero(ch & (c["alternative"] == a))[0] for a in ("left", "stay", "right")}
    assert np.isclose(c["lead_gap"][row["stay"]], 25.5) and c["lead_present"][row["stay"]] == 1
    assert np.isclose(c["lag_gap"][row["left"]], 15.5) and c["lead_present"][row["left"]] == 0
    assert c["lead_gap"][row["left"]] == 80.0 and c["lead_dv"][row["left"]] == 0.0
    assert np.isclose(c["lead_gap"][row["right"]], 45.5) and c["lag_present"][row["right"]] == 0
    assert np.isclose(c["lead_thw"][row["stay"]], 25.5 / V)
    assert abs(c["time"][row["stay"]] - ev.t_start[0]) <= DT / 2
    assert cs.counts["change"] == 1 and set(cs.counts["dropped"]) == set(DROPS)
    d = cs.describe()
    json.dumps(d)
    assert d["chosen"]["left"] == 1 and d["weights"] == {"1": len(cs)}


def test_stays_on_grid_away_from_changes_and_edge():
    tr = _road()
    ev = detect_lane_changes(tr, handedness="right")
    cs = choice_situations(tr, ev, _topo(tr), stay_interval=2.0, exclude=(10.0, 5.0))
    c = cs.columns
    st = c["stratum"] == "stay"
    tt = c["time"][st]
    assert np.allclose(np.round(tt / 2.0) * 2.0, tt)
    tc = ev.t_cross[0]
    subj = st & (c["chooser"] == "1")
    assert not np.any((c["time"][subj] >= tc - 10) & (c["time"][subj] <= tc + 5))
    lo, hi = _topo(tr).section[1]
    assert np.all(c["s"] - 2.25 - 80 >= lo) and np.all(c["s"] + 2.25 + 80 <= hi)
    assert cs.counts["dropped"]["edge"] > 0
    # the stay alternative is always chosen in stay situations
    assert np.all(c["alternative"][st & c["chosen"]] == "stay")


def test_drops_are_counted():
    tr = _road()
    ev = detect_lane_changes(tr, handedness="right")

    def fake(**kw):
        base = {
            f: getattr(ev, f)
            for f in (
                "uid",
                "t_cross",
                "t_start",
                "t_end",
                "from_lane",
                "to_lane",
                "side",
                "shift",
                "n_merged",
                "row_before",
                "row_after",
            )
        }
        base.update({k: np.asarray(v) for k, v in kw.items()})
        return LaneChangeEvents(**base)

    def drops(e, **kw):
        return choice_situations(tr, e, _topo(tr), **kw).counts["dropped"]

    assert drops(fake(t_start=[np.nan]))["no_decision_time"] == 1
    assert drops(fake(to_lane=[1]))["not_adjacent"] == 1  # 2 -> 1 is right, not left
    assert drops(fake(from_lane=[3], to_lane=[4]))["excluded_lane"] == 1
    assert drops(fake(from_lane=[1], to_lane=[2]))["lane_mismatch"] == 1
    assert drops(fake(uid=[99]))["no_row"] == 1
    top = _topo(tr)
    top.extent[3] = (0.0, 1.0)  # lane 3 does not exist where the subject is
    assert choice_situations(tr, ev, top).counts["dropped"]["chosen_unavailable"] == 1
    assert drops(ev, decision="before_cross", lead=2.0)["no_decision_time"] == 0


def test_stay_fraction_gives_weights_and_choice_data():
    tr = _road(extra_vehicles=[(5, 120.0, 1), (6, -60.0, 2)])
    ev = detect_lane_changes(tr, handedness="right")
    full = choice_situations(tr, ev, _topo(tr))
    half = choice_situations(tr, ev, _topo(tr), stay_fraction=0.5, seed=1)
    assert half.counts["stay"] < full.counts["stay"]
    assert half.counts["stay_eligible"] == full.counts["stay"]
    w = half.columns["weight"]
    assert set(w[half.columns["stratum"] == "stay"]) == {2.0}
    assert set(w[half.columns["stratum"] == "change"]) == {1.0}
    data = half.choice_data(weights=True)
    assert data.weight is not None and data.describe()["weighted"]
    assert data.design().groups["chooser"].size == len(half)


# ---------------------------------------------------------------- helpers and MNL
def test_alternative_specific_columns_and_identification():
    data, _ = synthetic_choices(n=400)
    cols = {
        "s": data.situation,
        "alt": data.alternative,
        "ch": data.chosen,
        "x1": data.X[:, 0],
        "speed": np.repeat(np.arange(data.n_situations), data.sizes()).astype(float),
    }
    spec = alternative_specific(cols, "alt", {"speed": ["left"]})
    assert np.all(spec["speed_left"][cols["alt"] != "left"] == 0)
    with pytest.raises(ValueError, match="not identified"):
        MNL().fit(ChoiceData.from_columns(cols, "s", "alt", "ch", ["x1", "speed"]))
    d = ChoiceData.from_columns(
        cols, "s", "alt", "ch", ["x1"], specific={"speed": ["left"]}, reference="stay"
    )
    assert "speed_left" in d.names
    MNL().fit(d)
    with pytest.raises(ValueError, match="clash"):
        ChoiceData.from_columns(
            {**cols, "speed_left": cols["x1"]},
            "s",
            "alt",
            "ch",
            ["speed_left"],
            specific={"speed": ["left"]},
        )
    with pytest.raises(TypeError):
        alternative_specific(cols, "alt", {"speed": "left"})
    with pytest.raises(ValueError, match="does not occur"):
        alternative_specific(cols, "alt", {"speed": ["up"]})


def test_weighted_mnl_equals_replication():
    data, _ = synthetic_choices(n=600, seed=3)
    rng = np.random.default_rng(0)
    ws = rng.integers(1, 4, data.n_situations)
    w = ws[data._codes].astype(float)
    weighted = ChoiceData(
        data.situation,
        data.alternative,
        data.X,
        data.names,
        data.chosen,
        data.group,
        None,
        data.reference,
        w,
    )
    rep = np.repeat(np.arange(data.n_situations), ws)
    rows = np.concatenate([np.flatnonzero(data._codes == s) for s in rep])
    sid = np.concatenate([np.full(int((data._codes == s).sum()), k) for k, s in enumerate(rep)])
    replicated = ChoiceData(
        sid,
        data.alternative[rows],
        data.X[rows],
        data.names,
        data.chosen[rows],
        None,
        None,
        data.reference,
    )
    a, b = MNL().fit(weighted), MNL().fit(replicated)
    assert np.allclose(a.coef, b.coef, atol=1e-8) and np.isclose(a.loglik, b.loglik)
    assert np.isclose(a.loglik_null, b.loglik_null)
    with pytest.raises(ValueError, match="constant within"):
        ChoiceData(
            data.situation,
            data.alternative,
            data.X,
            data.names,
            data.chosen,
            weight=rng.random(data.situation.size) + 0.5,
        )


def test_choice_metrics_by_hand():
    d = ChoiceData([0, 0, 1, 1, 1, 2, 2], ["stay", "left", "stay", "left", "right", "stay",
                                           "right"], np.arange(7.0), ("x",),
                   [1, 0, 0, 1, 0, 0, 1])  # fmt: skip
    p = np.array([0.7, 0.3, 0.2, 0.5, 0.3, 0.6, 0.4])
    m = choice_metrics(d, p)
    assert m["hit_rate"] == pytest.approx(2 / 3)
    assert m["recall"] == {"left": 1.0, "right": 0.0, "stay": 1.0}
    assert m["balanced_accuracy"] == pytest.approx(2 / 3)
    assert m["confusion"]["right"]["stay"] == 1
    assert m["loglik"] == pytest.approx(np.log(0.7 * 0.5 * 0.4))
    assert np.isnan(choice_metrics(d, (p > 0.45).astype(float))["loglik"])


# ---------------------------------------------------------------- MOBIL, classifier, compare
def _mobil_data(n=600, seed=0, params=None):
    rng = np.random.default_rng(seed)
    prm = params or {"p": 0.25, "a_th": 0.1, "bias_left": 0.2, "bias_right": 0.0, "b_safe": 4.0}
    rows = {k: [] for k in ("s", "alt", "ch", "g", *MOBIL_ATTRIBUTES)}
    sits = []
    for s in range(n):
        v = rng.uniform(15, 30)
        alts = ["stay"] + [a for a in ("left", "right") if rng.random() > 0.3]
        att = {}
        for a in alts:
            att[a] = {
                "lead_gap": rng.uniform(5, 80),
                "lead_v": v + rng.normal(0, 4),
                "lag_gap": rng.uniform(2, 80),
                "lag_v": v + rng.normal(0, 4),
                "lead_present": float(rng.random() > 0.2),
                "lag_present": float(rng.random() > 0.2),
            }
        sits.append((s, v, alts, att))
    # label with MOBIL itself
    labels = []
    for _s, v, alts, att in sits:
        best, lab = -np.inf, "stay"
        st = att["stay"]
        for side in ("left", "right"):
            if side not in alts:
                continue
            tg = att[side]

            def g(d, k, p):
                return d[f"{k}_{p}"] if d[f"{k}_present"] else np.nan

            m = MOBIL(
                "idm",
                params={
                    "p": prm["p"],
                    "a_th": prm["a_th"],
                    "b_safe": prm["b_safe"],
                    "a_bias": prm[f"bias_{side}"],
                },
            )
            dec = m.decide(
                Situation(
                    v,
                    4.5,
                    g(st, "lead", "gap"),
                    g(st, "lead", "v"),
                    g(tg, "lead", "gap"),
                    g(tg, "lead", "v"),
                    g(tg, "lag", "gap"),
                    g(tg, "lag", "v"),
                    g(st, "lag", "gap"),
                    g(st, "lag", "v"),
                )
            )
            margin = float(dec.incentive - dec.threshold)
            if bool(dec.change) and margin > best:
                best, lab = margin, side
        labels.append(lab)
    for (s, v, alts, att), lab in zip(sits, labels, strict=True):
        for a in alts:
            x = att[a]
            for k, val in (
                ("s", s),
                ("alt", a),
                ("ch", a == lab),
                ("g", s // 4),
                ("v", v),
                ("length", 4.5),
                *x.items(),
            ):
                rows[k].append(val)
    for side in ("lead", "lag"):
        pres = np.asarray(rows[f"{side}_present"]) > 0
        rows[f"{side}_v"] = np.where(pres, rows[f"{side}_v"], rows["v"])
    return ChoiceData.from_columns(
        rows, "s", "alt", "ch", list(MOBIL_ATTRIBUTES), constants=False, group="g"
    ), labels


def test_mobil_choice_recovers_its_own_rule():
    data, labels = _mobil_data()
    assert {"left", "right", "stay"} <= set(labels)
    res = MOBILChoice().fit(data)
    assert res.score == 1.0 and res.n_grid == 4**4 * 2
    assert np.array_equal(res.predict(data).astype(str), np.array(labels))
    p = res.predict_proba(data)
    assert np.allclose(np.bincount(data._codes, weights=p), 1.0)
    assert res.evaluate(data)["loglik"] == 0.0  # every choice predicted with probability 1
    wrong = MOBILChoice(
        grid={
            k: [v]
            for k, v in {
                "p": 1.0,
                "a_th": 0.4,
                "bias_left": 0.5,
                "bias_right": 0.5,
                "b_safe": 2.0,
            }.items()
        }
    )
    w = wrong.fit(data)
    assert w.n_grid == 1 and w.score < 1 and np.isnan(w.evaluate(data)["loglik"])
    json.dumps(res.describe())
    with pytest.raises(ValueError, match="needs the attributes"):
        MOBILChoice().fit(synthetic_choices(n=50)[0])
    with pytest.raises(ValueError, match="lie in"):
        MOBILChoice(grid={"p": [2.0]})
    with pytest.raises(KeyError):
        MOBILChoice(grid={"q": [0.1]})


def test_classifier_choice_respects_availability():
    pytest.importorskip("sklearn")
    data, _ = synthetic_choices(n=1500, seed=2)
    res = ClassifierChoice().fit(data)
    p = res.predict_proba(data)
    assert np.allclose(np.bincount(data._codes, weights=p), 1.0) and (p > 0).all()
    mnl = MNL().fit(data).evaluate(data)
    clf = res.evaluate(data)
    assert abs(clf["hit_rate"] - mnl["hit_rate"]) < 0.05
    with pytest.raises(ValueError, match="attributes differ"):
        res.predict_proba(_mobil_data(n=20)[0])


def test_compare_on_identical_splits():
    pytest.importorskip("sklearn")
    data, _ = _mobil_data(n=500, seed=4)
    names = ["lead_gap", "lag_gap", "lead_present", "lag_present"]
    cols = {
        "s": data.situation,
        "alt": data.alternative,
        "ch": data.chosen,
        "g": data.group,
        **{n: data.X[:, data.names.index(n)] for n in names},
    }
    mnl_data = ChoiceData.from_columns(cols, "s", "alt", "ch", names, reference="stay", group="g")
    out = compare_choice_models(
        {
            "mnl": (MNL(), mnl_data),
            "mobil": (MOBILChoice(), data),
            "ml": (ClassifierChoice(), mnl_data),
        },
        GroupCV("chooser", 3),
    )
    json.dumps(out, default=float)
    assert set(out["models"]) == {"mnl", "mobil", "ml"} and len(out["fingerprint"]) == 64
    agg = {k: v["aggregate"]["test_balanced_accuracy"]["mean"] for k, v in out["models"].items()}
    assert agg["mobil"] > 0.9 and all(0 <= a <= 1 for a in agg.values())
    sizes = {k: [f["test"]["n_situations"] for f in v["folds"]] for k, v in out["models"].items()}
    assert sizes["mnl"] == sizes["mobil"] == sizes["ml"]
    other = mnl_data.subset(np.arange(mnl_data.n_situations - 1))
    with pytest.raises(ValueError, match="same situations"):
        compare_choice_models({"a": (MNL(), mnl_data), "b": (MNL(), other)}, GroupCV("chooser", 3))


def test_end_to_end_from_trajectories_to_mnl():
    tr = _road(extra_vehicles=[(5, 120.0, 1), (6, -60.0, 2), (7, 200.0, 3)])
    ev = detect_lane_changes(tr, handedness="right")
    cs = choice_situations(tr, ev, _topo(tr), decision=ManeuverStart())
    d = cs.choice_data(attributes=("lead_gap",), constants=False)
    assert d.n_situations == len(cs) and d.reference is None
    assert cs.settings["decision"]["rule"] == "start"
