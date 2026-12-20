"""Lanelet neighbours, lane drops and adjacent gaps along a curved target lane (exiD ramps)."""

import json

import numpy as np
import pytest

from trajflow import maps
from trajflow.behavior.gap_acceptance import (
    adjacent_gaps,
    lanelet_merge,
    lanelet_merge_gaps,
    merge_subjects,
    neighbour_agreement,
)
from trajflow.testing import synthetic_lane_drop


@pytest.fixture(scope="module")
def site():
    return synthetic_lane_drop(n_subjects=40)


@pytest.fixture(scope="module")
def merged(site):
    tr, m, _ = site
    d = maps.lane_drops(m)[0][0]
    return d, lanelet_merge(tr, m, d), lanelet_merge_gaps(tr, m, d)


def test_neighbours_bounds_and_crossable(site):
    _, m, _ = site
    assert m.neighbours(21, "left") == [12] and m.neighbours(12, "right") == [21]
    assert m.neighbours(22, "left") == [13] and m.neighbours(20, "left") == [11]
    assert m.neighbours(12, "left") == [] and m.neighbours(30, "left") == []  # opposite way
    assert m.bound_tags(21, "left")["subtype"] == "dashed"
    assert maps.crossable(m.bound_tags(21, "left")) is True
    assert maps.crossable(m.bound_tags(20, "left")) is False
    assert maps.crossable({}) is None
    assert maps.crossable({"type": "line_thin", "subtype": "solid_dashed"}) is False
    with pytest.raises(ValueError):
        m.neighbours(21, "up")
    bare = maps.LaneletMap({}, {}, m.lanelets, [], {"tol": 0.05})
    assert bare.bound_tags(21, "left") == {} and bare.neighbours(21, "left") == [12]


def test_lane_drops_section_target_and_merge_start(site):
    _, m, _ = site
    drops, skipped = maps.lane_drops(m)
    assert len(drops) == 1 and skipped == []
    d = drops[0]
    assert d.ending == 22 and d.lane == (20, 21, 22) and d.section == (21, 22)
    assert d.target == (10, 11, 12, 13, 14) and d.side == "left"
    assert d.merge_start == pytest.approx(1300.0, abs=0.1)  # polyline of the arc
    assert d.merge_end == pytest.approx(1720.0, abs=0.1)
    assert d.settings["onramp"] == "yes"
    json.dumps(d.describe())
    short, _ = maps.lane_drops(m, extend=0.0)
    assert short[0].target == (12, 13)
    assert maps.lane_drops(m, side="right") == ([], [{"ending": 22, "reason":
                                                      "no crossable shared bound at the end"}])
    with pytest.raises(ValueError):
        maps.lane_drops(m, side="up")
    with pytest.raises(ValueError):
        maps.lane_drops(m, markings="some")


def test_solid_markings_skip_unless_all():
    _, m, _ = synthetic_lane_drop(n_subjects=5, marking="solid")
    drops, skipped = maps.lane_drops(m)
    assert drops == [] and skipped[0]["ending"] == 22
    allm, _ = maps.lane_drops(m, markings="all")
    assert allm[0].section == (20, 21, 22)


def test_curved_gaps_equal_straight_gaps(site, merged):
    tr, m, truth = site
    d, fr, curved = merged
    assert set(np.unique(fr.columns["merge_lane"])) == {1, 2}
    assert fr.meta["merge"]["axis"] == "merge_s" and "merge_v_s" in fr.columns
    off = truth["s_offset"]
    straight = adjacent_gaps(truth["straight"],
                             merge_subjects(truth["straight"], 2, 1, axis="x", merge_start=0.0),
                             section=(-off, d.target_length - off))  # fmt: skip
    assert len(curved) == len(straight) > 0
    assert np.array_equal(curved.accepted, straight.accepted)
    assert np.array_equal(curved.size_censored, straight.size_censored)
    assert np.allclose(curved.size, straight.size, rtol=1e-4)  # polyline vs arc
    for k in ("lead_id", "lag_id"):
        assert np.array_equal(curved.covariates[k], straight.covariates[k])
    st = curved.settings
    assert st["merge_start"] == pytest.approx(d.merge_start) and st["axis"] == "merge_s"
    assert st["merge_start_rule"].startswith("start of the crossable marking")
    assert st["drop"]["ending"] == 22
    keep = np.r_[np.unique(curved.subject)[:5], curved.covariates["lag_id"]]
    sub = tr.select(np.isin(tr.uid, keep))
    first = lanelet_merge_gaps(sub, m, d, merge_start="first_observed")
    assert first.settings["merge_start_rule"].startswith("smallest s")


def test_neighbour_agreement_counts(merged):
    _, fr, g = merged
    key = {(int(u), int(round(t / 0.1))): i for i, (u, t) in enumerate(zip(fr.uid, fr.t,
                                                                           strict=True))}
    lead = np.full(len(fr), -1, np.int64)
    lag = np.full(len(fr), -1, np.int64)
    for u, s0, a, b in zip(g.subject, g.start, g.covariates["lead_id"], g.covariates["lag_id"],
                           strict=True):  # fmt: skip
        i = key[(int(u), int(round(s0 / 0.1)))]
        lead[i], lag[i] = a, (b + 1 if b >= 0 else 7)  # lags: all wrong on purpose
    cols = dict(fr.columns) | {"leftLeadId": lead, "leftRearId": lag}
    fr2 = type(fr)(fr.t, fr.uid, fr.x, fr.y, fr.heading, fr.vx, fr.vy, fr.length, fr.width,
                   fr.kind, columns=cols)  # fmt: skip
    out = neighbour_agreement(g, fr2)
    n_lead = int((g.covariates["lead_id"] >= 0).sum())
    assert out["n"] == len(g) and out["not_found"] == 0
    assert out["lead"]["agree"] == n_lead and out["lead"]["share"] == 1.0
    assert out["lag"]["agree"] == 0
    assert out["lag"]["different"] + out["lag"]["provider_only"] == len(g)
    json.dumps(out)


def test_axis_column_errors():
    tr, m, _ = synthetic_lane_drop(n_subjects=5)
    with pytest.raises(ValueError):
        merge_subjects(tr, 2, 1, axis="nope")


def test_lane_drop_extractor_registered_and_conforms(site):
    from trajflow.behavior.gap_acceptance import GAP_EXTRACTORS, LaneDropExtractor
    from trajflow.testing import check_gap_extractor

    tr, m, _ = site
    assert GAP_EXTRACTORS.get("lane_drops") is LaneDropExtractor
    sub = tr.select(tr.t < 400.0)
    ex = LaneDropExtractor(m, prefix="exid/")
    out = check_gap_extractor(ex, sub)
    assert out["subjects"] > 0
    obs = ex.extract(sub)
    assert str(obs.subject[0]).startswith("exid/22/")
    assert obs.settings["extractor"]["drops"][0]["ending"] == 22
    json.dumps(ex.settings)
    with pytest.raises(ValueError):
        LaneDropExtractor(m, drops=[]).extract(sub)
