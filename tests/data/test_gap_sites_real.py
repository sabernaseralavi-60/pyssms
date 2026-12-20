"""Opt-in: map registration, yield lines and gap extraction on rounD, inD and NGSIM
(``pytest -m data``); aggregates only.
"""

import os

import numpy as np
import pytest

from trajflow import catalog, maps
from trajflow.behavior.gap_acceptance import (
    AdjacentGapExtractor,
    MaximumLikelihood,
    YieldLineExtractor,
    yield_approaches,
)
from trajflow.testing import check_gap_extractor

pytestmark = pytest.mark.data
HOME = (os.environ.get("TRAJFLOW_DATA_HOME") or os.environ.get("PYSSMS_DATA_HOME"))


def _need(name):
    if not HOME or catalog.dataset_folder(name, HOME) is None:
        pytest.skip(f"{name} not in PYSSMS_DATA_HOME")


def _site(name, rid):
    rec = catalog.recording(name, rid, HOME)
    tr = rec.read()
    m, rep = maps.register(maps.recording_map(rec), tr)
    return tr, m, rep


def test_round_location1_entries():
    _need("rounD")
    tr, m, rep = _site("rounD", 0)
    assert np.hypot(*rep["offset"]) < 1.0 and rep["direction_agrees"] > 0.95
    aps = yield_approaches(m, decision_distance=15.0)
    assert len(aps) == 4 and all(a.conflicts for a in aps)
    ex = YieldLineExtractor(aps, prefix="r00/")
    assert check_gap_extractor(ex, tr)["subjects"] > 250
    obs = ex.extract(tr)
    d = obs.describe()
    assert d["rows"]["lag"]["rejected"] + d["rows"]["gap"]["rejected"] > 50
    assert 2.0 < MaximumLikelihood().fit(obs).critical_gap < 6.0


def test_ind_location3_and_two_maps_refused():
    _need("inD")
    tr, m, rep = _site("inD", 30)
    assert np.hypot(*rep["offset"]) < 1.0 and rep["direction_agrees"] > 0.95
    aps = yield_approaches(m, decision_distance=15.0)
    obs = YieldLineExtractor(aps).extract(tr)
    assert obs.describe()["n_subjects"] > 100 and any(a.conflicts for a in aps)
    loc1 = next(r for r in catalog.recordings("inD", HOME) if r.location == "1")
    with pytest.raises(ValueError, match="several maps"):
        maps.levelx_map_path(loc1)


def test_ngsim_i80_on_ramp_adjacent_gaps():
    _need("NGSIM")
    rec = catalog.recording("NGSIM", "I-80/0400pm-0415pm", HOME)
    tr = rec.read(coordinates="local", extra_columns=("lane_id",))
    ex = AdjacentGapExtractor(7, 6, axis="y")
    rep = check_gap_extractor(ex, tr)
    assert rep["accepted"] > 100
    assert 1.0 < MaximumLikelihood().fit(ex.extract(tr)).critical_gap < 5.0


def test_round_location0_topology_repair():
    _need("rounD")
    tr, m, _ = _site("rounD", 2)  # location 0: lanelets meet without shared nodes
    before = yield_approaches(m, decision_distance=15.0)
    obs_m = maps.repair_topology(m, traj=tr)
    geo_m = maps.repair_topology(m, "geometric")
    after = yield_approaches(obs_m, decision_distance=15.0)
    assert sum(bool(a.conflicts) for a in before) < len(before)
    assert len(after) == len(before) and all(a.conflicts for a in after)
    assert obs_m.settings["topology_repair"][0]["n_added"] > 0
    obs = YieldLineExtractor(after).extract(tr)
    geo = YieldLineExtractor(yield_approaches(geo_m, decision_distance=15.0)).extract(tr)
    assert np.allclose(obs.size, geo.size)
    assert 2.0 < MaximumLikelihood().fit(obs).critical_gap < 6.0


def test_exid_lane_drops_and_merge_gaps():
    _need("exiD")
    from trajflow.behavior.gap_acceptance import (
        lanelet_merge,
        lanelet_merge_gaps,
        neighbour_agreement,
    )

    rec = catalog.recording("exiD", 0, HOME)
    tr = rec.read(extra_columns=("laneletId", "leftLeadId", "leftRearId"))
    lmap = maps.recording_map(rec)
    drops, skipped = maps.lane_drops(lmap)
    assert len(drops) == 3 and skipped == []
    assert all(d.settings.get("onramp") == "yes" and d.merge_start < d.merge_end for d in drops)
    d = next(x for x in drops if x.ending == 1910)
    g = lanelet_merge_gaps(tr, lmap, d)
    assert g.accepted.sum() > 50 and np.all(g.covariates["space_gap"] >= 0)
    agree = neighbour_agreement(g, lanelet_merge(tr, lmap, d))
    assert agree["not_found"] == 0 and agree["lead"]["share"] > 0.8 and agree["lag"]["share"] > 0.8
