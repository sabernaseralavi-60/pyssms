"""Lanelet2 maps (projection, orientation, topology), yield-approach lines and extractors."""

import json
import math

import numpy as np
import pytest
from scipy.integrate import quad

from trajflow import maps
from trajflow.behavior.gap_acceptance import (
    GAP_EXTRACTORS,
    AdjacentGapExtractor,
    MaximumLikelihood,
    YieldApproach,
    YieldLineExtractor,
    adjacent_gaps,
    approach_gaps,
    concat_gaps,
    crossing_times,
    merge_subjects,
    offered_gaps,
    yield_approaches,
)
from trajflow.testing import (
    check_gap_extractor,
    synthetic_merge,
    synthetic_yield_site,
)
from trajflow.trajectories import from_arrays


def test_utm_reference_and_central_meridian():
    e, n = maps.utm_from_latlon([50.7906], [6.0599], 32)  # pyproj EPSG:32632, 1e-10 m
    assert abs(e[0] - 292785.3339990482) < 1e-6 and abs(n[0] - 5630660.35127139) < 1e-6
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    for lat in (10.0, 45.0, 70.0):  # on the central meridian: northing = k0 * meridian arc
        arc = quad(lambda p: a * (1 - e2) / (1 - e2 * math.sin(p) ** 2) ** 1.5, 0,
                   math.radians(lat), epsabs=1e-9)[0]  # fmt: skip
        e, n = maps.utm_from_latlon([lat], [9.0], 32)
        assert abs(e[0] - 500000.0) < 1e-6 and abs(n[0] - 0.9996 * arc) < 1e-4
    assert maps.utm_zone(6.06) == 32 and maps.utm_zone(-75.0) == 18


LAT0, LON0 = 50.0, 9.0


def _ll(x, y):
    return LAT0 + y / 111229.0, LON0 + x / (111412.0 * math.cos(math.radians(LAT0)))


def _write_map(path):
    """Priority road along +x (lanelets 100 -> 101, y in [-1.75, 1.75]); minor road along +y
    at x = 0 (yield lanelet 200 ending at y = -6, then 201 across the road). The left bound of
    100 is stored backwards, so that the file as written would run in -x with the left bound
    on the right (orientation test).
    """  # noqa: D205
    nodes, ways, rels = {}, {}, []
    nid = [1]

    def node(x, y):
        nodes[nid[0]] = _ll(x, y)
        nid[0] += 1
        return nid[0] - 1

    def way(wid, pts):
        ways[wid] = pts

    l100 = [node(x, 1.75) for x in (-60, -30, -10)]
    r100 = [node(x, -1.75) for x in (-60, -30, -10)]
    l101 = [l100[-1]] + [node(x, 1.75) for x in (10, 60)]
    r101 = [r100[-1]] + [node(x, -1.75) for x in (10, 60)]
    l200 = [node(-1.75, y) for y in (-40, -20, -6)]
    r200 = [node(1.75, y) for y in (-40, -20, -6)]
    l201 = [l200[-1], node(-1.75, 10)]
    r201 = [r200[-1], node(1.75, 10)]
    ref = [node(-2.5, -6.3), node(2.5, -6.3)]
    way(1, l100[::-1]), way(2, r100), way(3, l101), way(4, r101)
    way(5, l200), way(6, r200), way(7, l201), way(8, r201), way(9, ref)
    rels.append((100, {"left": 1, "right": 2}, {"type": "lanelet", "subtype": "road"}))
    rels.append((101, {"left": 3, "right": 4}, {"type": "lanelet", "subtype": "road"}))
    rels.append((200, {"left": 5, "right": 6}, {"type": "lanelet", "subtype": "road"}))
    rels.append((201, {"left": 7, "right": 8}, {"type": "lanelet", "subtype": "road"}))
    out = ['<?xml version="1.0"?>', '<osm version="0.6">']
    out += [f'<node id="{k}" lat="{a:.11f}" lon="{b:.11f}"/>' for k, (a, b) in nodes.items()]
    for k, pts in ways.items():
        out.append(f'<way id="{k}">' + "".join(f'<nd ref="{p}"/>' for p in pts) + "</way>")
    for k, mem, tags in rels:
        out.append(f'<relation id="{k}">' + "".join(
            f'<member type="way" ref="{v}" role="{r}"/>' for r, v in mem.items()) + "".join(
            f'<tag k="{a}" v="{b}"/>' for a, b in tags.items()) + "</relation>")  # fmt: skip
    out.append('<relation id="900"><member type="relation" ref="100" role="right_of_way"/>'
               '<member type="relation" ref="200" role="yield"/>'
               '<member type="way" ref="9" role="ref_line"/>'
               '<tag k="type" v="regulatory_element"/><tag k="subtype" v="right_of_way"/>'
               "</relation>")  # fmt: skip
    out.append("</osm>")
    path.write_text("\n".join(out))


@pytest.fixture
def lmap(tmp_path):
    p = tmp_path / "site.osm"
    _write_map(p)
    e, n = maps.utm_from_latlon([LAT0], [LON0], 32)
    return maps.read_lanelet2(p, (float(e[0]), float(n[0])))


def test_orientation_topology_and_cross_section(lmap):
    l100, l101 = lmap.lanelets[100], lmap.lanelets[101]
    for ll in (l100, l101):  # travel in +x with the left bound at +y
        assert ll.centerline()[-1, 0] > ll.centerline()[0, 0]
        assert ll.left[:, 1].mean() > ll.right[:, 1].mean()
    assert l100.reversed and not l101.reversed
    assert lmap.successors(100) == [101] and lmap.predecessors(101) == [100]
    assert lmap.successors(200) == [201] and abs(l100.length - 50.0) < 0.5
    seg = maps.cross_section(l100, 25.0)
    tr = from_arrays([0, 1, 0, 1], [1, 1, 2, 2], [-40, -30, -30, -40], [0, 0, 0.5, 0.5])
    cr = crossing_times(tr, seg[0], seg[1], direction=1)
    assert cr["uid"].tolist() == [1]  # forward travel crosses a cross-section with +1
    assert l100.contains([-20, -20], [0, 3]).tolist() == [True, False]
    d = lmap.describe()
    assert d["lanelets"] == {"road": 4} and d["regulatory"] == {"right_of_way": 1}
    moved = lmap.translated(1.0, -2.0)
    assert np.allclose(moved.lanelets[100].left, l100.left + [1.0, -2.0])
    assert moved.settings["translation"] == [1.0, -2.0]


def test_yield_approach_from_map_and_json(lmap):
    (ap,) = yield_approaches(lmap, decision_distance=10.0)
    assert "ref_line way 9" in ap.entry.source and abs(ap.entry.midpoint[1] + 6.3) < 0.1
    assert abs(ap.decision.midpoint[1] + 16.3) < 0.1
    kinds = sorted((c.kind, c.lanelet, c.branch) for c in ap.conflicts)
    assert kinds == [("cross", 101, 201)]
    assert abs(ap.conflicts[0].distance - 6.3) < 0.2
    back = YieldApproach.from_dict(json.loads(json.dumps(ap.to_dict())))
    assert back.entry == ap.entry and back.conflicts[0].line == ap.conflicts[0].line
    assert set(back.branches) == set(ap.branches)
    with pytest.raises(ValueError):
        yield_approaches(lmap, decision_distance=0.0)
    (short,) = yield_approaches(lmap, decision_distance=100.0)  # chain ends: truncated
    assert short.source["decision_distance_used"] < 100.0


def test_register_recovers_a_shift(lmap):
    rng = np.random.default_rng(1)
    t = np.arange(0, 10, 0.1)
    rows = []
    for k in range(20):  # vehicles along the priority road, centred in the lane
        x = -55 + 10 * t + rng.uniform(0, 5)
        rows.append((t, np.full(t.size, k), x, rng.normal(0, 0.2, t.size)))
    for k in range(20):  # and along the minor road
        y = -38 + 4.5 * t
        rows.append((t, np.full(t.size, 100 + k), rng.normal(0, 0.2, t.size), y))
    tt, uu, xx, yy = (np.concatenate(c) for c in zip(*rows, strict=True))
    tr = from_arrays(tt, uu, xx + 0.8, yy - 0.5, kind="car")
    m2, rep = maps.register(lmap, tr)
    assert np.allclose(rep["offset"], [0.8, -0.5], atol=0.15)
    assert rep["median_after"] < rep["median_before"] and rep["direction_agrees"] > 0.95
    assert m2.settings["registration"] is rep


def test_approach_gaps_reproduce_offered_gaps():
    tr, ap, truth = synthetic_yield_site(n_subjects=200, duration=2000.0)
    g = approach_gaps(tr, ap)
    assert np.allclose(g.subjects["arrival"], truth["arrival"], atol=1e-9)
    assert np.nanmax(np.abs(g.subjects["departure"] - truth["departure"])) < 0.06
    ref = offered_gaps(
        np.arange(200),
        truth["arrival"],
        truth["departure"],
        truth["passages"],
        observed=(float(tr.t.min()), float(tr.t.max())),
    )
    assert len(g) == len(ref) and np.allclose(np.sort(g.size), np.sort(ref.size), atol=1e-6)
    assert g.settings["path_modes"]["path"] == 200 and set(g.group) == {"synthetic"}
    allc = approach_gaps(tr, ap, conflicts="all")  # adds the second stream (branch 2)
    assert len(allc) > len(g)
    assert abs(MaximumLikelihood().fit(g).critical_gap - 4.0) < 0.4
    with pytest.raises(ValueError):
        approach_gaps(tr, ap, conflicts="some")
    two = concat_gaps([approach_gaps(tr, ap, prefix="a/"), approach_gaps(tr, ap, prefix="b/")])
    assert len(two) == 2 * len(g) and two.describe()["n_subjects"] == 400
    with pytest.raises(ValueError, match="repeat"):
        concat_gaps([g, g])


def test_adjacent_gaps_match_the_offered_headways():
    tr, truth = synthetic_merge(n_subjects=150)
    ms = merge_subjects(tr, 2, 1, axis="x", merge_start=0.0)
    obs = adjacent_gaps(tr, ms)
    assert ms["settings"]["sign"] == 1
    subs = np.unique(obs.subject)
    exact = 0
    for k, s in enumerate(subs):
        sel = obs.subject == s
        cen = obs.size_censored[sel]
        exp = np.asarray(truth["offered"][k])
        assert obs.accepted[sel][-1] and obs.accepted[sel].sum() == 1
        if not cen.any():
            assert np.allclose(obs.size[sel], exp, atol=1e-6)
            exact += 1
    assert exact >= 0.9 * subs.size
    assert 2.4 < MaximumLikelihood().fit(obs).critical_gap < 3.6
    first = merge_subjects(tr, 2, 1, axis="x")  # data-derived start of the merge area
    assert first["settings"]["merge_start_rule"].startswith("smallest")


def test_extractors_registered_and_conform():
    assert {"yield_lines", "adjacent_gaps"} <= set(GAP_EXTRACTORS)
    tr, ap, _ = synthetic_yield_site(n_subjects=60, duration=800.0)
    rep = check_gap_extractor(YieldLineExtractor([ap], prefix="r1/"), tr)
    assert rep["subjects"] == 60
    tr2, truth = synthetic_merge(n_subjects=40)
    ex = AdjacentGapExtractor(2, 1, axis="x", merge_start=0.0, prefix="m/")
    assert check_gap_extractor(ex, tr2)["subjects"] == np.isfinite(truth["departure"]).sum()
    assert str(ex.extract(tr2).subject[0]).startswith("m/")
    json.dumps(ex.settings)
