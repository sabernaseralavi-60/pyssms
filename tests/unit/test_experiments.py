import json

import numpy as np
import pytest

from trajflow.experiments import (
    ESTIMANDS,
    Dimension,
    Experiment,
    Undefined,
    UndefinedOutcome,
    Universe,
    bootstrap,
    compare,
    freeze,
    kendall_w,
    load_result,
    load_universe,
    ranking_stability,
    report,
    run,
    spec_seed,
    specification_curve,
    spread,
    variance_decomposition,
)
from trajflow.testing import ConformanceError, check_estimand, synthetic_experiment


def small_universe():
    return Universe([Dimension("a", [1, 2, 3]), Dimension("b", {"x": {"k": 1}, "y": {"k": 2}})],
                    [{"a": ["3"], "b": "y"}], "small")


# ----------------------------------------------------------------- universe
def test_universe_order_exclusion_and_ids():
    u = small_universe()
    specs = u.specs()
    assert u.full_size == 6 and len(u) == 5
    assert [s.label() for s in specs][:2] == ["a=1, b=x", "a=1, b=y"]
    assert all(s.index == i for i, s in enumerate(specs))
    assert specs[1]["b"] == {"k": 2}
    assert len({s.id for s in specs}) == 5 and specs[0].id == u.specs()[0].id


def test_universe_validation():
    with pytest.raises(ValueError):
        Universe([Dimension("a", [1]), Dimension("a", [2])])
    with pytest.raises(ValueError):
        Universe([Dimension("a", [1])], [{"b": ["1"]}])
    with pytest.raises(ValueError):
        Universe([Dimension("a", [1])], [{"a": ["9"]}])
    with pytest.raises(ValueError):
        Dimension("a", [1, 1])
    with pytest.raises(ValueError):
        Dimension("a", [[1, 2]])
    with pytest.raises(TypeError):
        Dimension("a", {"x": float("nan")})


def test_universe_yaml_roundtrip_fingerprint_and_fix(tmp_path):
    u = small_universe()
    v = Universe.from_yaml(u.to_yaml())
    assert v.fingerprint() == u.fingerprint()
    assert [s.id for s in v] == [s.id for s in u]
    f = u.fix(a="3")
    assert len(f) == 1 and f.specs()[0].labels == {"a": "3", "b": "x"}
    assert u.fix(b="x").exclude == ()
    with pytest.raises(ValueError):
        u.fix(a="9")
    p = freeze(u, tmp_path / "u.yaml")
    assert p.read_text().startswith("# frozen universe")
    with pytest.raises(FileExistsError):
        freeze(u, p)
    assert load_universe(p).fingerprint() == u.fingerprint()
    assert compare(u, p) == {"post_hoc": False, "fingerprint": u.fingerprint(),
                             "frozen_fingerprint": u.fingerprint(), "changes": []}
    changed = Universe([Dimension("a", [1, 2]), Dimension("b", {"x": {"k": 1}, "y": {"k": 5}}),
                        Dimension("c", ["z"])], [], "small")
    c = compare(changed, p)
    assert c["post_hoc"] and "a: option removed: 3" in c["changes"]
    assert "b: value of y changed" in c["changes"] and "dimension added: c" in c["changes"]
    assert any(x.startswith("exclusion removed") for x in c["changes"])


def test_sample_is_seeded_subset():
    u = small_universe()
    s1, s2 = u.sample(3, seed=1), u.sample(3, seed=1)
    assert [s.id for s in s1] == [s.id for s in s2]
    assert [s.index for s in s1] == sorted(s.index for s in s1)
    with pytest.raises(ValueError):
        u.sample(9, seed=1)


# ----------------------------------------------------------------- run
def test_run_table_undefined_and_seeds():
    u = small_universe()
    seen = []

    def ev(spec, data, seed=None):
        seen.append(seed)
        if spec["a"] == 2 and data == "u2":
            raise UndefinedOutcome("no pair")
        y = spec["a"] * spec["b"]["k"] * (10 if data == "u2" else 1)
        return {"y": y, "z": Undefined("not measured") if spec["a"] == 1 else float("inf")}

    r = run(u, {"u1": "u1", "u2": "u2"}, ev, unit_info={"u1": {"site": "A"}, "u2": {"site": "B"}},
            seed=7, data={"dataset": "demo"})
    assert r.n_rows == 10 and r.outcomes == ("y", "z")
    assert r.undefined() == {"y": {"no pair": 2},
                             "z": {"no pair": 2, "not finite": 4, "not measured": 4}}
    assert np.isnan(r.rows(unit="u2", a=2).values["y"]).all()
    assert r.rows(unit="u2", a="3").values["y"].tolist() == [30.0]
    assert seen[0] == spec_seed(7, u.specs()[0].id, "u1") and len(set(seen)) == 10
    assert r.record["seed"] == 7 and r.record["data"]["dataset"] == "demo"
    assert r.record["config"]["fingerprint"] == u.fingerprint() and r.post_hoc is None
    json.dumps(r.record)
    json.dumps(r.describe())


def test_run_errors():
    u = small_universe()
    with pytest.raises(ValueError):
        run(u, {"a": 1}, lambda s, d: {"y": 1.0} if s["a"] == 1 else {"w": 1.0})
    with pytest.raises(TypeError):
        run(u, {"a": 1}, lambda s, d: {"y": "high"})
    with pytest.raises(ValueError):
        run(u, {}, lambda s, d: {"y": 1.0})
    with pytest.raises(ValueError):
        run(u, {"a": 1}, lambda s, d: {"y": 1.0}, unit_info={"a": {"b": "clash"}})
    other = Universe([Dimension("q", [1])])
    with pytest.raises(ValueError):
        run(u, {"a": 1}, lambda s, d: {"y": 1.0}, specs=other.specs())


def test_store_resumes_without_recomputing(tmp_path):
    u = small_universe()
    calls = []

    def ev(spec, data):
        calls.append(spec.id)
        return {"y": float(spec["a"])} if spec["a"] != 2 else {"y": Undefined("skip")}

    store = tmp_path / "run.jsonl"
    r1 = run(u, {"x": 0}, ev, store=store)
    n = len(calls)
    r2 = run(u, {"x": 0}, ev, store=store)
    assert len(calls) == n == 5
    assert np.array_equal(r1.values["y"], r2.values["y"], equal_nan=True)
    assert r2.undefined() == r1.undefined()
    with pytest.raises(ValueError):
        run(Universe([Dimension("q", [1])]), {"x": 0}, ev, store=store)


def test_frozen_and_post_hoc(tmp_path):
    u = small_universe()
    p = freeze(u, tmp_path / "f.yaml")
    assert run(u, {"x": 0}, lambda s, d: {"y": 1.0}, frozen=p).post_hoc is False
    v = Universe(u.dimensions, [], "small")
    assert run(v, {"x": 0}, lambda s, d: {"y": 1.0}, frozen=p).post_hoc is True


def test_save_load_aggregate_and_pandas(tmp_path):
    r = synthetic_experiment(n_sites=2, n_recordings=2)
    r.save(tmp_path / "out")
    with pytest.raises(FileExistsError):
        r.save(tmp_path / "out")
    back = load_result(tmp_path / "out")
    assert np.allclose(back.values["Y"], r.values["Y"])
    assert back.universe.fingerprint() == r.universe.fingerprint()
    assert back.labels["story"].tolist() == r.labels["story"].tolist()
    a = r.aggregate("site")
    assert a.n_rows == len(r.universe) * 2 and set(a.unit.tolist()) == {"s0", "s1"}
    assert "family" in a.info and a.record["aggregated"]["by"] == "site"
    pd = pytest.importorskip("pandas")
    assert isinstance(r.to_pandas(), pd.DataFrame)


def test_experiment_from_yaml(tmp_path):
    u = small_universe()
    freeze(u, tmp_path / "u.yaml")
    (tmp_path / "exp.yaml").write_text(
        "name: demo\nuniverse_file: u.yaml\nfrozen: u.yaml\nseed: 3\n"
        "evaluate: trajflow.experiments.run:spec_seed\n")
    e = Experiment.from_yaml(tmp_path / "exp.yaml")
    assert e.seed == 3 and e.universe.fingerprint() == u.fingerprint()
    e.evaluate = lambda s, d: {"y": float(s["a"])}
    r = e.run({"x": 0})
    assert r.post_hoc is False and r.record["note"] == "demo"
    json.dumps(e.describe())
    with pytest.raises(ValueError):
        Experiment.from_dict({"universe": u.to_dict(), "evaluate": "m:f", "bad": 1})


# ----------------------------------------------------------------- estimands (known answers)
def test_kendall_w_known_values():
    assert kendall_w(np.array([[1.0, 2, 3], [1, 2, 3], [1, 2, 3]])) == pytest.approx(1.0)
    assert kendall_w(np.array([[1.0, 2, 3], [3, 2, 1]])) == pytest.approx(0.0)
    # three judges, four items, textbook value from the definition
    m = np.array([[1.0, 2, 3, 4], [2, 1, 3, 4], [1, 3, 2, 4]])
    rs = np.array([4, 6, 8, 12.0])
    assert kendall_w(m) == pytest.approx(12 * ((rs - 7.5) ** 2).sum() / (9 * 60))
    assert np.isnan(kendall_w(np.ones((1, 3))))


def test_known_answer_multiverse():
    r = synthetic_experiment().aggregate("site")
    rs = ranking_stability(r, "Y")
    assert rs.kendall_w == pytest.approx(1.0) and rs.reversal_rate == 0.0
    assert rs.top == "s3" and rs.top_stays == 1.0
    sp = spread(r, "Y", threshold=100.0)
    assert sp.ratio[0] == pytest.approx(3 * 4 / 1) and sp.n_defined.tolist() == [14] * 4
    assert sp.exceed_share[0] == pytest.approx(2 / 14)  # 10 * 4 * 3 = 120 with both smoothings
    assert 0 < sp.exceed_share[0] < sp.exceed_share[3] < 1
    vd = variance_decomposition(r, "Y").as_dict()
    assert vd["smoothing"] == pytest.approx(0.0, abs=1e-12)
    assert vd["threshold"] > 0.2 and vd["story"] > 0.05 and vd["unit"] > 0.05
    assert all(v == pytest.approx(0.0, abs=1e-12) for k, v in vd.items() if ":" in k)
    one = variance_decomposition(r.rows(unit="s0", story="cv"), "Y", unit=None)
    assert one.as_dict()["threshold"] == pytest.approx(1.0) and one.r2 == pytest.approx(1.0)


def test_variance_shares_match_anova_in_balanced_design():
    u = Universe([Dimension("a", [0, 1, 2]), Dimension("b", [0, 1])])
    rng = np.random.default_rng(0)
    eff = {(a, b): rng.normal() for a in range(3) for b in range(2)}
    r = run(u, {"x": 0}, lambda s, d: {"y": eff[(s["a"], s["b"])]})
    vd = variance_decomposition(r, "y", transform="none", unit=None)
    y = np.array([[eff[(a, b)] for b in range(2)] for a in range(3)])
    tss = ((y - y.mean()) ** 2).sum()
    ssa = 2 * ((y.mean(1) - y.mean()) ** 2).sum()
    ssb = 3 * ((y.mean(0) - y.mean()) ** 2).sum()
    assert vd.as_dict()["a"] == pytest.approx(ssa / tss)
    assert vd.as_dict()["b"] == pytest.approx(ssb / tss)
    assert vd.as_dict()["a:b"] == pytest.approx(1 - (ssa + ssb) / tss)
    assert vd.r2 == pytest.approx(1.0)


def test_reversals_and_dropped_specs():
    u = Universe([Dimension("c", [0, 1, 2, 3])])

    def ev(spec, d):
        if spec["c"] == 3 and d == "B":
            return {"y": Undefined("none")}
        order = {"A": 1.0, "B": 2.0} if spec["c"] < 2 else {"A": 2.0, "B": 1.0}
        return {"y": order[d] if spec["c"] != 1 else 1.0}

    r = run(u, {"A": "A", "B": "B"}, ev)
    rs = ranking_stability(r, "y")
    assert rs.n_specs == 3 and rs.n_dropped == 1
    # B > A in spec 0, tie in spec 1, A > B in spec 2: p = (0 + 0.5 + 1) / 3 for A > B
    assert rs.reversal[0, 1] == pytest.approx(0.5)


def test_specification_curve_and_estimate_registry():
    r = synthetic_experiment(n_sites=2, n_recordings=1)
    c = specification_curve(r, "Y", unit="s1r0")
    assert np.all(np.diff(c.value) >= 0) and len(c.spec) == len(r.universe)
    assert c.labels["threshold"][0] == "1.0" and c.labels["story"][0] == "cv"
    m = specification_curve(r, "Y")
    assert m.unit == "median over units"
    assert set(ESTIMANDS) >= {"spread", "ranking_stability", "variance_decomposition",
                              "specification_curve"}
    for name in ESTIMANDS:
        check_estimand(ESTIMANDS[name])
    with pytest.raises(ConformanceError):
        check_estimand(lambda res, o: 1.0)


def test_bootstrap_within_sites():
    r = synthetic_experiment(noise=0.2, seed=4)
    b = bootstrap(r, lambda x: {"w": ranking_stability(x, "Y").kendall_w,
                                "r": float(spread(x, "Y").ratio[0])},
                  within="site", n_boot=40, seed=1)
    lo, hi = b.interval()["w"]
    assert 0 < lo <= hi <= 1 and b.draws["r"].shape == (40,)
    b2 = bootstrap(r, lambda x: ranking_stability(x, "Y").kendall_w, within="site", n_boot=40,
                   seed=1)
    assert np.allclose(b2.draws["value"], b.draws["w"])
    clean = bootstrap(synthetic_experiment(), lambda x: ranking_stability(x, "Y").kendall_w,
                      within="site", n_boot=5)
    assert np.allclose(clean.draws["value"], 1.0)


def test_report_markdown_and_json():
    r = synthetic_experiment().aggregate("site")
    rep = report(r, threshold={"Y": 100.0})
    d = rep.to_dict()
    json.dumps(d, allow_nan=False)
    md = rep.to_markdown()
    assert "Kendall's W 1" in md and "| threshold |" in md and "not frozen" in md
    assert d["outcomes"]["Y"]["ranking_stability"]["top"] == "s3"
