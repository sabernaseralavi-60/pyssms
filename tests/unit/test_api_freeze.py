"""The published public API must not break (MAP: backward compatibility).

Compares the package against ``tests/unit/data/api_snapshot.json`` (written by
``tools/make_api_snapshot.py`` from version 0.1.0). Allowed: new names, new parameters after the
recorded ones when they have a default, new dataclass fields after the recorded ones. Not allowed:
a recorded name disappearing, a recorded parameter renamed, moved, given another kind or default,
or a golden number changing.
"""

import importlib
import inspect
import json
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pytest

SNAP = json.loads((Path(__file__).parent / "data" / "api_snapshot.json").read_text("utf-8"))
ENTRIES = [(m, n, d) for m, names in SNAP["api"].items() for n, d in names.items()]


IDS = [f"{m}.{n}" for m, n, _ in ENTRIES]


@pytest.mark.parametrize(("module", "name", "desc"), ENTRIES, ids=IDS)
def test_recorded_name_is_compatible(module, name, desc):
    mod = importlib.import_module(module)
    assert hasattr(mod, name), f"{module}.{name} was removed"
    obj = getattr(mod, name)
    if desc["kind"] == "class":
        assert inspect.isclass(obj)
        if "fields" in desc:
            assert is_dataclass(obj)
            now = [f.name for f in fields(obj)]
            assert now[: len(desc["fields"])] == desc["fields"], "recorded fields changed"
    elif desc["kind"] == "function":
        params = list(inspect.signature(obj).parameters.values())
        old = desc["params"]
        assert len(params) >= len(old)
        for p, (n, kind, default) in zip(params, old, strict=False):
            got = None if p.default is inspect.Parameter.empty else repr(p.default)
            assert (p.name, p.kind.name, got) == (n, kind, default), f"parameter {n} changed"
        for p in params[len(old) :]:
            assert p.default is not inspect.Parameter.empty or p.kind in (
                p.VAR_POSITIONAL,
                p.VAR_KEYWORD,
            ), f"new parameter {p.name} needs a default"


def _same(got, want):
    got = np.asarray(got, dtype=float)
    want = np.array([np.nan if w is None else float(w) for w in want], dtype=float)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_golden_numbers():
    from trajflow import indicators, rectangle, ssm1d
    from trajflow.reference import random_encounters

    g = SNAP["golden"]
    for key, want in g.items():
        if not key.startswith("indicators/"):
            continue
        e = random_encounters(20, kind=key.split("/")[1], seed=7)
        s1 = rectangle(e.heading1, e.size1[:, 0], e.size1[:, 1])
        s2 = rectangle(e.heading2, e.size2[:, 0], e.size2[:, 1])
        k = indicators(s1, e.pos1, e.vel1, s2, e.pos2, e.vel2, horizon=10.0)
        for f in ("ttc", "tadv", "t2", "tg"):
            _same(getattr(k, f), want[f])
        assert [str(s) for s in k.state] == want["state"]
    gap = np.array([5.0, 12.0, 30.0, 2.0])
    v_l = np.array([20.0, 15.0, 25.0, 0.0])
    v_f = np.array([25.0, 18.0, 24.0, 3.0])
    a_l = np.array([-1.0, 0.5, 0.0, 0.0])
    a_f = np.array([0.0, -0.5, 1.0, 0.0])
    _same(ssm1d.ttc_poly(gap, v_l, v_f), g["ssm1d/ttc1"])
    _same(ssm1d.ttc_poly(gap, v_l, v_f, a_l, a_f), g["ssm1d/ttc2"])
    _same(ssm1d.ttcd(gap, v_l, v_f, 6.0), g["ssm1d/ttcd"])
    _same(ssm1d.drac(gap, v_l, v_f), g["ssm1d/drac"])
    _same(ssm1d.mdrac(gap, v_l, v_f, 1.0), g["ssm1d/mdrac"])
    _same(ssm1d.psd(gap, v_f, 6.0), g["ssm1d/psd"])
    _same(ssm1d.mpsd(gap, v_f, 6.0, 1.0), g["ssm1d/mpsd"])
    _same(ssm1d.sdi(gap, v_l, v_f, 6.0, 6.0, 1.0), g["ssm1d/sdi"])
    _same(ssm1d.dcia(gap, v_l, v_f, a_l, a_f, 1.0)[0], g["ssm1d/dcia"])
