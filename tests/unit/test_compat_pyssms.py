"""``pyssms`` (the name up to 0.2.0rc1) stays an alias of ``trajflow``."""

import importlib
import json
import warnings
from pathlib import Path

SNAP = Path(__file__).parent / "data" / "api_snapshot_pyssms.json"


def _old():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return importlib.import_module("pyssms")


def test_every_old_name_is_the_trajflow_object():
    _old()
    api = json.loads(SNAP.read_text(encoding="utf-8"))["api"]
    n = 0
    for mn, names in api.items():
        old = importlib.import_module(mn)
        new = importlib.import_module("trajflow" + mn[len("pyssms"):])
        assert old is new or mn == "pyssms", mn
        for name in names:
            assert getattr(old, name) is getattr(new, name), f"{mn}.{name}"
            n += 1
    assert n > 1000


def test_top_level_and_spec():
    import trajflow

    old = _old()
    assert old.indicators is trajflow.indicators and old.__version__ == trajflow.__version__
    import pyssms.flow.fd

    assert pyssms.flow.fd.__spec__.name == "trajflow.flow.fd"


def test_unknown_old_module_fails_cleanly():
    _old()
    try:
        importlib.import_module("pyssms.does_not_exist")
    except ModuleNotFoundError:
        pass
    else:  # pragma: no cover
        raise AssertionError


def test_legacy_env_var(monkeypatch, tmp_path):
    from trajflow.catalog import data_home

    monkeypatch.delenv("TRAJFLOW_DATA_HOME", raising=False)
    monkeypatch.setenv("PYSSMS_DATA_HOME", str(tmp_path))
    assert data_home() == tmp_path
    other = tmp_path / "new"
    other.mkdir()
    monkeypatch.setenv("TRAJFLOW_DATA_HOME", str(other))
    assert data_home() == other


def test_validation_spec_under_old_package_name():
    from trajflow.validation import load_spec

    assert load_spec("example", package="pyssms") == load_spec("example")


def test_legacy_entry_point_group(monkeypatch):
    import importlib.metadata as md

    from trajflow.registry import Registry

    class EP:
        def __init__(self, name, obj):
            self.name, self.value, self._obj, self.dist = name, f"m:{name}", obj, None

        def load(self):
            return self._obj

    groups = {"trajflow.thing": [EP("a", 1)], "pyssms.thing": [EP("a", 9), EP("b", 2)]}
    monkeypatch.setattr(md, "entry_points", lambda group=None: groups.get(group, []))
    r = Registry("thing", "trajflow.thing")
    assert r["a"] == 1 and r["b"] == 2
