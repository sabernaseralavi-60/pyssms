import dataclasses
import importlib
import inspect
import json
import pkgutil
import warnings

import numpy as np
import pytest

import trajflow
from trajflow.summary import Describable, summarize


@dataclasses.dataclass(frozen=True)
class _Inner(Describable):
    x: float
    tag: str = "a"


@dataclasses.dataclass
class _Outer(Describable):
    values: np.ndarray
    inner: _Inner
    items: list[int]
    meta: dict[str, float]
    _hidden: int = 0


def test_summarize_fields_and_arrays():
    o = _Outer(np.array([1.0, np.nan, 3.0]), _Inner(2.0), list(range(20)), {"a": 1.0})
    d = o.describe()
    assert d["type"] == "_Outer"
    assert d["values"] == {"shape": [3], "dtype": "float64", "n_finite": 2, "min": 1.0, "max": 3.0}
    assert d["inner"] == {"type": "_Inner", "x": 2.0, "tag": "a"}
    assert d["items"]["n"] == 20
    assert d["meta"] == {"a": 1.0}
    assert "_hidden" not in d
    json.dumps(d)  # JSON-friendly


def test_summarize_scalars_and_depth():
    assert summarize(np.float32(1.5)) == 1.5
    assert summarize(None) is None
    assert summarize(np.array([], dtype=float)) == {"shape": [0], "dtype": "float64"}
    nested = {"a": {"b": {"c": {"d": 1}}}}
    assert summarize(nested)["a"]["b"]["c"] == "dict"


def test_describe_on_package_classes():
    from trajflow.behavior.car_following.simulation import Noise
    from trajflow.quality import Thresholds

    d = Thresholds().describe()
    assert d["type"] == "Thresholds" and d["max_accel"] == 15.0
    assert Noise(sigma=0.2).describe()["sigma"] == 0.2
    json.dumps(d)


def _public_modules():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in pkgutil.walk_packages(trajflow.__path__, "trajflow."):
            yield importlib.import_module(m.name)


@pytest.mark.parametrize("mod", list(_public_modules()), ids=lambda m: m.__name__)
def test_api_rules(mod):
    """Every module has __all__; names exist and are documented; dataclasses describe()."""
    assert hasattr(mod, "__all__"), mod.__name__
    for n in mod.__all__:
        assert hasattr(mod, n), f"{mod.__name__}.{n}"
        o = getattr(mod, n)
        if inspect.isclass(o) or inspect.isfunction(o):
            assert inspect.getdoc(o), f"{mod.__name__}.{n} has no docstring"
        if inspect.isclass(o) and dataclasses.is_dataclass(o) and o.__module__ == mod.__name__:
            assert hasattr(o, "describe"), f"{mod.__name__}.{n} has no describe()"
