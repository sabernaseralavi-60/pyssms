"""The code in README.md runs and prints what the comments say."""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

README = Path(__file__).resolve().parents[2] / "README.md"


def _blocks():
    return re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)


def test_readme_examples_run_and_match_their_comments():
    pytest.importorskip("scipy")
    ns: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for block in _blocks():
            exec(compile(block, str(README), "exec"), ns)  # noqa: S102
    assert len(_blocks()) == 4
    assert round(float(ns["ring"].v[-1].min()), 1) == 3.2
    assert round(float(ns["ring"].v[-1].max()), 1) == 18.4
    lo, hi = ns["stability_diagram"](ns["IDM"]).unstable_ranges()[0]
    assert (round(lo, 3), round(hi, 3)) == (0.021, 0.133)
    assert round(ns["fit"].capacity * 3600) == 2006
    assert round(ns["fit"].critical_density * 1000, 1) == 18.6
    assert round(ns["estimate"].critical_gap, 2) == 4.03 and round(ns["estimate"].se, 2) == 0.06
    k = ns["k"]
    assert list(k.state) == ["B"]
    assert np.round(k.tadv, 2)[0] == 0.37 and np.round(k.t2, 3)[0] == 2.685
