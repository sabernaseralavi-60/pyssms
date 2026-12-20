"""Data-derived files carry their own terms, separate from the BSD licence of the code."""

import json
import re
from importlib import resources

DATA = resources.files("trajflow").joinpath("data")
ALLOWED_LEAVES = [
    r"\w+D\.(dataset|recordings)",
    r"\w+D\.\d+/motor-(motor|VRU)\.(levels|classes|counts)",
    r"\w+D\.\d+/scales\.(tau|sigma_delta|sigma_eps)",
]


def _leaves(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{p}.{k}" if p else k)
    else:
        yield p


def test_levelx_summary_has_terms_and_only_aggregates():
    s = json.loads(DATA.joinpath("summary_levelx.json").read_text(encoding="utf-8"))
    terms = s["_terms"]
    assert "non-commercial" in terms["licence_summary"].lower()
    assert "NOT covered by the BSD-3-Clause" in terms["licence_summary"]
    assert set(terms["citations"]) == {"highD", "inD", "rounD", "exiD", "uniD"}
    data = {k: v for k, v in s.items() if not k.startswith("_")}
    bad = [p for p in _leaves(data) if not any(re.fullmatch(r, p) for r in ALLOWED_LEAVES)]
    assert not bad, f"fields outside the disclosure assessment: {bad[:5]}"


def test_notices_ship_with_the_data():
    levelx = DATA.joinpath("LEVELX_NOTICE.txt").read_text(encoding="utf-8")
    assert "NOT covered by the BSD-3-Clause" in levelx and "non-commercial" in levelx
    assert "FHWA" in DATA.joinpath("NGSIM_LICENSE.txt").read_text(encoding="utf-8")
