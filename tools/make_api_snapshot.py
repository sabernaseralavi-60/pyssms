"""Write the frozen public-API snapshot used by ``tests/unit/test_api_freeze.py``.

Run only when the public API is changed on purpose (and say so in CHANGELOG.md):

    python tools/make_api_snapshot.py

The snapshot holds, for every name in ``__all__`` of every public module, its kind and, for
callables, the ordered parameters with kind and default; for dataclasses, the field names in
order; plus golden numbers of a few published computations. The test then requires that every
recorded name still exists, that recorded parameters keep their order, kind and default, that
new parameters come after them with a default, and that the golden numbers are reproduced.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import pkgutil
import sys
import typing
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import trajflow  # noqa: E402

OUT = ROOT / "tests" / "unit" / "data" / "api_snapshot.json"


def public_modules() -> list[str]:
    names = ["trajflow"] + [m.name for m in pkgutil.walk_packages(trajflow.__path__, "trajflow.")]
    return sorted(n for n in set(names) if not any(p.startswith("_") for p in n.split(".")))


def describe(obj: Any) -> dict[str, Any]:
    if typing.get_origin(obj) is not None:  # NDArray[...] and other aliases: same on all Pythons
        return {"kind": "type alias"}
    if inspect.isclass(obj):
        d: dict[str, Any] = {"kind": "class"}
        if dataclasses.is_dataclass(obj):
            d["fields"] = [f.name for f in dataclasses.fields(obj)]
        return d
    if callable(obj):
        params = [
            [p.name, p.kind.name, None if p.default is inspect.Parameter.empty else repr(p.default)]
            for p in inspect.signature(obj).parameters.values()
        ]
        return {"kind": "function", "params": params}
    return {"kind": type(obj).__name__}


def enc(v: float) -> float | str | None:
    """JSON form of a float: ``None`` for NaN, ``"inf"``/``"-inf"`` for infinities."""
    if np.isnan(v):
        return None
    if np.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float(v)


def golden() -> dict[str, Any]:
    from trajflow import indicators, rectangle, ssm1d
    from trajflow.reference import KINDS, random_encounters

    out: dict[str, Any] = {}
    for kind in KINDS:
        e = random_encounters(20, kind=kind, seed=7)
        s1 = rectangle(e.heading1, e.size1[:, 0], e.size1[:, 1])
        s2 = rectangle(e.heading2, e.size2[:, 0], e.size2[:, 1])
        k = indicators(s1, e.pos1, e.vel1, s2, e.pos2, e.vel2, horizon=10.0)
        out[f"indicators/{kind}"] = {
            f: [enc(v) for v in getattr(k, f)] for f in ("ttc", "tadv", "t2", "tg")
        } | {"state": [str(s) for s in k.state]}
    gap = np.array([5.0, 12.0, 30.0, 2.0])
    v_l = np.array([20.0, 15.0, 25.0, 0.0])
    v_f = np.array([25.0, 18.0, 24.0, 3.0])
    a_l = np.array([-1.0, 0.5, 0.0, 0.0])
    a_f = np.array([0.0, -0.5, 1.0, 0.0])
    calls = {
        "ttc1": ssm1d.ttc_poly(gap, v_l, v_f),
        "ttc2": ssm1d.ttc_poly(gap, v_l, v_f, a_l, a_f),
        "ttcd": ssm1d.ttcd(gap, v_l, v_f, 6.0),
        "drac": ssm1d.drac(gap, v_l, v_f),
        "mdrac": ssm1d.mdrac(gap, v_l, v_f, 1.0),
        "psd": ssm1d.psd(gap, v_f, 6.0),
        "mpsd": ssm1d.mpsd(gap, v_f, 6.0, 1.0),
        "sdi": ssm1d.sdi(gap, v_l, v_f, 6.0, 6.0, 1.0),
        "dcia": ssm1d.dcia(gap, v_l, v_f, a_l, a_f, 1.0)[0],
    }
    for name, v in calls.items():
        out[f"ssm1d/{name}"] = [enc(x) for x in np.asarray(v, dtype=float)]
    return out


def main() -> None:
    api: dict[str, Any] = {}
    for mn in public_modules():
        m = importlib.import_module(mn)
        names = getattr(m, "__all__", None)
        if names is None:
            names = [n for n in dir(m) if not n.startswith("_")
                     and getattr(getattr(m, n), "__module__", mn) == mn]  # fmt: skip
        api[mn] = {n: describe(getattr(m, n)) for n in sorted(names) if n != "__version__"}
    snap = {"trajflow_version": trajflow.__version__, "api": api, "golden": golden()}
    OUT.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {sum(len(v) for v in api.values())} names")


if __name__ == "__main__":
    main()
