"""Generic, JSON-friendly summaries of result objects (``describe()`` for every dataclass).

``summarize(obj)`` turns a dataclass (or a mapping, sequence or array) into a small dictionary:
numbers, strings and booleans are kept, arrays become shape, dtype, finite count and range,
nested dataclasses are summarised recursively (their own ``describe()`` if they have one),
long sequences and mappings are shortened. ``Describable`` adds ``describe()`` built on it to a
dataclass. Units are those of the fields; nothing is converted.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = ["Describable", "summarize"]

_MAX_ITEMS = 8
_MAX_DEPTH = 3


def _array(a: np.ndarray[Any, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.dtype.kind in "biuf" and a.size:
        f = a[np.isfinite(a)] if a.dtype.kind == "f" else a
        out["n_finite"] = int(f.size)
        if f.size:
            out["min"] = float(f.min())
            out["max"] = float(f.max())
    return out


def summarize(obj: Any, depth: int = 0) -> Any:
    """Small JSON-friendly summary of ``obj`` (see the module docstring)."""
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, enum.Enum):
        return obj.name
    if isinstance(obj, np.ndarray):
        return _array(obj)
    if depth >= _MAX_DEPTH:
        return type(obj).__name__
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        own = getattr(obj, "describe", None)
        if depth and callable(own) and not isinstance(obj, Describable):
            return own()
        out: dict[str, Any] = {"type": type(obj).__name__}
        for f in dataclasses.fields(obj):
            if f.name.startswith("_") or not f.repr:
                continue
            out[f.name] = summarize(getattr(obj, f.name), depth + 1)
        return out
    if isinstance(obj, Mapping):
        keys = list(obj)
        if len(keys) > _MAX_ITEMS:
            return {"n": len(keys), "keys": [str(k) for k in keys[:_MAX_ITEMS]]}
        return {str(k): summarize(obj[k], depth + 1) for k in keys}
    if isinstance(obj, list | tuple):
        if len(obj) > _MAX_ITEMS:
            return {"n": len(obj), "first": summarize(obj[0], depth + 1)}
        return [summarize(v, depth + 1) for v in obj]
    if isinstance(obj, set | frozenset):
        return {"n": len(obj)}
    if callable(obj):
        return getattr(obj, "__name__", type(obj).__name__)
    return type(obj).__name__


class Describable:
    """Mixin giving a dataclass ``describe()``: its fields summarised by :func:`summarize`."""

    __slots__ = ()

    def describe(self) -> dict[str, Any]:
        """Fields with arrays as shape and range (units as in the fields)."""
        out = summarize(self)
        return out if isinstance(out, dict) else {"value": out}
