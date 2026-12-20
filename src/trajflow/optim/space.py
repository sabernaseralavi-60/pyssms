r"""Search spaces encoded on the unit cube.

A :class:`SearchSpace` is an ordered tuple of dimensions. Every dimension owns exactly one
coordinate ``u`` of the unit cube ``[0, 1]^d``, so every optimizer sees the same encoded space
and the same budget means the same thing for all of them (MAP 10.2):

* :class:`Real` ``[lower, upper]``: ``x = lower + u (upper - lower)``; with ``log=True``
  ``x = exp(log lower + u (log upper - log lower))`` (``lower > 0``);
* :class:`Integer` ``{lower, ..., upper}``: ``n = upper - lower + 1`` equal bins of ``u``
  (with ``log=True`` the real log map rounded to the nearest integer);
* :class:`Categorical`: ``k`` equal bins of ``u``, one per choice, in the given order.

Conditional dimensions (``condition=(parent, allowed)``) keep their coordinate but are left out
of the decoded parameters unless the parent's decoded value is in ``allowed``; the parent must
come earlier. The encoding of a value is the centre of its bin (integers, categories) or the
inverse map (reals), so ``decode(encode(p)) == p``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.geometry import FloatArray

__all__ = ["Categorical", "Dimension", "Integer", "Real", "SearchSpace"]

Condition = tuple[str, tuple[Any, ...]]


def _cond(c: tuple[str, Sequence[Any]] | None) -> Condition | None:
    if c is None:
        return None
    parent, allowed = c
    vals = tuple(allowed) if isinstance(allowed, (list, tuple, set, frozenset)) else (allowed,)
    if not vals:
        raise ValueError("a condition needs at least one allowed parent value")
    return (str(parent), vals)


@dataclass(frozen=True)
class Real:
    """Continuous dimension (see the module docstring).

    Args:
        name: Parameter name.
        lower: Lower bound.
        upper: Upper bound (``> lower``).
        log: Log-uniform encoding (``lower > 0``).
        unit: Unit of the parameter (recorded).
        default: Value used by ``init="defaults"`` (default: midpoint of the encoding).
        condition: ``(parent, allowed values)`` or ``None``.
    """

    name: str
    lower: float
    upper: float
    log: bool = False
    unit: str = ""
    default: float | None = None
    condition: Condition | None = field(default=None)

    def __post_init__(self) -> None:
        """Check the bounds."""
        lo, hi = float(self.lower), float(self.upper)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"{self.name}: need finite lower < upper")
        if self.log and lo <= 0:
            raise ValueError(f"{self.name}: a log scale needs lower > 0")
        if self.default is not None and not lo <= float(self.default) <= hi:
            raise ValueError(f"{self.name}: default outside the bounds")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)
        object.__setattr__(self, "condition", _cond(self.condition))

    def decode(self, u: float) -> float:
        """Value of the coordinate ``u`` (clipped to ``[0, 1]``)."""
        u = min(max(float(u), 0.0), 1.0)
        if u in (0.0, 1.0):
            return self.lower if u == 0.0 else self.upper
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            return min(max(math.exp(a + u * (b - a)), self.lower), self.upper)
        return self.lower + u * (self.upper - self.lower)

    def encode(self, x: Any) -> float:
        """Coordinate of the value ``x`` (clipped to the bounds)."""
        xf = min(max(float(x), self.lower), self.upper)
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            return (math.log(xf) - a) / (b - a)
        return (xf - self.lower) / (self.upper - self.lower)

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {"type": "real", "name": self.name, "lower": self.lower, "upper": self.upper,
                "log": self.log, "unit": self.unit, "default": self.default,
                "condition": _cond_json(self.condition)}  # fmt: skip


@dataclass(frozen=True)
class Integer:
    """Integer dimension ``{lower, ..., upper}`` (see the module docstring)."""

    name: str
    lower: int
    upper: int
    log: bool = False
    unit: str = ""
    default: int | None = None
    condition: Condition | None = field(default=None)

    def __post_init__(self) -> None:
        """Check the bounds."""
        if int(self.lower) != self.lower or int(self.upper) != self.upper:
            raise ValueError(f"{self.name}: integer bounds required")
        if not int(self.lower) < int(self.upper):
            raise ValueError(f"{self.name}: need lower < upper")
        if self.log and self.lower <= 0:
            raise ValueError(f"{self.name}: a log scale needs lower > 0")
        if self.default is not None and not self.lower <= int(self.default) <= self.upper:
            raise ValueError(f"{self.name}: default outside the bounds")
        object.__setattr__(self, "lower", int(self.lower))
        object.__setattr__(self, "upper", int(self.upper))
        object.__setattr__(self, "condition", _cond(self.condition))

    def decode(self, u: float) -> int:
        """Value of the coordinate ``u``."""
        u = min(max(float(u), 0.0), 1.0)
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            return int(min(max(round(math.exp(a + u * (b - a))), self.lower), self.upper))
        n = self.upper - self.lower + 1
        return self.lower + min(int(u * n), n - 1)

    def encode(self, x: Any) -> float:
        """Coordinate of ``x``: the centre of its bin (log: the inverse map)."""
        k = int(min(max(round(float(x)), self.lower), self.upper))
        if self.log:
            a, b = math.log(self.lower), math.log(self.upper)
            return (math.log(k) - a) / (b - a)
        return (k - self.lower + 0.5) / (self.upper - self.lower + 1)

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {"type": "integer", "name": self.name, "lower": self.lower, "upper": self.upper,
                "log": self.log, "unit": self.unit, "default": self.default,
                "condition": _cond_json(self.condition)}  # fmt: skip


@dataclass(frozen=True)
class Categorical:
    """Categorical dimension: one equal bin of ``u`` per choice, in order."""

    name: str
    choices: tuple[Any, ...]
    unit: str = ""
    default: Any = None
    condition: Condition | None = field(default=None)

    def __post_init__(self) -> None:
        """Check the choices."""
        ch = tuple(self.choices)
        if len(ch) < 2:
            raise ValueError(f"{self.name}: need at least two choices")
        if len(set(map(repr, ch))) != len(ch):
            raise ValueError(f"{self.name}: choices must be distinct")
        if self.default is not None and self.default not in ch:
            raise ValueError(f"{self.name}: default is not a choice")
        object.__setattr__(self, "choices", ch)
        object.__setattr__(self, "condition", _cond(self.condition))

    def decode(self, u: float) -> Any:
        """Choice of the coordinate ``u``."""
        n = len(self.choices)
        return self.choices[min(int(min(max(float(u), 0.0), 1.0) * n), n - 1)]

    def encode(self, x: Any) -> float:
        """Centre of the bin of ``x``."""
        return (self.choices.index(x) + 0.5) / len(self.choices)

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description (choices as ``repr`` when not JSON types)."""
        ok = (str, int, float, bool, type(None))
        ch = [c if isinstance(c, ok) else repr(c) for c in self.choices]
        return {"type": "categorical", "name": self.name, "choices": ch, "unit": self.unit,
                "default": self.default if isinstance(self.default, ok) else repr(self.default),
                "condition": _cond_json(self.condition)}  # fmt: skip


def _cond_json(c: Condition | None) -> Any:
    if c is None:
        return None
    ok = (str, int, float, bool, type(None))
    return [c[0], [v if isinstance(v, ok) else repr(v) for v in c[1]]]


Dimension = Real | Integer | Categorical


class SearchSpace(Sequence[Dimension]):
    """Ordered dimensions on the unit cube (see the module docstring).

    Args:
        dims: Dimensions; names distinct; a conditional dimension's parent comes earlier.
    """

    def __init__(self, dims: Sequence[Dimension]) -> None:
        """Check names and conditions."""
        self.dims: tuple[Dimension, ...] = tuple(dims)
        if not self.dims:
            raise ValueError("a search space needs at least one dimension")
        names = [d.name for d in self.dims]
        if len(set(names)) != len(names):
            raise ValueError(f"dimension names must be distinct: {names}")
        for i, d in enumerate(self.dims):
            if d.condition is not None and d.condition[0] not in names[:i]:
                raise ValueError(f"{d.name}: parent {d.condition[0]!r} must come earlier")

    @classmethod
    def from_bounds(cls, bounds: Mapping[str, tuple[float, float]],
                    log: Sequence[str] = (), units: Mapping[str, str] | None = None
                    ) -> SearchSpace:  # fmt: skip
        """Real dimensions from ``{name: (lower, upper)}`` (``log``: names on a log scale)."""
        u = dict(units or {})
        return cls([Real(n, lo, hi, n in set(log), u.get(n, "")) for n, (lo, hi) in
                    bounds.items()])  # fmt: skip

    def __len__(self) -> int:
        """Number of dimensions (= cube coordinates)."""
        return len(self.dims)

    def __getitem__(self, i: Any) -> Any:
        """Dimension by position."""
        return self.dims[i]

    def __iter__(self) -> Iterator[Dimension]:
        """Dimensions in order."""
        return iter(self.dims)

    @property
    def names(self) -> tuple[str, ...]:
        """Dimension names in order."""
        return tuple(d.name for d in self.dims)

    @property
    def dim(self) -> int:
        """Number of cube coordinates."""
        return len(self.dims)

    def decode(self, u: ArrayLike) -> dict[str, Any]:
        """Parameters of the point ``u`` (active dimensions only)."""
        uu = np.asarray(u, dtype=float).reshape(-1)
        if uu.size != self.dim:
            raise ValueError(f"expected {self.dim} coordinates, got {uu.size}")
        out: dict[str, Any] = {}
        for d, ui in zip(self.dims, uu, strict=True):
            if d.condition is not None:
                p, allowed = d.condition
                if p not in out or out[p] not in allowed:
                    continue
            out[d.name] = d.decode(float(ui))
        return out

    def encode(self, params: Mapping[str, Any]) -> FloatArray:
        """Point of the cube for ``params``; inactive or missing dimensions take ``0.5``."""
        return np.array([d.encode(params[d.name]) if d.name in params else 0.5
                         for d in self.dims])  # fmt: skip

    def defaults(self) -> FloatArray:
        """Point of the defaults (dimensions without a default: ``0.5``)."""
        return np.array([0.5 if d.default is None else d.encode(d.default) for d in self.dims])

    def sample(self, rng: np.random.Generator, n: int | None = None) -> FloatArray:
        """Uniform point(s) of the cube."""
        out: FloatArray = rng.uniform(size=self.dim if n is None else (n, self.dim))
        return out

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description of all dimensions and the encoding."""
        return {"encoding": "unit cube, one coordinate per dimension",
                "dims": [d.describe() for d in self.dims]}  # fmt: skip
