"""Units to split (:class:`Design`) and learning tasks with explicit column roles (:class:`Task`).

A :class:`Design` says how many units there are, which groups they belong to (vehicle,
recording, site, data set, ...) and when they were observed; it has no features and no target, so
the same splits serve learners and model calibration alike. A :class:`Task` adds features, a
target and its kind. Group identifiers must be unique across the whole data: track ids repeat
across recordings, so build them with :func:`group_key` (for instance ``group_key(recording,
track)``).
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Task kinds.
__all__ = [
    "Design",
    "KINDS",
    "PROTECTED_GROUPS",
    "Task",
    "group_key",
]


KINDS = ("regression", "classification")

#: Groups protected by default when a task or design has them: observations of one vehicle,
#: track or episode never go to both sides of a split (see :func:`~.leakage.check_splits`).
PROTECTED_GROUPS = ("vehicle", "track", "episode")

IntArray = NDArray[np.intp]


def group_key(*columns: ArrayLike, sep: str = "/") -> NDArray[np.str_]:
    """One identifier per row made of several columns, e.g. ``group_key(recording, track)``."""
    if not columns:
        raise ValueError("give at least one column")
    cols = [np.asarray(c) for c in columns]
    if any(c.ndim != 1 or c.size != cols[0].size for c in cols):
        raise ValueError("columns must be 1-D and of the same length")
    out = cols[0].astype(str)
    for c in cols[1:]:
        out = np.char.add(np.char.add(out, sep), c.astype(str))
    return out


def _key_array(values: ArrayLike, n: int, name: str) -> NDArray[Any]:
    a = np.asarray(values)
    if a.ndim == 0:
        a = np.full(n, a.item())
    if a.ndim != 1 or a.size != n:
        raise ValueError(f"group {name!r}: expected {n} values, got shape {a.shape}")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError(f"group {name!r} has missing or non-finite values")
    if a.dtype.kind == "O" and any(v is None for v in a):
        raise ValueError(f"group {name!r} has missing values")
    return a


def _time_array(values: ArrayLike | None, n: int, name: str) -> NDArray[np.float64] | None:
    if values is None:
        return None
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size != n:
        raise ValueError(f"{name}: expected {n} values, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has missing or non-finite values")
    return a


def _hash_array(h: Any, a: NDArray[Any]) -> None:
    if a.dtype.kind in "biuf":
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    else:
        h.update("\x1f".join(map(str, a.ravel())).encode())


@dataclass(frozen=True, eq=False)
class Design:
    """Units to split: their number, groups and observation times.

    Attributes:
        n: Number of units (rows of a task, episodes of a calibration, ...).
        groups: Group identifiers per unit, by group name (``"vehicle"``, ``"recording"``,
            ``"site"``, ``"dataset"``, ...). A scalar applies to every unit.
        time: Start time of each unit (s), needed by time-ordered resampling.
        time_end: End time of each unit (s; default ``time``), used to purge training units that
            overlap the test period.
        protect: Groups that must never cross a split (default: those of
            :data:`PROTECTED_GROUPS` that are present).
        name: Label.
    """

    n: int
    groups: Mapping[str, Any] = field(default_factory=dict)
    time: Any = None
    time_end: Any = None
    protect: Sequence[str] | None = None
    name: str = "design"

    def __post_init__(self) -> None:
        """Validate and convert to arrays."""
        if int(self.n) != self.n or self.n < 1:
            raise ValueError("n must be a positive integer")
        g = {str(k): _key_array(v, self.n, str(k)) for k, v in self.groups.items()}
        object.__setattr__(self, "groups", g)
        t = _time_array(self.time, self.n, "time")
        te = _time_array(self.time_end, self.n, "time_end") if self.time_end is not None else t
        if te is not None and t is None:
            raise ValueError("time_end needs time")
        if t is not None and te is not None and (te < t).any():
            raise ValueError("time_end must not be earlier than time")
        object.__setattr__(self, "time", t)
        object.__setattr__(self, "time_end", te)
        prot = tuple(k for k in PROTECTED_GROUPS if k in g) if self.protect is None else tuple(
            self.protect)  # fmt: skip
        unknown = [p for p in prot if p not in g]
        if unknown:
            raise KeyError(f"protected groups {unknown} not in groups {sorted(g)}")
        object.__setattr__(self, "protect", prot)

    def group(self, name: str) -> NDArray[Any]:
        """Identifiers of group ``name``."""
        try:
            return self.groups[name]  # type: ignore[no-any-return]
        except KeyError:
            raise KeyError(f"no group {name!r}; groups: {sorted(self.groups)}") from None

    def subset(self, idx: ArrayLike) -> Design:
        """Units ``idx`` (positions), keeping groups, times and protection."""
        i = np.asarray(idx, dtype=np.intp)
        t, te = self.time, self.time_end
        return Design(int(i.size), {k: v[i] for k, v in self.groups.items()},
                      None if t is None else t[i], None if te is None else te[i],
                      self.protect, self.name)  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Counts of units and groups, time range and protection (JSON-serialisable)."""
        out: dict[str, Any] = {
            "name": self.name, "n": int(self.n),
            "groups": {k: int(np.unique(v).size) for k, v in self.groups.items()},
            "protect": list(self.protect or ()),
        }  # fmt: skip
        if self.time is not None:
            out["time"] = [float(self.time.min()), float(self.time_end.max())]
        return out

    def fingerprint(self) -> str:
        """SHA-256 of the groups and times."""
        h = hashlib.sha256(str(self.n).encode())
        for k in sorted(self.groups):
            h.update(k.encode())
            _hash_array(h, self.groups[k])
        for a in (self.time, self.time_end):
            if a is not None:
                _hash_array(h, a)
        return h.hexdigest()


def _columns(data: Any) -> Mapping[str, Any]:
    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        return {str(c): np.asarray(data[c]) for c in data.columns}
    return {str(k): np.asarray(v) for k, v in dict(data).items()}


@dataclass(frozen=True, eq=False)
class Task:
    """A supervised learning task: features, target, kind and the units' design.

    Attributes:
        name: Label of the task.
        X: Features (2-D array or a pandas data frame), one row per unit.
        y: Target, one value per row.
        kind: ``"regression"`` or ``"classification"``.
        design: Groups, times and protection of the rows.
        features: Feature names.
        target: Target name.
        question: The evaluation question in words (``"unseen vehicles"``, ``"unseen site"``,
            ``"cross-dataset transfer"``, ...); recorded with every result.
    """

    name: str
    X: Any
    y: Any
    kind: str
    design: Design
    features: tuple[str, ...] = ()
    target: str = "y"
    question: str = ""

    def __post_init__(self) -> None:
        """Validate shapes and the kind."""
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        y = np.asarray(self.y)
        if y.ndim != 1:
            raise ValueError("y must be 1-D")
        object.__setattr__(self, "y", y)
        n = len(self.X)
        if n != y.size or n != self.design.n:
            raise ValueError(f"rows: X {n}, y {y.size}, design {self.design.n}")
        if self.kind == "regression" and not np.isfinite(y.astype(float)).all():
            raise ValueError("regression target has missing or non-finite values")
        if not self.features:
            cols = getattr(self.X, "columns", None)
            nf = np.shape(self.X)[1] if np.ndim(self.X) == 2 else 1
            names = [str(c) for c in cols] if cols is not None else [f"x{i}" for i in range(nf)]
            object.__setattr__(self, "features", tuple(names))
        else:
            object.__setattr__(self, "features", tuple(self.features))

    @classmethod
    def from_columns(
        cls,
        name: str,
        data: Any,
        target: str,
        features: Sequence[str],
        groups: Mapping[str, str] | Sequence[str] = (),
        time: str | None = None,
        time_end: str | None = None,
        kind: str | None = None,
        protect: Sequence[str] | None = None,
        question: str = "",
        frame: bool = False,
    ) -> Task:
        """Task from named columns (a mapping of arrays or a pandas data frame).

        Args:
            name: Label.
            data: Columns.
            target: Target column.
            features: Feature columns.
            groups: Group roles, as ``{role: column}`` or column names used as roles.
            time: Column of observation times.
            time_end: Column of end times.
            kind: Default: ``"regression"`` for a floating-point target, else classification.
            protect: Protected groups (see :class:`Design`).
            question: The evaluation question.
            frame: Keep ``X`` as a pandas data frame (for column transformers); needs pandas.

        Raises:
            ValueError: The target is among the features.
        """
        cols = _columns(data)
        feats = list(features)
        if target in feats:
            raise ValueError(f"target {target!r} is among the features")
        roles = dict(groups) if isinstance(groups, Mapping) else {g: g for g in groups}
        ident = [c for c in (*roles.values(), time, time_end) if c is not None and c in feats]
        if ident:
            from trajflow.ml.leakage import LeakageWarning

            warnings.warn(f"group or time columns used as features: {ident}; a model can "
                          "memorise identifiers", LeakageWarning, stacklevel=2)  # fmt: skip
        y = cols[target]
        if frame:
            import pandas as pd

            X: Any = pd.DataFrame({f: cols[f] for f in feats})
        else:
            X = np.column_stack([np.asarray(cols[f], dtype=float) for f in feats])
        k = kind or ("regression" if y.dtype.kind == "f" else "classification")
        des = Design(int(y.size), {r: cols[c] for r, c in roles.items()},
                     None if time is None else cols[time],
                     None if time_end is None else cols[time_end], protect, name)  # fmt: skip
        return cls(name, X, y, k, des, tuple(feats), target, question)

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.design.n)

    def rows(self, idx: ArrayLike) -> tuple[Any, NDArray[Any]]:
        """Features and target of rows ``idx``."""
        i = np.asarray(idx, dtype=np.intp)
        X = self.X.iloc[i] if hasattr(self.X, "iloc") else np.asarray(self.X)[i]
        return X, self.y[i]

    def subset(self, idx: ArrayLike) -> Task:
        """Task restricted to rows ``idx`` (for nested resampling)."""
        X, y = self.rows(idx)
        return Task(self.name, X, y, self.kind, self.design.subset(idx), self.features,
                    self.target, self.question)  # fmt: skip

    def class_counts(self, idx: ArrayLike | None = None) -> dict[str, int]:
        """Class counts (classification) of all rows or rows ``idx``."""
        y = self.y if idx is None else self.y[np.asarray(idx, dtype=np.intp)]
        u, c = np.unique(y, return_counts=True)
        return {str(a): int(b) for a, b in zip(u, c, strict=True)}

    def describe(self) -> dict[str, Any]:
        """Name, kind, question, features, target, design and fingerprint."""
        out: dict[str, Any] = {
            "name": self.name, "kind": self.kind, "question": self.question,
            "target": self.target, "features": list(self.features),
            "design": self.design.describe(), "sha256": self.fingerprint(),
        }  # fmt: skip
        if self.kind == "classification":
            out["classes"] = self.class_counts()
        return out

    def fingerprint(self) -> str:
        """SHA-256 of features, target and design (no data rows are stored)."""
        h = hashlib.sha256(self.design.fingerprint().encode())
        _hash_array(h, np.asarray(self.X))
        _hash_array(h, self.y)
        return h.hexdigest()
