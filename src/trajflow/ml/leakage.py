"""Leakage guards: checks of instantiated splits against the units' design.

:func:`check_splits` raises :class:`LeakageError` when

* a fold's train and test positions overlap or leave the range of units;
* a protected group (by default vehicle, track, episode) has units on both sides of a fold;
* a time-ordered split has a training unit that ends later than ``test start - embargo``;
* a group that a strategy crosses by design (:meth:`~.resampling.Resampling.crossing`) is not
  in time order inside each group.

Preprocessing is not checked here: it is kept inside the folds by fitting a fresh clone of the
whole learner (a scikit-learn ``Pipeline``) on each training set (see :mod:`.benchmark`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from trajflow.ml.task import Design

__all__ = [
    "LeakageError",
    "LeakageWarning",
    "check_splits",
]


class LeakageError(ValueError):
    """A split lets test information into training."""


class LeakageWarning(UserWarning):
    """A likely leakage pattern that is not an error by itself."""


def _units(obj: Any) -> Design:
    d = getattr(obj, "design", obj)
    if not isinstance(d, Design):
        raise TypeError("expected a Design or a Task")
    return d


def check_splits(units: Any, splits: Any, protect: Sequence[str] | None = None) -> dict[str, Any]:
    """Check ``splits`` (a :class:`~.resampling.Splits`) against ``units``.

    Args:
        units: :class:`~.task.Design` or :class:`~.task.Task`.
        splits: Instantiated splits.
        protect: Groups that must not cross (default: the design's ``protect``).

    Returns:
        What was checked: ``{"protect": [...], "time_ordered": bool, "n_folds": int}``.

    Raises:
        LeakageError: See the module docstring.
    """
    d = _units(units)
    desc = splits.resampling
    cross = tuple(desc.get("crosses", ()))
    prot = tuple(d.protect or ()) if protect is None else tuple(protect)
    prot = tuple(g for g in prot if g not in cross)
    timed = bool(desc.get("time_ordered", False))
    embargo = float(desc.get("embargo", 0.0))
    for k, (tr, te) in enumerate(splits):
        for name, idx in (("train", tr), ("test", te)):
            if idx.size and (idx.min() < 0 or idx.max() >= d.n):
                raise LeakageError(f"fold {k}: {name} positions outside 0..{d.n - 1}")
        if tr.size == 0 or te.size == 0:
            raise LeakageError(f"fold {k}: empty train or test set")
        if np.intersect1d(tr, te).size:
            raise LeakageError(f"fold {k}: the same units are in train and test")
        for g in prot:
            v = d.group(g)
            shared = np.intersect1d(np.unique(v[tr]), np.unique(v[te]))
            if shared.size:
                raise LeakageError(
                    f"fold {k}: {shared.size} {g!r} groups are in both train and test "
                    f"(e.g. {[str(s) for s in shared[:3]]}). Split by {g!r} or a coarser group; "
                    "if ids repeat across recordings, build unique ids with "
                    "group_key(recording, id)")  # fmt: skip
        if timed:
            if d.time is None or d.time_end is None:
                raise LeakageError("a time-ordered split needs the units' times")
            last, first = float(d.time_end[tr].max()), float(d.time[te].min())
            if last > first - embargo:
                raise LeakageError(f"fold {k}: training ends at {last} s, later than the test "
                                   f"start {first} s minus the embargo {embargo} s")  # fmt: skip
        for g in cross:
            _check_within(d, g, tr, te, embargo, k)
    return {"protect": list(prot), "crosses": list(cross), "time_ordered": timed,
            "n_folds": len(splits)}  # fmt: skip


def _check_within(d: Design, g: str, tr: Any, te: Any, embargo: float, k: int) -> None:
    """Inside every group of ``g`` on both sides, training ends before its test start."""
    if d.time is None or d.time_end is None:
        raise LeakageError(f"group {g!r} crosses the split, which needs the units' times")
    _, inv = np.unique(d.group(g), return_inverse=True)
    m = int(inv.max()) + 1
    last = np.full(m, -np.inf)
    first = np.full(m, np.inf)
    np.maximum.at(last, inv[tr], d.time_end[tr])
    np.minimum.at(first, inv[te], d.time[te])
    bad = np.flatnonzero(last > first - embargo)
    if bad.size:
        raise LeakageError(f"fold {k}: in {bad.size} {g!r} groups training does not end "
                           f"{embargo} s before the test part begins")  # fmt: skip
