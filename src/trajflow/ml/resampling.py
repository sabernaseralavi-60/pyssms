"""Resampling strategies that produce leakage-checked train/test splits of a design.

Every strategy names the evaluation question it answers (:attr:`Resampling.label`) and is
instantiated once per task, so that all learners (or models) see the same splits:

* :class:`Holdout` and :class:`GroupCV`: unseen groups (vehicles, recordings, ...);
* :class:`LeaveOneGroupOut`: transfer to an unseen site, recording or data set;
* :class:`TimeForward`: forward chaining in time over groups, with purging and an embargo;
* :class:`RowCV`: random rows, only for independent rows (refused when groups are protected);
* :class:`Custom` and :class:`FromSklearn`: explicit folds or any scikit-learn splitter.

The core strategies are implemented in numpy so that assignments do not change with library
versions and work without scikit-learn (for instance over calibration episodes).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from trajflow.ml.leakage import _units, check_splits
from trajflow.ml.task import Design, IntArray
from trajflow.registry import Registry

_MAX_LISTED = 100


__all__ = [
    "Custom",
    "FromSklearn",
    "GroupCV",
    "Holdout",
    "LeaveOneGroupOut",
    "RESAMPLINGS",
    "Resampling",
    "RowCV",
    "Splits",
    "TimeForward",
    "WithinGroupTime",
    "get_resampling",
]


@dataclass(frozen=True, eq=False)
class Splits:
    """Instantiated folds of a resampling on a design.

    Attributes:
        resampling: Description of the strategy (:meth:`Resampling.describe`).
        folds: ``(train, test)`` positions per fold.
        n: Number of units.
    """

    resampling: dict[str, Any]
    folds: tuple[tuple[IntArray, IntArray], ...]
    n: int

    def __len__(self) -> int:
        """Number of folds."""
        return len(self.folds)

    def __iter__(self) -> Iterator[tuple[IntArray, IntArray]]:
        """Iterate over ``(train, test)``."""
        return iter(self.folds)

    def fingerprint(self) -> str:
        """SHA-256 of all fold positions."""
        h = hashlib.sha256(str(self.n).encode())
        for tr, te in self.folds:
            h.update(np.asarray(tr, dtype="<i8").tobytes() + b"|")
            h.update(np.asarray(te, dtype="<i8").tobytes() + b"#")
        return h.hexdigest()

    def describe(self, units: Any = None) -> dict[str, Any]:
        """Strategy, fold sizes, fingerprint and (when known) the test groups of each fold.

        Test groups of the split group are listed when there are at most 100, otherwise counted
        and hashed; the fingerprint reproduces the positions exactly.
        """
        g = self.resampling.get("group")
        d = None if units is None else _units(units)
        folds = []
        for tr, te in self.folds:
            f: dict[str, Any] = {"n_train": int(tr.size), "n_test": int(te.size)}
            if d is not None and g is not None:
                ids = np.unique(d.group(g)[te]).astype(str)
                f["test_groups"] = (
                    ids.tolist()
                    if ids.size <= _MAX_LISTED
                    else {
                        "n": int(ids.size),
                        "sha256": hashlib.sha256("\x1f".join(ids).encode()).hexdigest(),
                    }
                )
            folds.append(f)
        return {"resampling": dict(self.resampling), "n": int(self.n), "n_folds": len(self),
                "sha256": self.fingerprint(), "folds": folds}  # fmt: skip


class Resampling:
    """Base class of resampling strategies; subclass it to add a new one.

    A new strategy implements :meth:`split` (positions of each ``(train, test)`` fold for a
    :class:`~.task.Design`) and gives its evaluation question as the class attribute ``question``
    (formatted with the instance's settings) or the property :attr:`label`. It inherits sorting,
    the leakage check, fingerprints and run records. What the check must enforce is declared:

    * ``time_ordered = True``: training must end at least ``embargo`` (an attribute, s) before
      the test period begins;
    * :meth:`crossing`: groups that the strategy puts on both sides by design (for instance a
      chronological split inside each trajectory); for those the check enforces time order
      inside every group instead of separation.

    Register it (``RESAMPLINGS.register("name", Class)`` or the entry-point group
    ``trajflow.resampling``) to use it by name, and test it with
    :func:`trajflow.testing.check_resampling`.
    """

    group: str | None = None
    question: ClassVar[str] = ""
    time_ordered: ClassVar[bool] = False

    @property
    def label(self) -> str:
        """The evaluation question the strategy answers."""
        if not self.question:
            raise NotImplementedError(f"{type(self).__name__}: set 'question' or 'label'")
        return str(self.question.format(**vars(self)))

    def crossing(self, d: Design) -> tuple[str, ...]:
        """Groups put on both sides of a split by design (default none)."""
        return ()

    def describe(self) -> dict[str, Any]:
        """Strategy name, settings and label (JSON-serialisable)."""
        settings = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        out = {"strategy": type(self).__name__, **settings, "label": self.label}
        if self.time_ordered:
            out["time_ordered"] = True
            out.setdefault("embargo", 0.0)
        return out

    def split(self, d: Design) -> Any:
        """``(train, test)`` positions of each fold (subclasses implement this)."""
        raise NotImplementedError

    def instantiate(self, units: Any, protect: Sequence[str] | None = None) -> Splits:
        """Folds on ``units`` (a :class:`~.task.Design` or :class:`~.task.Task`).

        The folds are checked by :func:`~.leakage.check_splits`.

        Raises:
            LeakageError: The splits leak (for instance :class:`RowCV` with protected groups).
        """
        d = _units(units)
        folds = tuple((np.sort(np.asarray(tr, dtype=np.intp)), np.sort(np.asarray(te, np.intp)))
                      for tr, te in self.split(d))  # fmt: skip
        desc = self.describe()
        cross = self.crossing(d)
        if cross:
            desc["crosses"] = list(cross)
        s = Splits(desc, folds, int(d.n))
        check_splits(d, s, protect)
        return s

    def __repr__(self) -> str:
        """Settings."""
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({args})"


def _groups(d: Design, group: str) -> tuple[Any, IntArray]:
    u, inv = np.unique(d.group(group), return_inverse=True)
    return u, inv.astype(np.intp)


class Holdout(Resampling):
    """One split with a random share of the groups held out.

    Args:
        group: Group to split by (all its units on one side).
        ratio: Share of groups in the test set (at least one group on each side).
        seed: Seed of the group permutation.
    """

    def __init__(self, group: str, ratio: float = 0.25, seed: int = 0) -> None:
        """Store settings."""
        if not 0 < ratio < 1:
            raise ValueError("ratio must be in (0, 1)")
        self.group, self.ratio, self.seed = group, float(ratio), int(seed)

    @property
    def label(self) -> str:
        """Unseen groups."""
        return f"unseen {self.group} (holdout)"

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        u, inv = _groups(d, str(self.group))
        if u.size < 2:
            raise ValueError(f"holdout needs at least 2 {self.group!r} groups")
        perm = np.random.default_rng(self.seed).permutation(u.size)
        k = min(max(1, round(self.ratio * u.size)), u.size - 1)
        test = np.isin(inv, perm[:k])
        return [(np.flatnonzero(~test), np.flatnonzero(test))]


class GroupCV(Resampling):
    """K-fold cross-validation over groups, balancing the number of units per fold.

    Groups are permuted with ``seed`` and then, largest first (stable), each goes to the fold
    with the fewest units so far.

    Args:
        group: Group to split by.
        folds: Number of folds (at most the number of groups).
        seed: Seed of the permutation.
        repeats: Repetitions with seeds ``seed, seed + 1, ...`` (folds are concatenated).
    """

    def __init__(self, group: str, folds: int = 5, seed: int = 0, repeats: int = 1) -> None:
        """Store settings."""
        if folds < 2 or repeats < 1:
            raise ValueError("folds >= 2 and repeats >= 1 required")
        self.group, self.folds, self.seed, self.repeats = group, int(folds), int(seed), int(
            repeats)  # fmt: skip

    @property
    def label(self) -> str:
        """Unseen groups."""
        return f"unseen {self.group} ({self.folds}-fold)"

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        u, inv = _groups(d, str(self.group))
        if u.size < self.folds:
            raise ValueError(f"{self.folds} folds need at least {self.folds} {self.group!r} "
                             f"groups, found {u.size}")  # fmt: skip
        sizes = np.bincount(inv, minlength=u.size)
        out = []
        for r in range(self.repeats):
            perm = np.random.default_rng(self.seed + r).permutation(u.size)
            order = perm[np.argsort(-sizes[perm], kind="stable")]
            fold_of = np.empty(u.size, dtype=np.intp)
            load = np.zeros(self.folds, dtype=np.int64)
            for gi in order:
                f = int(np.argmin(load))
                fold_of[gi] = f
                load[f] += sizes[gi]
            unit_fold = fold_of[inv]
            out += [(np.flatnonzero(unit_fold != f), np.flatnonzero(unit_fold == f))
                    for f in range(self.folds)]  # fmt: skip
        return out


class LeaveOneGroupOut(Resampling):
    """One fold per group (sorted ids): transfer to an unseen site, recording or data set."""

    def __init__(self, group: str) -> None:
        """Store the group."""
        self.group = group

    @property
    def label(self) -> str:
        """Transfer."""
        return f"leave-one-{self.group}-out (transfer)"

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        u, inv = _groups(d, str(self.group))
        if u.size < 2:
            raise ValueError(f"needs at least 2 {self.group!r} groups")
        return [(np.flatnonzero(inv != g), np.flatnonzero(inv == g)) for g in range(u.size)]


class TimeForward(Resampling):
    """Forward chaining over groups ordered in time, with purging and an embargo.

    Groups are ordered by their first time (ties by id) and cut into ``folds + 1`` contiguous
    blocks of near-equal numbers of groups. Fold ``k`` tests block ``k + 1`` and trains on the
    earlier blocks, keeping only groups that end at or before ``test start - embargo`` (s), so no
    training observation is later than the test period begins.

    Args:
        group: Group to split by (``"vehicle"``, ``"recording"``, ...).
        folds: Number of folds.
        embargo: Gap (s) between the end of training and the start of the test period.
    """

    def __init__(self, group: str, folds: int = 3, embargo: float = 0.0) -> None:
        """Store settings."""
        if folds < 1 or embargo < 0:
            raise ValueError("folds >= 1 and embargo >= 0 required")
        self.group, self.folds, self.embargo = group, int(folds), float(embargo)

    time_ordered = True

    @property
    def label(self) -> str:
        """Forward in time."""
        return f"forward in time by {self.group}"

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        if d.time is None or d.time_end is None:
            raise ValueError("TimeForward needs the units' times")
        u, inv = _groups(d, str(self.group))
        if u.size < self.folds + 1:
            raise ValueError(f"needs at least {self.folds + 1} {self.group!r} groups")
        start = np.full(u.size, np.inf)
        end = np.full(u.size, -np.inf)
        np.minimum.at(start, inv, d.time)
        np.maximum.at(end, inv, d.time_end)
        order = np.lexsort((np.arange(u.size), start))
        blocks = np.array_split(order, self.folds + 1)
        out = []
        for k in range(self.folds):
            test_g = blocks[k + 1]
            t0 = float(start[test_g].min())
            cand = np.concatenate(blocks[: k + 1])
            train_g = cand[end[cand] <= t0 - self.embargo]
            if train_g.size == 0:
                raise ValueError(f"fold {k}: no training group ends before the test period "
                                 "minus the embargo")  # fmt: skip
            out.append((np.flatnonzero(np.isin(inv, train_g)),
                        np.flatnonzero(np.isin(inv, test_g))))  # fmt: skip
        return out


class WithinGroupTime(Resampling):
    """Chronological split inside each group: early samples train, late samples test.

    For within-trajectory forecasting. In every group, units are ordered by start time; the
    last ``ceil(test_share * n_g)`` go to the test set and the units that end at least
    ``embargo`` seconds before the group's test start go to training (purging). Groups with
    fewer than ``min_units`` units are left out. The group (and every protected group) is on
    both sides by design; the leakage check then enforces time order inside each group.

    Args:
        group: Group to split inside (``"vehicle"``, ``"episode"``, ...).
        test_share: Share of each group's units in the test set.
        embargo: Gap (s) between training end and test start inside a group.
        min_units: Smallest group that is split.
    """

    def __init__(self, group: str, test_share: float = 0.3, embargo: float = 0.0,
                 min_units: int = 2) -> None:  # fmt: skip
        """Store settings."""
        if not 0 < test_share < 1 or embargo < 0 or min_units < 2:
            raise ValueError("test_share in (0, 1), embargo >= 0, min_units >= 2 required")
        self.group, self.test_share, self.embargo = group, float(test_share), float(embargo)
        self.min_units = int(min_units)

    question = "later samples of the same {group} (within-trajectory forecasting)"

    def crossing(self, d: Design) -> tuple[str, ...]:
        """The split group and every protected group."""
        return tuple(dict.fromkeys((*(d.protect or ()), str(self.group))))

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """One fold: early units of every group train, late units test."""
        if d.time is None or d.time_end is None:
            raise ValueError("WithinGroupTime needs the units' times")
        _, inv = _groups(d, str(self.group))
        tr, te = [], []
        for g in np.unique(inv):
            idx = np.flatnonzero(inv == g)
            if idx.size < self.min_units:
                continue
            idx = idx[np.lexsort((idx, d.time[idx]))]
            k = int(np.ceil(self.test_share * idx.size))
            test = idx[idx.size - k :]
            t0 = float(d.time[test].min())
            early = idx[: idx.size - k]
            train = early[d.time_end[early] <= t0 - self.embargo]
            if train.size:
                tr.append(train)
                te.append(test)
        if not tr:
            raise ValueError("no group long enough to split")
        return [(np.concatenate(tr), np.concatenate(te))]


class RowCV(Resampling):
    """K-fold over individual rows, only valid for independent rows.

    The leakage check refuses it when the design protects a group.
    """

    def __init__(self, folds: int = 5, seed: int = 0) -> None:
        """Store settings."""
        if folds < 2:
            raise ValueError("folds >= 2 required")
        self.folds, self.seed = int(folds), int(seed)

    @property
    def label(self) -> str:
        """Random rows."""
        return "random rows (independent observations)"

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        if d.n < self.folds:
            raise ValueError("fewer rows than folds")
        f = np.empty(d.n, dtype=np.intp)
        f[np.random.default_rng(self.seed).permutation(d.n)] = np.arange(d.n) % self.folds
        return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(self.folds)]


class Custom(Resampling):
    """Explicit folds, e.g. a fixed train/test split of a published study.

    Args:
        folds: ``(train, test)`` positions.
        label: The evaluation question.
        group: Group whose test ids are recorded.
    """

    def __init__(self, folds: Sequence[tuple[ArrayLike, ArrayLike]], label: str,
                 group: str | None = None) -> None:  # fmt: skip
        """Store the folds."""
        self._given = [(np.asarray(a, np.intp), np.asarray(b, np.intp)) for a, b in folds]
        self._label, self.group = label, group

    @property
    def label(self) -> str:
        """As given."""
        return self._label

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        return list(self._given)


class FromSklearn(Resampling):
    """Any scikit-learn splitter (``split(X, y, groups)``), e.g. ``StratifiedGroupKFold``.

    Args:
        splitter: The splitter.
        group: Group passed as ``groups`` (``None``: none).
        label: The evaluation question.
        y: Labels passed as ``y`` (for stratified splitters); taken from a task when omitted.
    """

    def __init__(self, splitter: Any, group: str | None, label: str, y: Any = None) -> None:
        """Store the splitter."""
        self._splitter, self.group, self._label, self._y = splitter, group, label, y
        self.splitter = repr(splitter)

    @property
    def label(self) -> str:
        """As given."""
        return self._label

    def instantiate(self, units: Any, protect: Sequence[str] | None = None) -> Splits:
        """As :meth:`Resampling.instantiate`, taking ``y`` from a task when available."""
        if self._y is None and hasattr(units, "y"):
            self._task_y = units.y
        return super().instantiate(units, protect)

    def split(self, d: Design) -> list[tuple[IntArray, IntArray]]:
        """Folds (see the class docstring)."""
        y = self._y if self._y is not None else getattr(self, "_task_y", None)
        g = None if self.group is None else d.group(self.group)
        return list(self._splitter.split(np.zeros((d.n, 1)), y, g))


def _validate_resampling(cls: Any) -> None:
    if not (isinstance(cls, type) and issubclass(cls, Resampling)):
        raise TypeError(f"{cls!r} is not a subclass of Resampling")
    if cls.split is Resampling.split:
        raise TypeError(f"{cls.__name__} must implement split()")


#: Resampling strategies by name (case-insensitive); extend with ``RESAMPLINGS.register`` or
#: the entry-point group ``trajflow.resampling`` (see :mod:`trajflow.registry`).
RESAMPLINGS: Registry[type[Resampling]] = Registry("resampling", "trajflow.resampling",
                                                   _validate_resampling)  # fmt: skip
for _n, _c in (("holdout", Holdout), ("group_cv", GroupCV),
               ("leave_one_group_out", LeaveOneGroupOut), ("time_forward", TimeForward),
               ("within_group_time", WithinGroupTime), ("row_cv", RowCV), ("custom", Custom),
               ("from_sklearn", FromSklearn)):  # fmt: skip
    RESAMPLINGS._builtin(_n, _c)


def get_resampling(name: str, **settings: Any) -> Resampling:
    """A strategy by name with its settings.

    Example: ``get_resampling("group_cv", group="vehicle", folds=5)``.
    """
    return RESAMPLINGS[name](**settings)
