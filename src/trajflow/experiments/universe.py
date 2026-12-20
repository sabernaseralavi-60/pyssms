"""Universes of analysis specifications: dimensions, options, exclusions and freezing.

A *specification* fixes one option for every analyst choice (indicator, threshold, smoothing,
fitting loss, ...). A :class:`Universe` lists the dimensions with their options and the
combinations excluded as incompatible. An exclusion is a mapping ``dimension -> option labels``;
a specification is excluded when, for **every** dimension named, its option is one of those
listed. The valid specifications are the remaining cells of the full factorial, in a fixed order
(dimensions as given, options as given, last dimension fastest).

A universe is plain data: :meth:`Universe.to_dict`, :meth:`Universe.from_dict` and YAML files.
:meth:`Universe.fingerprint` (SHA-256 of the canonical JSON) identifies it. Freeze it in git
before any run on data (:func:`freeze`); :func:`trajflow.experiments.run` compares the universe
it runs with the frozen one (:func:`compare`) and labels results of a changed universe *post
hoc*. Multiverse analysis: Steegen et al. (2016), doi:10.1177/1745691616658637.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.summary import Describable

__all__ = ["Dimension", "Spec", "Universe", "compare", "freeze", "load_universe"]


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _jsonable(value: Any, what: str) -> None:
    try:
        _canonical(value)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{what} is not JSON-serialisable (finite numbers only): {err}") from None


@dataclass(frozen=True)
class Dimension(Describable):
    """One analyst choice and its options.

    Attributes:
        name: Dimension name (a column of the results).
        options: Option label -> value passed to the evaluation (a number, string, list or
            mapping; JSON-serialisable). A sequence of scalars is accepted and labelled by
            ``str(value)``.
        description: What the choice is.
        reference: Where the options come from (citation, physical argument).
    """

    name: str
    options: Mapping[str, Any]
    description: str = ""
    reference: str = ""

    def __init__(self, name: str, options: Mapping[str, Any] | Sequence[Any],
                 description: str = "", reference: str = "") -> None:
        """Validate and store the options (labels must be unique and non-empty)."""
        if not isinstance(name, str) or not name:
            raise ValueError("a dimension needs a non-empty name")
        if isinstance(options, Mapping):
            opts = {str(k): v for k, v in options.items()}
            if len(opts) != len(options):
                raise ValueError(f"dimension {name!r}: option labels are not unique")
        else:
            seq = list(options)
            if any(isinstance(v, Mapping | list | tuple) for v in seq):
                raise ValueError(f"dimension {name!r}: give structured options as a mapping "
                                 "label -> value")
            opts = {str(v): v for v in seq}
            if len(opts) != len(seq):
                raise ValueError(f"dimension {name!r}: option labels are not unique")
        if not opts or any(not k for k in opts):
            raise ValueError(f"dimension {name!r} needs at least one option with a label")
        _jsonable(opts, f"options of {name!r}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "options", opts)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "reference", reference)

    @property
    def labels(self) -> tuple[str, ...]:
        """Option labels in order."""
        return tuple(self.options)

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary (``name``, ``options``, ``description``, ``reference``)."""
        return {"name": self.name, "options": dict(self.options),
                "description": self.description, "reference": self.reference}


@dataclass(frozen=True)
class Spec(Describable):
    """One specification: an option label per dimension and the corresponding values.

    Attributes:
        labels: Dimension -> option label.
        values: Dimension -> option value (what the evaluation receives).
        index: Position among the valid specifications of its universe.
    """

    labels: Mapping[str, str]
    values: Mapping[str, Any]
    index: int = -1
    id: str = field(init=False)

    def __post_init__(self) -> None:
        """Compute the identifier: 12 hex digits of the SHA-256 of labels and values."""
        key = _canonical({"labels": dict(self.labels), "values": dict(self.values)})
        object.__setattr__(self, "id", hashlib.sha256(key.encode()).hexdigest()[:12])

    def __getitem__(self, dimension: str) -> Any:
        """Value of ``dimension``."""
        return self.values[dimension]

    def label(self) -> str:
        """``dim=label`` pairs joined by ``, ``."""
        return ", ".join(f"{k}={v}" for k, v in self.labels.items())


@dataclass(frozen=True)
class Universe(Describable):
    """Dimensions with options, minus excluded combinations.

    Attributes:
        dimensions: The analyst choices, in order.
        exclude: Exclusion rules, each ``dimension -> option labels`` (see the module docstring).
        name: Universe name.
        description: Purpose, estimands, data; free text.
    """

    dimensions: tuple[Dimension, ...]
    exclude: tuple[Mapping[str, tuple[str, ...]], ...] = ()
    name: str = "universe"
    description: str = ""

    def __init__(self, dimensions: Sequence[Dimension], exclude: Sequence[Mapping[str, Any]] = (),
                 name: str = "universe", description: str = "") -> None:
        """Validate dimensions and exclusions (names and labels must exist)."""
        dims = tuple(dimensions)
        if not dims:
            raise ValueError("a universe needs at least one dimension")
        names = [d.name for d in dims]
        if len(set(names)) != len(names):
            raise ValueError(f"dimension names are not unique: {names}")
        by = {d.name: d for d in dims}
        rules: list[dict[str, tuple[str, ...]]] = []
        for i, rule in enumerate(exclude):
            if not rule:
                raise ValueError(f"exclusion {i} is empty")
            r: dict[str, tuple[str, ...]] = {}
            for dim, labs in rule.items():
                if dim not in by:
                    raise ValueError(f"exclusion {i}: unknown dimension {dim!r}")
                labs_t = (str(labs),) if isinstance(labs, str | int | float) else tuple(
                    str(x) for x in labs)
                bad = [x for x in labs_t if x not in by[dim].options]
                if bad or not labs_t:
                    raise ValueError(f"exclusion {i}: unknown options {bad} of {dim!r}")
                r[dim] = labs_t
            rules.append(r)
        object.__setattr__(self, "dimensions", dims)
        object.__setattr__(self, "exclude", tuple(rules))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "description", description)

    # ----------------------------------------------------------------- specifications
    def _cells(self) -> Iterator[tuple[str, ...]]:
        return itertools.product(*(d.labels for d in self.dimensions))

    def is_excluded(self, labels: Mapping[str, str]) -> bool:
        """Whether a combination of option labels matches an exclusion rule."""
        return any(all(labels[d] in labs for d, labs in r.items()) for r in self.exclude)

    def __iter__(self) -> Iterator[Spec]:
        """Valid specifications in order."""
        names = [d.name for d in self.dimensions]
        k = 0
        for cell in self._cells():
            labels = dict(zip(names, cell, strict=True))
            if self.is_excluded(labels):
                continue
            values = {d.name: d.options[lab] for d, lab in zip(self.dimensions, cell,
                                                                strict=True)}
            yield Spec(labels, values, k)
            k += 1

    def specs(self) -> list[Spec]:
        """All valid specifications (a list)."""
        return list(self)

    def __len__(self) -> int:
        """Number of valid specifications."""
        return sum(1 for _ in self)

    @property
    def full_size(self) -> int:
        """Cells of the full factorial (valid and excluded)."""
        return int(np.prod([len(d.options) for d in self.dimensions]))

    def dimension(self, name: str) -> Dimension:
        """The dimension called ``name``."""
        for d in self.dimensions:
            if d.name == name:
                return d
        raise KeyError(f"no dimension {name!r}; have {[d.name for d in self.dimensions]}")

    def fix(self, **labels: str) -> Universe:
        """Sub-universe with the named dimensions fixed to one option each."""
        dims = []
        for d in self.dimensions:
            if d.name in labels:
                lab = str(labels[d.name])
                if lab not in d.options:
                    raise ValueError(f"{d.name!r} has no option {lab!r}")
                dims.append(Dimension(d.name, {lab: d.options[lab]}, d.description, d.reference))
            else:
                dims.append(d)
        unknown = set(labels) - {d.name for d in self.dimensions}
        if unknown:
            raise KeyError(f"unknown dimensions {sorted(unknown)}")
        rules = [r for r in self.exclude
                 if all(not (d in labels and str(labels[d]) not in labs) for d, labs in r.items())]
        rules = [{d: tuple(x for x in labs if d not in labels or x == str(labels[d]))
                  for d, labs in r.items()} for r in rules]
        fixed = ", ".join(f"{k}={v}" for k, v in labels.items())
        return Universe(dims, rules, f"{self.name}[{fixed}]", self.description)

    def sample(self, n: int, seed: int) -> list[Spec]:
        """``n`` valid specifications drawn without replacement (in universe order).

        For universes too large to run in full; the draw is fixed by ``seed`` and should be
        recorded with the results.
        """
        specs = self.specs()
        if not 0 < n <= len(specs):
            raise ValueError(f"n must be in 1..{len(specs)}")
        idx = np.sort(np.random.default_rng(seed).choice(len(specs), n, replace=False))
        return [specs[i] for i in idx]

    # ----------------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary (YAML/JSON)."""
        return {"name": self.name, "description": self.description,
                "dimensions": [d.to_dict() for d in self.dimensions],
                "exclude": [{k: list(v) for k, v in r.items()} for r in self.exclude]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Universe:
        """Build from :meth:`to_dict` output (``dimensions`` entries may omit text fields)."""
        unknown = set(data) - {"name", "description", "dimensions", "exclude"}
        if unknown:
            raise ValueError(f"unknown universe keys {sorted(unknown)}")
        dims = [Dimension(d["name"], d["options"], d.get("description", ""),
                          d.get("reference", "")) for d in data.get("dimensions", [])]
        return cls(dims, data.get("exclude", []) or [], data.get("name", "universe"),
                   data.get("description", ""))

    def to_yaml(self) -> str:
        """YAML text of :meth:`to_dict`."""
        import yaml

        return str(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True))

    @classmethod
    def from_yaml(cls, text: str) -> Universe:
        """Build from YAML text (use :func:`load_universe` for a file)."""
        import yaml

        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise ValueError("the YAML text does not hold a mapping")
        return cls.from_dict(data.get("universe", data))

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of :meth:`to_dict` (texts included)."""
        return hashlib.sha256(_canonical(self.to_dict()).encode()).hexdigest()

    def describe(self) -> dict[str, Any]:
        """Name, dimensions with option counts, sizes and fingerprint."""
        return {"name": self.name, "dimensions": {d.name: len(d.options) for d in self.dimensions},
                "full_size": self.full_size, "valid": len(self), "exclusions": len(self.exclude),
                "fingerprint": self.fingerprint()}


def load_universe(path: str | Path) -> Universe:
    """Read a universe from a YAML file (a top-level ``universe:`` key is also accepted)."""
    return Universe.from_yaml(Path(path).read_text(encoding="utf-8"))


def freeze(universe: Universe, path: str | Path, overwrite: bool = False) -> Path:
    """Write ``universe`` as YAML with its fingerprint, to be committed before any data run.

    Raises:
        FileExistsError: If ``path`` exists and ``overwrite`` is false (a frozen universe is
            changed deliberately, never by accident).
    """
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; a frozen universe is replaced only with overwrite=True")
    p.parent.mkdir(parents=True, exist_ok=True)
    head = f"# frozen universe; fingerprint {universe.fingerprint()}\n"
    p.write_text(head + universe.to_yaml(), encoding="utf-8")
    return p


def compare(universe: Universe, frozen: Universe | str | Path) -> dict[str, Any]:
    """Differences between ``universe`` and a frozen universe (object or YAML file).

    Returns:
        ``{"post_hoc", "fingerprint", "frozen_fingerprint", "changes"}``; ``post_hoc`` is true
        when anything differs (dimensions, options, values, exclusions or texts), and
        ``changes`` lists what, in words.
    """
    ref = frozen if isinstance(frozen, Universe) else load_universe(frozen)
    changes: list[str] = []
    a = {d.name: d for d in universe.dimensions}
    b = {d.name: d for d in ref.dimensions}
    changes += [f"dimension added: {n}" for n in a if n not in b]
    changes += [f"dimension removed: {n}" for n in b if n not in a]
    for n in a.keys() & b.keys():
        oa, ob = a[n].options, b[n].options
        changes += [f"{n}: option added: {k}" for k in oa if k not in ob]
        changes += [f"{n}: option removed: {k}" for k in ob if k not in oa]
        changes += [f"{n}: value of {k} changed" for k in oa.keys() & ob.keys()
                    if _canonical(oa[k]) != _canonical(ob[k])]
    if [d.name for d in universe.dimensions if d.name in b] != [
            d.name for d in ref.dimensions if d.name in a]:
        changes.append("dimension order changed")
    ra = {_canonical({k: list(v) for k, v in r.items()}) for r in universe.exclude}
    rb = {_canonical({k: list(v) for k, v in r.items()}) for r in ref.exclude}
    changes += [f"exclusion added: {r}" for r in sorted(ra - rb)]
    changes += [f"exclusion removed: {r}" for r in sorted(rb - ra)]
    fa, fb = universe.fingerprint(), ref.fingerprint()
    if fa != fb and not changes:
        changes.append("name, description or reference texts changed")
    return {"post_hoc": fa != fb, "fingerprint": fa, "frozen_fingerprint": fb,
            "changes": sorted(changes)}
