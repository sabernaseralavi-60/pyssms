"""Running a universe of specifications over units of data, with resumable storage.

:func:`run` evaluates every valid specification of a :class:`~trajflow.experiments.Universe` on
every *unit* (a recording, a site, a calibration episode, ...). The evaluation is the caller's
function ``evaluate(spec, unit_data[, seed]) -> {outcome: value}``; it is built from trajflow's
components (indicators, detectors, fits, ...) and holds no data of its own. A value may be an
:class:`Undefined` with a reason (for example "no following pair"), or the function may raise
:class:`UndefinedOutcome`; undefined values become NaN and their reasons are counted, never
dropped silently.

Seeds: with ``seed`` given, each (specification, unit) receives its own seed derived from
``seed``, the specification identifier and the unit name, so results do not depend on the order
or on which cells were resumed. Results are rows of a long table (:class:`ExperimentResult`):
one row per specification and unit, with the option labels, unit information, outcomes and
undefined reasons, plus a run record (:func:`trajflow.provenance.run_record`).
"""

from __future__ import annotations

import csv
import importlib
import inspect
import json
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow.experiments.universe import Spec, Universe, compare
from trajflow.provenance import run_record
from trajflow.summary import Describable

__all__ = ["Experiment", "ExperimentResult", "Undefined", "UndefinedOutcome", "load_result",
           "resolve", "run", "spec_seed"]

FloatArray = NDArray[np.float64]
Evaluate = Callable[..., Mapping[str, Any]]
_AGG: dict[str, Callable[[FloatArray], float]] = {
    "mean": lambda x: float(np.mean(x)), "median": lambda x: float(np.median(x)),
    "sum": lambda x: float(np.sum(x)), "min": lambda x: float(np.min(x)),
    "max": lambda x: float(np.max(x)),
}


@dataclass(frozen=True)
class Undefined(Describable):
    """An outcome that is not defined for this specification and unit, with the reason."""

    reason: str


class UndefinedOutcome(Exception):  # noqa: N818 (a result, not an error)
    """Raised by an evaluation when no outcome is defined; the message is the reason."""


def spec_seed(seed: int, spec_id: str, unit: str) -> int:
    """Seed of one (specification, unit): independent of run order and resumption."""
    ss = np.random.SeedSequence([int(seed), zlib.crc32(spec_id.encode()),
                                 zlib.crc32(unit.encode())])
    return int(ss.generate_state(1)[0])


def resolve(target: str) -> Any:
    """Import ``"package.module:attribute"`` (an evaluation named in a YAML experiment)."""
    mod, sep, attr = target.partition(":")
    if not sep or not mod or not attr:
        raise ValueError(f"expected 'module:attribute', got {target!r}")
    obj: Any = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _name(fn: Any) -> str:
    return f"{getattr(fn, '__module__', '?')}:{getattr(fn, '__qualname__', type(fn).__name__)}"


@dataclass
class ExperimentResult(Describable):
    """Long table of a run: one row per specification and unit.

    Attributes:
        universe: The universe that was run.
        spec: Specification identifier per row.
        unit: Unit name per row.
        labels: Dimension -> option label per row.
        info: Unit information columns (site, data set, family, ...) per row.
        values: Outcome -> value per row (NaN where undefined).
        reasons: Outcome -> undefined reason per row (``""`` where defined).
        record: Run record (environment, universe, freeze status, seed, units).
    """

    universe: Universe
    spec: NDArray[np.str_]
    unit: NDArray[np.str_]
    labels: dict[str, NDArray[np.str_]]
    info: dict[str, NDArray[np.str_]]
    values: dict[str, FloatArray]
    reasons: dict[str, NDArray[np.str_]]
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        """Number of rows."""
        return int(self.spec.size)

    @property
    def outcomes(self) -> tuple[str, ...]:
        """Outcome names."""
        return tuple(self.values)

    @property
    def post_hoc(self) -> bool | None:
        """Whether the universe differs from the frozen one (``None``: nothing was frozen)."""
        fr = self.record.get("config", {}).get("freeze")
        return None if fr is None else bool(fr["post_hoc"])

    def column(self, name: str) -> NDArray[Any]:
        """A column by name: ``spec``, ``unit``, a dimension, an info column or an outcome."""
        if name == "spec":
            return self.spec
        if name == "unit":
            return self.unit
        for d in (self.labels, self.info, self.values):
            if name in d:
                return d[name]
        raise KeyError(f"no column {name!r}")

    def _take(self, keep: NDArray[np.bool_] | NDArray[np.intp]) -> ExperimentResult:
        return ExperimentResult(
            self.universe, self.spec[keep], self.unit[keep],
            {k: v[keep] for k, v in self.labels.items()},
            {k: v[keep] for k, v in self.info.items()},
            {k: v[keep] for k, v in self.values.items()},
            {k: v[keep] for k, v in self.reasons.items()}, dict(self.record))

    def rows(self, **filters: Any) -> ExperimentResult:
        """Rows whose columns equal the given values (a value may be a list of allowed values)."""
        keep = np.ones(self.n_rows, dtype=bool)
        for k, v in filters.items():
            allowed = [str(x) for x in v] if isinstance(v, list | tuple | set) else [str(v)]
            keep &= np.isin(self.column(k).astype(str), allowed)
        return self._take(keep)

    def undefined(self) -> dict[str, dict[str, int]]:
        """Outcome -> reason -> number of rows."""
        out: dict[str, dict[str, int]] = {}
        for k, r in self.reasons.items():
            u, c = np.unique(r[r != ""], return_counts=True)
            out[k] = {str(a): int(b) for a, b in zip(u, c, strict=True)}
        return out

    def matrix(self, outcome: str, unit: str = "unit") -> tuple[list[str], list[str], FloatArray]:
        """``(spec ids, unit names, values[spec, unit])``; ``unit`` may be an info column.

        Raises:
            ValueError: If a (specification, unit) pair occurs more than once (aggregate first).
        """
        su = [s for s in dict.fromkeys(self.spec.tolist())]
        uu = sorted(set(self.column(unit).astype(str).tolist()))
        si = {s: i for i, s in enumerate(su)}
        ui = {u: i for i, u in enumerate(uu)}
        m = np.full((len(su), len(uu)), np.nan)
        seen = np.zeros(m.shape, dtype=bool)
        for s, u, y in zip(self.spec, self.column(unit).astype(str), self.values[outcome],
                           strict=True):
            i, j = si[str(s)], ui[str(u)]
            if seen[i, j]:
                raise ValueError(f"several rows for spec {s} and {unit} {u}; aggregate first")
            seen[i, j] = True
            m[i, j] = y
        return su, uu, m

    def aggregate(self, by: str, how: str | Callable[[FloatArray], float] = "mean"
                  ) -> ExperimentResult:
        """Combine the units of each ``by`` group (e.g. recordings of a site) per specification.

        Undefined rows are left out; a group with no defined row stays undefined (reason
        ``"no defined unit"``). Info columns constant within a group are kept.
        """
        f = _AGG[how] if isinstance(how, str) else how
        g = self.column(by).astype(str)
        keys = list(dict.fromkeys(zip(self.spec.tolist(), g.tolist(), strict=True)))
        groups: dict[tuple[str, str], list[int]] = {k: [] for k in keys}
        for i, k in enumerate(zip(self.spec.tolist(), g.tolist(), strict=True)):
            groups[k].append(i)
        first = np.array([groups[k][0] for k in keys], dtype=np.intp)
        info = {}
        for c, col in self.info.items():
            if c != by and all(len(set(col[groups[k]].tolist())) == 1 for k in keys):
                info[c] = col[first]
        vals: dict[str, FloatArray] = {}
        reas: dict[str, NDArray[np.str_]] = {}
        for o, y in self.values.items():
            v = np.full(len(keys), np.nan)
            r = np.full(len(keys), "", dtype=object)
            for j, k in enumerate(keys):
                yy = y[groups[k]]
                yy = yy[np.isfinite(yy)]
                if yy.size:
                    v[j] = f(yy)
                else:
                    r[j] = "no defined unit"
            vals[o], reas[o] = v, r.astype(str)
        rec = dict(self.record)
        rec["aggregated"] = {"by": by, "how": how if isinstance(how, str) else _name(how)}
        return ExperimentResult(self.universe, self.spec[first], np.array([k[1] for k in keys]),
                                {k: v[first] for k, v in self.labels.items()}, info, vals, reas,
                                rec)

    def to_records(self) -> list[dict[str, Any]]:
        """Rows as dictionaries (undefined values as ``None``; reasons as ``<outcome>_reason``)."""
        out = []
        for i in range(self.n_rows):
            row: dict[str, Any] = {"spec": str(self.spec[i]), "unit": str(self.unit[i])}
            row.update({k: str(v[i]) for k, v in self.labels.items()})
            row.update({k: str(v[i]) for k, v in self.info.items()})
            for k, v in self.values.items():
                row[k] = float(v[i]) if np.isfinite(v[i]) else None
                row[f"{k}_reason"] = str(self.reasons[k][i])
            out.append(row)
        return out

    def to_pandas(self) -> Any:
        """The table as a ``pandas.DataFrame`` (needs pandas)."""
        import pandas as pd

        return pd.DataFrame.from_records(self.to_records())

    def save(self, folder: str | Path, overwrite: bool = False) -> Path:
        """Write ``results.csv``, ``universe.yaml`` and ``record.json`` into ``folder``."""
        p = Path(folder)
        files = [p / "results.csv", p / "universe.yaml", p / "record.json"]
        if not overwrite and any(f.exists() for f in files):
            raise FileExistsError(f"{p} holds results; pass overwrite=True to replace them")
        p.mkdir(parents=True, exist_ok=True)
        recs = self.to_records()
        cols = (["spec", "unit", *self.labels, *self.info]
                + [c for k in self.values for c in (k, f"{k}_reason")])
        with files[0].open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(recs)
        files[1].write_text(self.universe.to_yaml(), encoding="utf-8")
        meta = {"record": self.record, "labels": list(self.labels), "info": list(self.info),
                "outcomes": list(self.values)}
        files[2].write_text(json.dumps(meta, indent=1, sort_keys=True, allow_nan=True) + "\n",
                            encoding="utf-8")
        return p

    def describe(self) -> dict[str, Any]:
        """Universe, rows, units, outcomes, undefined counts and freeze status."""
        return {"universe": self.universe.name, "rows": self.n_rows,
                "specs": len(set(self.spec.tolist())), "units": len(set(self.unit.tolist())),
                "outcomes": list(self.values), "undefined": self.undefined(),
                "post_hoc": self.post_hoc}


def load_result(folder: str | Path) -> ExperimentResult:
    """Read a result written by :meth:`ExperimentResult.save`."""
    from trajflow.experiments.universe import load_universe

    p = Path(folder)
    meta = json.loads((p / "record.json").read_text(encoding="utf-8"))
    uni = load_universe(p / "universe.yaml")
    with (p / "results.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def col(c: str) -> NDArray[np.str_]:
        return np.array([r[c] for r in rows], dtype=str)

    vals = {o: np.array([float(r[o]) if r[o] != "" else np.nan for r in rows])
            for o in meta["outcomes"]}
    return ExperimentResult(uni, col("spec"), col("unit"), {k: col(k) for k in meta["labels"]},
                            {k: col(k) for k in meta["info"]}, vals,
                            {o: col(f"{o}_reason") for o in meta["outcomes"]}, meta["record"])


def _evaluate_one(evaluate: Evaluate, spec: Spec, data: Any, seed: int | None,
                  takes_seed: bool) -> dict[str, float | Undefined]:
    try:
        out = evaluate(spec, data, seed=seed) if takes_seed else evaluate(spec, data)
    except UndefinedOutcome as err:
        return {"*": Undefined(str(err) or "undefined")}
    if not isinstance(out, Mapping):
        raise TypeError(f"evaluate must return a mapping outcome -> value, got {type(out)}")
    res: dict[str, float | Undefined] = {}
    for k, v in out.items():
        if isinstance(v, Undefined):
            res[str(k)] = v
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise TypeError(f"outcome {k!r} is not a number: {v!r}") from None
        res[str(k)] = x if np.isfinite(x) else Undefined("not finite")
    return res


def _read_store(path: Path, fingerprint: str) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            rec = json.loads(line)
            if i == 0:
                if rec.get("fingerprint") != fingerprint:
                    raise ValueError(f"{path} belongs to another universe; use a new store")
                continue
            done[(rec["spec"], rec["unit"])] = rec["out"]
    return done


def run(universe: Universe, units: Mapping[str, Any], evaluate: Evaluate, *,
        unit_info: Mapping[str, Mapping[str, Any]] | None = None,
        specs: Sequence[Spec] | None = None, seed: int | None = None,
        frozen: Universe | str | Path | None = None, store: str | Path | None = None,
        data: Mapping[str, Any] | None = None, progress: Callable[[int, int], None] | None = None,
        note: str = "") -> ExperimentResult:
    """Evaluate every specification on every unit.

    Args:
        universe: The universe.
        units: Unit name -> what ``evaluate`` receives (trajectories, a file path, a loader, ...).
        evaluate: ``evaluate(spec, unit_data[, seed=...]) -> {outcome: number | Undefined}``;
            ``spec[dimension]`` gives an option value. Every call must return the same outcome
            names. It receives ``seed`` only if it has that parameter.
        unit_info: Unit name -> columns (``site``, ``dataset``, ``family``, ...) stored per row
            and usable by ``aggregate``, ``rows`` and the estimands.
        specs: A subset of the universe's specifications (e.g. :meth:`Universe.sample`).
        seed: Base seed; each cell gets :func:`spec_seed`.
        frozen: The frozen universe (object or YAML file); the record says whether this run is
            post hoc.
        store: JSON-lines file; finished cells are appended as they are computed and skipped
            when the run is repeated (resumption after an interruption).
        data: Data identifiers for the run record (never data rows).
        progress: Called as ``progress(done, total)`` after each cell.
        note: Free text for the record.

    Returns:
        The long table with its run record.
    """
    sp = list(universe) if specs is None else list(specs)
    if not sp:
        raise ValueError("no specification to run")
    valid = {s.id for s in universe}
    if any(s.id not in valid for s in sp):
        raise ValueError("specs must come from this universe")
    if not units:
        raise ValueError("no unit to run")
    info_cols = sorted({k for v in (unit_info or {}).values() for k in v})
    clash = set(info_cols) & ({"spec", "unit"} | {d.name for d in universe.dimensions})
    if clash:
        raise ValueError(f"unit_info columns clash with result columns: {sorted(clash)}")
    try:
        takes_seed = "seed" in inspect.signature(evaluate).parameters
    except (TypeError, ValueError):
        takes_seed = False
    fp = universe.fingerprint()
    store_p = None if store is None else Path(store)
    done = {} if store_p is None else _read_store(store_p, fp)
    if store_p is not None and not store_p.exists():
        store_p.parent.mkdir(parents=True, exist_ok=True)
        store_p.write_text(json.dumps({"fingerprint": fp, "universe": universe.name}) + "\n",
                           encoding="utf-8")
    cells: list[tuple[Spec, str, dict[str, float | Undefined]]] = []
    total, k = len(sp) * len(units), 0
    for u, payload in units.items():
        u = str(u)
        for s in sp:
            if (s.id, u) in done:
                raw = done[(s.id, u)]
                out: dict[str, float | Undefined] = {
                    a: Undefined(b["undefined"]) if isinstance(b, dict) else float(b)
                    for a, b in raw.items()}
            else:
                cs = None if seed is None else spec_seed(seed, s.id, u)
                out = _evaluate_one(evaluate, s, payload, cs, takes_seed)
                if store_p is not None:
                    ser = {a: {"undefined": b.reason} if isinstance(b, Undefined) else b
                           for a, b in out.items()}
                    with store_p.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"spec": s.id, "unit": u, "out": ser}) + "\n")
            cells.append((s, u, out))
            k += 1
            if progress is not None:
                progress(k, total)
    names: list[str] = []
    for _, _, out in cells:
        if "*" not in out:
            names = list(out)
            break
    if not names:
        raise ValueError("every evaluation was undefined; no outcome names are known")
    for s, u, out in cells:
        if "*" not in out and set(out) != set(names):
            raise ValueError(f"spec {s.id}, unit {u}: outcomes {sorted(out)} differ from "
                             f"{sorted(names)}")
    vals: dict[str, FloatArray] = {o: np.full(len(cells), np.nan) for o in names}
    reas = {o: np.full(len(cells), "", dtype=object) for o in names}
    for i, (_, _, out) in enumerate(cells):
        for o in names:
            v = out[o] if o in out else out["*"]
            if isinstance(v, Undefined):
                reas[o][i] = v.reason
            else:
                vals[o][i] = v
    info = {c: np.array([str((unit_info or {}).get(u, {}).get(c, "")) for _, u, _ in cells])
            for c in info_cols}
    config = {"universe": universe.to_dict(), "fingerprint": fp, "evaluate": _name(evaluate),
              "outcomes": names, "n_specs": len(sp), "subset": specs is not None,
              "freeze": None if frozen is None else compare(universe, frozen),
              "seeding": None if seed is None else "spec_seed(seed, spec id, unit)"}
    ids = {"units": [str(u) for u in units], **dict(data or {})}
    rec = run_record(config, seed=seed, data=ids, note=note)
    return ExperimentResult(universe, np.array([s.id for s, _, _ in cells]),
                            np.array([u for _, u, _ in cells]),
                            {d.name: np.array([s.labels[d.name] for s, _, _ in cells])
                             for d in universe.dimensions},
                            info, vals, {o: r.astype(str) for o, r in reas.items()}, rec)


@dataclass
class Experiment(Describable):
    """A declarative experiment: universe, evaluation, seed and frozen reference.

    Attributes:
        name: Experiment name.
        universe: The universe.
        evaluate: The evaluation, or its ``"module:function"`` name (YAML experiments).
        seed: Base seed (``None``: the evaluation receives none).
        frozen: Path of the frozen universe, if any.
        description: Purpose and estimands; free text.
    """

    name: str
    universe: Universe
    evaluate: Evaluate | str
    seed: int | None = None
    frozen: str | None = None
    description: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base: str | Path | None = None) -> Experiment:
        """Build from ``{name, universe | universe_file, evaluate, seed, frozen, description}``.

        Relative files are read from ``base``.
        """
        unknown = set(data) - {"name", "universe", "universe_file", "evaluate", "seed", "frozen",
                               "description"}
        if unknown:
            raise ValueError(f"unknown experiment keys {sorted(unknown)}")
        root = Path(base) if base is not None else Path(".")
        if "universe_file" in data:
            from trajflow.experiments.universe import load_universe

            uni = load_universe(root / data["universe_file"])
        else:
            uni = Universe.from_dict(data["universe"])
        frozen = data.get("frozen")
        return cls(str(data.get("name", uni.name)), uni, str(data["evaluate"]), data.get("seed"),
                   None if frozen is None else str(root / frozen), str(data.get("description", "")))

    @classmethod
    def from_yaml(cls, path: str | Path) -> Experiment:
        """Read an experiment file (relative paths in it are relative to the file)."""
        import yaml

        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"{p} does not hold a mapping")
        return cls.from_dict(data, p.parent)

    def run(self, units: Mapping[str, Any], **options: Any) -> ExperimentResult:
        """:func:`run` with this experiment's universe, evaluation, seed and frozen reference."""
        fn = resolve(self.evaluate) if isinstance(self.evaluate, str) else self.evaluate
        opts: dict[str, Any] = {"seed": self.seed, "frozen": self.frozen, "note": self.name}
        opts.update(options)
        return run(self.universe, units, fn, **opts)

    def describe(self) -> dict[str, Any]:
        """Name, universe summary, evaluation name, seed and frozen file."""
        ev = self.evaluate if isinstance(self.evaluate, str) else _name(self.evaluate)
        return {"name": self.name, "universe": self.universe.describe(), "evaluate": ev,
                "seed": self.seed, "frozen": self.frozen}

