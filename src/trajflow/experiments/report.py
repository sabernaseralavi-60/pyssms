"""Reports from experiment results and their run records (dictionary and Markdown).

A report states what was run (universe, sizes, exclusions, freeze status, seed, versions), what
was undefined and why, and the estimands per outcome. Figures are left to the caller (or
:mod:`trajflow.viz`): a report carries the numbers a figure is drawn from.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.experiments.estimands import (
    ranking_stability,
    spread,
    variance_decomposition,
)
from trajflow.experiments.run import ExperimentResult, load_result
from trajflow.summary import Describable

__all__ = ["ExperimentReport", "report", "report_from_folder"]


def _f(x: Any, nd: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "NaN" if not np.isfinite(v) else f"{v:.{nd}g}"


@dataclass
class ExperimentReport(Describable):
    """Summary of a run.

    Attributes:
        header: Universe, sizes, freeze status, seed, versions.
        undefined: Outcome -> reason -> rows.
        outcomes: Outcome -> estimand name -> ``describe()`` output.
        notes: Remarks (post hoc runs, dropped specifications).
    """

    header: dict[str, Any]
    undefined: dict[str, dict[str, int]]
    outcomes: dict[str, dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary (JSON)."""
        return {"header": self.header, "undefined": self.undefined, "outcomes": self.outcomes,
                "notes": self.notes}

    def to_markdown(self) -> str:
        """Markdown text: run summary, undefined values, and one section per outcome."""
        h = self.header
        lines = [f"# Experiment report: {h['universe']}", ""]
        lines += [f"* {k}: {h[k]}" for k in ("rows", "specifications", "units", "full_size",
                                               "exclusions", "fingerprint", "frozen", "seed",
                                               "trajflow", "python", "created_utc") if k in h]
        lines += ["", "| dimension | options |", "|---|---|"]
        lines += [f"| {d} | {', '.join(o)} |" for d, o in h["dimensions"].items()]
        lines += [""] + [f"> {n}" for n in self.notes] + ([""] if self.notes else [])
        lines += ["## Undefined values", ""]
        any_u = False
        for o, reasons in self.undefined.items():
            for r, c in reasons.items():
                lines.append(f"* {o}: {r}: {c}")
                any_u = True
        if not any_u:
            lines.append("* none")
        for o, est in self.outcomes.items():
            lines += ["", f"## Outcome `{o}`", ""]
            if "spread" in est:
                s = est["spread"]
                lines += ["| unit | defined | min | max | max/min | q75/q25 | exceeding |",
                          "|---|---|---|---|---|---|---|"]
                for i, u in enumerate(s["units"]):
                    lines.append(
                        f"| {u} | {s['n_defined'][i]} | {_f(s['minimum'][i])} | "
                        f"{_f(s['maximum'][i])} | {_f(s['ratio'][i])} | "
                        f"{_f(s['iqr_ratio'][i])} | {_f(s['exceed_share'][i])} |")
                lines.append("")
            if "ranking_stability" in est:
                r = est["ranking_stability"]
                lines.append(f"Ranking over {r['n_specs']} specifications ({r['n_dropped']} left "
                             f"out): Kendall's W {_f(r['kendall_w'])}, top unit {r['top']} first "
                             f"in {_f(r['top_stays'])} of them, pairwise reversal rate "
                             f"{_f(r['reversal_rate'])}.")
                lines.append("")
            if "variance_decomposition" in est:
                v = est["variance_decomposition"]
                lines += [f"Variance shares ({v['transform']} scale, {v['n']} rows; model "
                          f"R² {_f(v['r2'])}):", "", "| term | share |", "|---|---|"]
                pairs = sorted(zip(v["terms"], v["share"], strict=True), key=lambda t: -t[1])
                lines += [f"| {t} | {_f(s)} |" for t, s in pairs]
        return "\n".join(lines) + "\n"


def _fields(obj: Any) -> dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def _plain(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return [_plain(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_plain(x) for x in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.generic):
        return _plain(obj.item())
    return obj


def report(result: ExperimentResult, outcomes: Sequence[str] | None = None, unit: str = "unit",
           threshold: Mapping[str, float] | None = None,
           transform: str = "log") -> ExperimentReport:
    """Report the run and the estimands E2-E4 of each outcome.

    Args:
        result: The long table (aggregate replicates first if the units are recordings).
        outcomes: Outcomes to report (default: all).
        unit: Unit column for the estimands.
        threshold: Outcome -> screening threshold for the exceedance share.
        transform: Scale of the variance decomposition.
    """
    rec = result.record
    uni = result.universe
    fr = rec.get("config", {}).get("freeze")
    header = {"universe": uni.name, "rows": result.n_rows,
              "specifications": len(set(result.spec.tolist())),
              "units": len(set(result.column(unit).astype(str).tolist())),
              "full_size": uni.full_size, "exclusions": len(uni.exclude),
              "fingerprint": uni.fingerprint()[:16],
              "frozen": "not frozen" if fr is None else ("post hoc" if fr["post_hoc"]
                                                         else "matches the frozen universe"),
              "seed": rec.get("seed"), "trajflow": rec.get("trajflow"),
              "python": rec.get("python"), "created_utc": rec.get("created_utc"),
              "dimensions": {d.name: list(d.labels) for d in uni.dimensions}}
    notes = []
    if fr is not None and fr["post_hoc"]:
        notes.append("Post hoc: the universe differs from the frozen one (" +
                     "; ".join(fr["changes"]) + ").")
    if rec.get("config", {}).get("subset"):
        notes.append("Only a subset of the specifications was run.")
    out: dict[str, dict[str, Any]] = {}
    for o in (outcomes or result.outcomes):
        thr = None if threshold is None else threshold.get(o)
        rs = ranking_stability(result, o, unit)
        out[o] = {"spread": _plain(_fields(spread(result, o, unit, thr))),
                  "ranking_stability": _plain(_fields(rs)),
                  "variance_decomposition": _plain(_fields(variance_decomposition(
                      result, o, transform, unit=unit)))}
        if rs.n_dropped:
            notes.append(f"{o}: {rs.n_dropped} specifications with an undefined unit are left "
                         "out of the ranking.")
    return ExperimentReport(_plain(header), result.undefined(), out, notes)


def report_from_folder(folder: str | Path, **options: Any) -> ExperimentReport:
    """:func:`report` of a result saved with :meth:`ExperimentResult.save`."""
    return report(load_result(folder), **options)
