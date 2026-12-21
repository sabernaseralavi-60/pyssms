"""Run the P1-highD experiment and write its per-site results.

    python studies/p1_highd_ssm1d/run_study.py run [k/n]   # cells of the k-th of n unit chunks
    python studies/p1_highd_ssm1d/run_study.py report [n_boot]

Cells are appended to ``runs_local/studies/p1_highd_ssm1d/cells.jsonl`` (git-ignored, resumable;
per-recording values). ``report`` needs every cell, aggregates recordings to sites (mean) and
writes ``results/`` (per-site table, run record, report in Markdown and JSON, bootstrap of
Kendall's W over recordings within site). Only per-site aggregates are written to ``results/``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import p1_highd  # noqa: E402

from trajflow.experiments import (  # noqa: E402
    Experiment,
    ExperimentResult,
    bootstrap,
    ranking_stability,
    report,
)

STORE = ROOT / "runs_local" / "studies" / "p1_highd_ssm1d" / "cells.jsonl"
RESULTS = HERE / "results"


def _run(chunk: str | None) -> ExperimentResult:
    exp = Experiment.from_yaml(HERE / "experiment.yaml")
    units, info = p1_highd.units()
    if chunk:
        k, n = (int(x) for x in chunk.split("/"))
        names = list(units)[k::n]
        units = {u: units[u] for u in names}
    data = {"dataset": "highD-dataset-v1.0", "input": "runs_local/ssm1d/highD (version 1)",
            "exposure": "recordingMeta totalDrivenTime"}
    return exp.run(units, unit_info=info, store=STORE, data=data)


def main(argv: list[str]) -> int:
    """Command line: ``run [k/n]`` or ``report [n_boot]``."""
    if len(argv) < 2 or argv[1] not in ("run", "report"):
        print(__doc__)
        return 2
    t0 = time.time()
    if argv[1] == "run":
        res = _run(argv[2] if len(argv) > 2 else None)
        print(json.dumps({"rows": res.n_rows, "seconds": round(time.time() - t0, 1)}))
        return 0
    n_boot = int(argv[2]) if len(argv) > 2 else 999
    res = _run(None)
    sites = res.aggregate("site", "mean")
    RESULTS.mkdir(exist_ok=True)
    sites.save(RESULTS / "sites", overwrite=True)
    rep = report(sites)
    boot: dict[str, dict[str, float]] = {}
    for o in res.outcomes:
        def w_of(r: ExperimentResult, o: str = o) -> float:
            return ranking_stability(r, o).kendall_w

        bs = bootstrap(res, w_of, within="site", n_boot=n_boot, seed=20261220)
        (key, est), = bs.estimate.items()
        lo, hi = bs.interval(0.95)[key]
        boot[o] = {"kendall_w": est, "low_95": lo, "high_95": hi, "n_boot": float(n_boot)}
    per_site: dict[str, set[str]] = {}
    for u, i in zip(res.unit.tolist(), res.column("site").tolist(), strict=True):
        per_site.setdefault(str(i), set()).add(str(u))
    counts = {k: len(v) for k, v in sorted(per_site.items())}
    extra = {"recordings_per_site": counts, "bootstrap_kendall_w": boot,
             "undefined_recording_cells": res.undefined()}
    (RESULTS / "report.json").write_text(
        json.dumps({**rep.to_dict(), **extra}, indent=1, default=str) + "\n", encoding="utf-8")
    md = rep.to_markdown() + "\n## Recordings per site and bootstrap of Kendall's W\n\n"
    md += "".join(f"* {k}: {v} recordings\n" for k, v in counts.items())
    md += ("\n| outcome | W (sites, multiverse) | 95 % bootstrap interval "
           "(recordings within site) |\n|---|---|---|\n")
    md += "".join(f"| {o} | {b['kendall_w']:.3f} | {b['low_95']:.3f} - {b['high_95']:.3f} |\n"
                  for o, b in boot.items())
    (RESULTS / "report.md").write_text(md, encoding="utf-8")
    print(json.dumps({"seconds": round(time.time() - t0, 1), "files": sorted(
        str(p.relative_to(HERE)) for p in RESULTS.rglob("*") if p.is_file())}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
