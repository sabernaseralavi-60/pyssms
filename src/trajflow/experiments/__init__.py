"""Declarative experiments and multiverse analysis on trajflow's components (step G).

An experiment fixes a *universe* of defensible analyst choices, evaluates every specification on
every unit of data with the caller's evaluation function, and summarises how the outcomes move
over the specifications. A paper is a configuration of such experiments.

* :mod:`trajflow.experiments.universe`: :class:`Dimension`, :class:`Spec`, :class:`Universe`
  (options, exclusions, YAML), :func:`freeze` and :func:`compare` (post hoc labelling);
* :mod:`trajflow.experiments.run`: :func:`run` (seeds per cell, undefined reasons, resumable
  store), :class:`ExperimentResult` (long table, aggregation, CSV), :class:`Experiment` (YAML);
* :mod:`trajflow.experiments.estimands`: :func:`spread`, :func:`ranking_stability`,
  :func:`variance_decomposition`, :func:`specification_curve`, :func:`bootstrap`;
  registry :data:`ESTIMANDS`;
* :mod:`trajflow.experiments.report`: :func:`report` (dictionary and Markdown).

Guide: ``docs/experiments.md``.
"""

from trajflow.experiments.estimands import (
    ESTIMANDS,
    Bootstrap,
    RankingStability,
    SpecificationCurve,
    Spread,
    VarianceDecomposition,
    bootstrap,
    estimate,
    kendall_w,
    ranking_stability,
    specification_curve,
    spread,
    variance_decomposition,
)
from trajflow.experiments.report import ExperimentReport, report, report_from_folder
from trajflow.experiments.run import (
    Experiment,
    ExperimentResult,
    Undefined,
    UndefinedOutcome,
    load_result,
    resolve,
    run,
    spec_seed,
)
from trajflow.experiments.universe import (
    Dimension,
    Spec,
    Universe,
    compare,
    freeze,
    load_universe,
)

__all__ = [
    "ESTIMANDS",
    "Bootstrap",
    "Dimension",
    "Experiment",
    "ExperimentReport",
    "ExperimentResult",
    "RankingStability",
    "Spec",
    "SpecificationCurve",
    "Spread",
    "Undefined",
    "UndefinedOutcome",
    "Universe",
    "VarianceDecomposition",
    "bootstrap",
    "compare",
    "estimate",
    "freeze",
    "kendall_w",
    "load_result",
    "load_universe",
    "ranking_stability",
    "report",
    "report_from_folder",
    "resolve",
    "run",
    "spec_seed",
    "specification_curve",
    "spread",
    "variance_decomposition",
]
