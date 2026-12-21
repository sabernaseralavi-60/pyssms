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
* :mod:`trajflow.experiments.report`: :func:`report` (dictionary and Markdown);
* :mod:`trajflow.experiments.article`: manuscripts as configurations (:class:`Facts`,
  :func:`render`, :func:`check_limits`, :class:`Article`).

Guide: ``docs/experiments.md``.
"""

from trajflow.experiments.article import (
    Article,
    ArticleBuild,
    Fact,
    Facts,
    LimitCheck,
    Rendered,
    check_limits,
    figure_count,
    placeholders,
    render,
    word_count,
)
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
    "Article",
    "ArticleBuild",
    "Bootstrap",
    "Dimension",
    "Experiment",
    "ExperimentReport",
    "ExperimentResult",
    "Fact",
    "Facts",
    "LimitCheck",
    "RankingStability",
    "Rendered",
    "Spec",
    "SpecificationCurve",
    "Spread",
    "Undefined",
    "UndefinedOutcome",
    "Universe",
    "VarianceDecomposition",
    "bootstrap",
    "check_limits",
    "compare",
    "estimate",
    "figure_count",
    "freeze",
    "kendall_w",
    "load_result",
    "load_universe",
    "placeholders",
    "ranking_stability",
    "render",
    "report",
    "report_from_folder",
    "resolve",
    "run",
    "spec_seed",
    "specification_curve",
    "spread",
    "variance_decomposition",
    "word_count",
]
