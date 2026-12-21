# Experiments and multiverse analysis (`experiments`)

An empirical result depends on choices the analyst makes: the indicator, its threshold, the
motion story, the smoothing, the fitting loss, the region size of an Edie grid, ... A
*multiverse analysis* (Steegen et al. 2016, doi:10.1177/1745691616658637) runs every defensible
combination of such choices and reports how much the conclusions move. `trajflow.experiments`
makes this a configuration of the package: a paper is a set of experiments run on its components.

## Concepts

| Object | What it is |
|---|---|
| `Dimension(name, options)` | one choice; options are `label -> value` (or a list of scalars) |
| `Universe(dimensions, exclude)` | the full factorial minus excluded combinations; an exclusion `{dim: [labels], ...}` removes a specification when, for every dimension named, its option is listed |
| `Spec` | one specification: `spec["dim"]` gives the option value, `spec.id` a stable 12-digit identifier |
| `run(universe, units, evaluate)` | evaluates every specification on every unit (recording, site, episode) |
| `ExperimentResult` | long table: one row per specification and unit, with option labels, unit information, outcomes, undefined reasons and a run record |
| `Experiment` | the declarative form (YAML): universe, evaluation `"module:function"`, seed, frozen file |

The evaluation is a function written with trajflow's components:

```python
from trajflow.experiments import Dimension, Universe, Undefined, run, report, freeze

uni = Universe(
    [Dimension("threshold", {"1.5": 1.5, "3.0": 3.0}, reference="published range"),
     Dimension("smoothing", ["none", "centred"])],
    name="demo")
freeze(uni, "universe_demo.yaml")          # commit this file before any run on data

def evaluate(spec, trajectories):
    ...                                    # indicators, detectors, fits ...
    if n_pairs == 0:
        return {"rate": Undefined("no following pair")}
    return {"rate": events_per_hour}

res = run(uni, {"rec01": traj1, "rec02": traj2}, evaluate,
          unit_info={"rec01": {"site": "A"}, "rec02": {"site": "B"}},
          seed=1, frozen="universe_demo.yaml", store="runs/demo.jsonl")
print(report(res.aggregate("site")).to_markdown())
```

Rules the module enforces:

* **Undefined is not dropped.** An outcome may be `Undefined(reason)`, the evaluation may raise
  `UndefinedOutcome(reason)`, and non-finite numbers become `Undefined("not finite")`.
  `result.undefined()` counts reasons per outcome; estimands say how many specifications they
  left out.
* **Seeds per cell.** With `seed`, each (specification, unit) gets `spec_seed(seed, spec.id,
  unit)`, so results do not depend on run order or on resumption. The evaluation receives it
  only if it has a `seed` parameter.
* **Freeze, then run.** `freeze` writes the universe with its fingerprint; `run(frozen=...)`
  compares (`compare`) and the record and report label any changed universe *post hoc*, with the
  list of changes.
* **Resumable.** `store=` appends each finished cell to a JSON-lines file; a repeated run skips
  them. A store belongs to one universe (fingerprint check).
* **Aggregates only.** The table holds outcomes and identifiers, never data rows; the run record
  (`provenance.run_record`) holds versions, the universe, the seed and the unit names.
  `result.save(folder)` writes `results.csv`, `universe.yaml` and `record.json`.

## Estimands

All are descriptive; `Y_u(c)` is the outcome of unit `u` under specification `c`.

| Function | Estimand |
|---|---|
| `spread` | per unit: min, max, `max/min`, `q75/q25` over specifications, share of specifications beyond a screening threshold |
| `ranking_stability` | Kendall's W of the unit rankings over specifications, `W = 12 S / (m² (n³ − n) − m ΣT)` with tie correction `T = Σ(t³ − t)` (Kendall and Babington Smith 1939); how often the modal top unit stays top; per pair, the share of specifications that reverse the majority order (ties count half), and its mean |
| `variance_decomposition` | type II shares of the total sum of squares of `log Y` (or `Y`) for each dimension, the unit, and pairwise interactions, from least squares on dummy codes; equal to classical ANOVA shares in a complete balanced factorial |
| `specification_curve` | values sorted over specifications with their options (data of a specification-curve figure; Simonsohn et al. 2020, doi:10.1038/s41562-020-0912-z); no inferential test |
| `bootstrap` | any statistic over bootstrap samples of replicate units (recordings) within groups (sites): sampling noise, reported beside the multiverse spread |

Compare rankings only within a family of comparable units (`result.rows(family="freeway")`).
Recordings are aggregated to sites with `result.aggregate("site", how="mean")`; a site with no
defined recording stays undefined. New estimands go into `ESTIMANDS` (entry-point group
`trajflow.estimands`); conformance check `testing.check_estimand`. Known-answer data:
`testing.synthetic_experiment` (only site, threshold and story matter; W = 1).

## YAML experiment

```yaml
name: p1-thresholds
universe_file: universe_p1.yaml    # frozen universe
frozen: universe_p1.yaml
evaluate: mystudy.evaluation:evaluate
seed: 20261220
```

`Experiment.from_yaml("experiment.yaml").run(units, unit_info=info, store="runs/p1.jsonl")`.

## Manuscripts (`experiments.article`)

A paper is a configuration of the package, and its numbers come from code. A manuscript
template holds the prose and placeholders `<<name>>` or `<<name:spec>>` (a Python format
specification, e.g. `<<share:.1%>>`); each name is a `Fact` with a value and a source (the
function, file, run record or article it came from).

| Object | What it does |
|---|---|
| `Fact(name, value, source, fmt, raw)` | one JSON value; default text: integers with thousands separators, floats with three significant digits; `raw` skips escaping (URLs, LaTeX) |
| `Facts` | ordered, unique names, `add`, `update`, `save`/`load` (`facts.json`) |
| `render(template, facts, kind)` | replaces placeholders, escapes LaTeX special characters (`kind="latex"`); refuses placeholders without a fact (all are listed) and reports unused facts |
| `word_count`, `figure_count`, `check_limits` | journal limits; left out: regions between `% wordcount: off` and `% wordcount: on` (`<!-- -->` in Markdown, e.g. metadata tables), comments, bibliography, title, authors, addresses, labels, citations, URLs; a formula counts as one word |
| `Article` (YAML) | template, output, fact providers `"module:function"` (options passed by name), limits; `build()` writes the manuscript, `facts.json` and `check.json` |

```yaml
name: softwarex-update
template: manuscript.tex.in
output: manuscript.tex
kind: latex
max_words: 4000
max_figures: 6
providers: [swx_update_facts:package_facts, swx_update_facts:example_facts]
options: {version: "0.3.0", seed: 20261220}
```

`python tools/build_article.py papers/softwarex_update/article.yaml` puts the configuration's
folder on `sys.path`, builds and exits with 1 when a limit is exceeded. Example:
`papers/softwarex_update` (SoftwareX Software Update; its illustrative multiverse runs on
synthetic drivers).

## Studies (`studies/`)

A study is a configuration like a paper: a frozen `universe.yaml`, an `experiment.yaml` naming
the evaluation (`module:function` in the study folder) and a script that runs the cells into a
resumable store and writes the report. Freeze and commit the universe before the first data run;
keep per-unit cells of restricted data outside git and commit only aggregates.
`studies/p1_highd_ssm1d` is the first (car-following measures on highD).

## What it does not do

No plotting (figures come from the tables), no parallel execution yet (cells are independent:
split the units over processes and concatenate the stores), no inferential specification-curve
test, and no causal reading of differences between data sets.
