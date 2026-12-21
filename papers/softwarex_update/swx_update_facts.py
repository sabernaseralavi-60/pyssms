"""Fact providers of the SoftwareX Software Update article (configuration, not package code).

Three providers, called by ``tools/build_article.py article.yaml``:

* :func:`package_facts`: what the installed package holds (version, modules, public names,
  registries, tests, dependencies), read from the code;
* :func:`original_facts`: numbers of the original article, with their source;
* :func:`example_facts`: the illustrative multiverse (``example.py``) run through
  ``trajflow.experiments`` on synthetic drivers; writes its result folder and figure.
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import trajflow

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from trajflow.experiments import (
    Facts,
    ranking_stability,
    specification_curve,
    spread,
    variance_decomposition,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = "Naseralavi and Mazaheri, SoftwareX 36 (2026) 103288"


def _modules() -> list[Any]:
    out = [trajflow]
    for m in pkgutil.walk_packages(trajflow.__path__, "trajflow."):
        if any(part.startswith("_") for part in m.name.split(".")):
            continue
        out.append(importlib.import_module(m.name))
    return out


def _test_functions(folder: Path) -> int:
    n = 0
    for f in folder.rglob("test_*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        n += sum(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and x.name.startswith("test_") for x in ast.walk(tree))
    return n


def package_facts(version: str = "0.3.0") -> Facts:
    """Facts read from the package and the repository."""
    from trajflow.registry import registries

    f = Facts()
    src = "trajflow (installed code)"
    f.add("version", version, "article.yaml: version of the release described")
    f.add("code_version", trajflow.__version__, "trajflow.__version__")
    f.add("version_matches", trajflow.__version__ == version, "trajflow.__version__ == version")
    mods = _modules()
    names = sorted({f"{m.__name__}.{n}" for m in mods for n in getattr(m, "__all__", ())})
    f.add("n_modules", len(mods), f"{src}: public modules (pkgutil.walk_packages)")
    f.add("n_public_names", len(names), f"{src}: names in __all__ of the public modules")
    regs = registries()
    f.add("n_registries", len(regs), "trajflow.registry.registries()")
    f.add("n_builtin_entries", sum(len(r["entries"]) for r in regs.values()),
          "trajflow.registry.registries(): built-in entries")
    for key, label in (("car-following model", "cf_models"), ("optimizer", "optimizers"),
                       ("fundamental diagram", "fd_models"), ("distribution", "distributions"),
                       ("choice model", "choice_models"), ("energy model", "energy_models")):
        f.add(f"n_{label}", len(regs[key]["entries"]), f"registry {key!r}")
    f.add("n_test_functions", _test_functions(ROOT / "tests"), "tests/: functions named test_*")
    loc = sum(1 for p in (ROOT / "src" / "trajflow").rglob("*.py")
              for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    f.add("n_source_lines", loc, "src/trajflow: non-blank lines of Python")
    py = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = [re.split(r"[<>=!~ ]", d)[0] for d in py["dependencies"]]
    f.add("core_dependencies", ", ".join({"numpy": "NumPy", "pyyaml": "PyYAML"}.get(d, d)
                                         for d in deps), "pyproject.toml [project] dependencies")
    f.add("extras", ", ".join(sorted(k for k in py["optional-dependencies"] if k != "dev")),
          "pyproject.toml optional dependencies (without dev)")
    f.add("python_min", py["requires-python"].lstrip(">="), "pyproject.toml requires-python")
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    matrix = next(j["strategy"]["matrix"] for j in ci["jobs"].values() if "strategy" in j)
    os_names = {"ubuntu": "Linux", "windows": "Windows", "macos": "macOS"}
    f.add("ci_os", " and ".join(dict.fromkeys(os_names[str(o).split("-")[0]]
                                              for o in matrix["os"])), ".github/workflows/ci.yml")
    f.add("ci_python", " and ".join(str(v) for v in matrix["python"]), ".github/workflows/ci.yml")
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q",
                          "-p", "no:cacheprovider", "tests"], cwd=ROOT, capture_output=True,
                         text=True, check=False).stdout
    m = re.search(r"(\d+) tests? collected", out)
    if m is None:
        raise RuntimeError("pytest collection failed:\n" + out[-2000:])
    f.add("n_collected_tests", int(m.group(1)),
          f"pytest --collect-only on {platform.system()}, Python {platform.python_version()}")
    return f


def original_facts() -> Facts:
    """Numbers of version 0.1.0 as published."""
    f = Facts()
    f.add("orig_version", "0.1.0", ORIGINAL + ", metadata C1")
    f.add("orig_tests", 143, ORIGINAL + ", Section 3")
    f.add("orig_doi", "10.1016/j.softx.2026.103288", "CITATION.cff preferred-citation",
          raw=True)
    f.add("orig_ssm1d", 10, ORIGINAL + ": car-following measures")
    f.add("zenodo_concept", "10.5281/zenodo.24050396", "CITATION.cff identifiers", raw=True)
    return f


def link_facts(version: str = "0.3.0",
               repository: str = "https://github.com/sabernaseralavi-60/trajflow") -> Facts:
    """Links of the release described (article.yaml)."""
    f = Facts()
    f.add("release_url", f"{repository}/releases/tag/v{version}", "article.yaml", raw=True)
    f.add("docs_url", f"{repository}/tree/v{version}/docs", "article.yaml", raw=True)
    f.add("repro_url", f"{repository}/tree/v{version}/papers/softwarex_update", "article.yaml",
          raw=True)
    return f


def example_facts(seed: int = 20261220, store: bool = True) -> Facts:
    """Run the illustrative multiverse and turn its estimands into facts."""
    import example

    res, n_units = example.run_example(seed=seed, folder=HERE / "example" if store else None)
    f = Facts()
    src = "example.py via trajflow.experiments (results in example/)"
    uni = example.universe()
    f.add("ex_n_specs", len(uni), src + ": specifications")
    f.add("ex_n_units", n_units, src + ": synthetic drivers")
    f.add("ex_n_cells", n_units * len(uni), src + ": calibrations")
    f.add("ex_budget", example.BUDGET, "example.py: objective evaluations per calibration")
    f.add("ex_noise", example.NOISE, "example.py: position noise (m, standard deviation)")
    und = res.undefined().get("rmse_gap", {})
    n_und = int(sum(und.values()))
    f.add("ex_n_undefined", n_und, src + ": undefined outcomes")
    f.add("ex_undefined_text", "no outcome was undefined" if n_und == 0
          else f"{n_und} outcomes were undefined, with their reasons", src + ": undefined outcomes")
    sp = spread(res, "rmse_gap")
    ratios = [r for r in sp.ratio if r == r]
    f.add("ex_ratio_median", float(np.median(ratios)), src + ": spread, max/min (median driver)",
          ".1f")
    f.add("ex_ratio_max", float(max(ratios)), src + ": spread, max/min", ".2f")
    rs = ranking_stability(res, "rmse_gap")
    f.add("ex_kendall_w", float(rs.kendall_w), src + ": Kendall's W of driver rankings", ".2f")
    f.add("ex_mean_reversal", float(rs.reversal_rate), src + ": mean pairwise reversal", ".2f")
    vd = variance_decomposition(res, "rmse_gap")
    shares = vd.as_dict()
    for term in ("model", "measure", "optimizer", "unit"):
        f.add(f"ex_share_{term}", float(shares[term]), src + f": type II share of {term}", ".1%")
    inter = sum(v for k, v in shares.items() if ":" in k)
    f.add("ex_share_interactions", float(inter), src + ": pairwise interactions", ".1%")
    f.add("ex_share_residual", float(vd.residual), src + ": residual share", ".1%")
    words = {"model": "the model", "measure": "the calibration measure",
             "optimizer": "the optimizer", "unit": "the driver"}
    top = max((k for k in shares if ":" in k), key=lambda k: shares[k])
    a, b = top.split(":")
    f.add("ex_top_interaction", f"{words[a]} and {words[b]}", src + ": largest interaction")
    f.add("ex_top_interaction_share", float(shares[top]), src + ": its share", ".1%")
    curve = specification_curve(res, "rmse_gap")
    f.add("ex_best_model", curve.labels["model"][0],
          src + ": best specification (median over drivers)")
    display = {"idm": "IDM", "gipps": "Gipps", "ovm": "OVM"}
    f.add("ex_best_model_name", display[curve.labels["model"][0]], src + ": display name")
    names = [display[o] for o in list(uni.dimensions[0].options)]
    f.add("ex_models", ", ".join(names[:-1]) + " or " + names[-1], "example.universe()")
    f.add("ex_best_measure", curve.labels["measure"][0], src + ": best specification")
    f.add("ex_best_rmse", float(curve.value[0]), src + ": its median gap RMSE (m)", ".2f")
    f.add("ex_worst_rmse", float(curve.value[-1]), src + ": worst median gap RMSE (m)", ".2f")
    if store:
        example.figure(curve, HERE / "figures" / "specification_curve.pdf")
    return f
