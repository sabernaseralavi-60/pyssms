"""Illustrative multiverse of the Software Update article: calibration choices on synthetic drivers.

Eight synthetic drivers follow the Intelligent Driver Model with their own parameters behind
the package's synthetic leaders; positions carry Gaussian noise. Each driver is calibrated on
one leader and validated on another. The universe crosses the model, the calibration measure
and the optimizer; the outcome is the validation gap RMSE. Nothing here reads restricted data.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.behavior.car_following import MODELS
from trajflow.experiments import Dimension, ExperimentResult, Spec, Universe, run
from trajflow.fitting import Objective, calibrate, evaluate
from trajflow.testing import synthetic_episodes

N_DRIVERS = 8
BUDGET = 300
NOISE = 0.3  # m, standard deviation of the position noise
FREE = {"idm": ["v0", "T", "s0", "a", "b"], "gipps": None, "ovm": None}
FIXED = {"idm": {"delta": 4.0}, "gipps": None, "ovm": None}


def universe() -> Universe:
    """Model x calibration measure x optimizer (12 specifications)."""
    return Universe([
        Dimension("model", ["idm", "gipps", "ovm"], reference="Treiber and Kesting 2025, ch. 11"),
        Dimension("measure", ["gap", "speed"], reference="Punzo and Montanino 2016"),
        Dimension("optimizer", ["nelder-mead", "differential-evolution"]),
    ], name="swx-update-calibration")


def drivers(seed: int) -> dict[str, dict[str, Any]]:
    """Driver -> calibration and validation episodes (synthetic, noisy positions)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(N_DRIVERS):
        p = {"v0": 30.0, "T": 0.8 + 0.14 * k, "s0": 1.5 + 0.12 * k, "a": 0.8 + 0.1 * k,
             "b": 1.4 + 0.08 * k, "delta": 4.0}
        eps = synthetic_episodes(N_DRIVERS, params=p)
        noisy = []
        for e in (eps[k], eps[(k + 1) % N_DRIVERS]):
            err = rng.normal(0.0, NOISE, e.x.size)
            noisy.append(dataclasses.replace(e, x=e.x + err, gap=e.gap - err))
        out[f"d{k + 1}"] = {"train": [noisy[0]], "test": [noisy[1]]}
    return out


def evaluate_spec(spec: Spec, unit: dict[str, Any], seed: int | None = None) -> dict[str, float]:
    """Calibrate on the training episode, return validation errors."""
    name = spec["model"]
    model = MODELS[name]()
    res = calibrate(model, unit["train"], Objective(spec["measure"], "rmse"),
                    optimizer=spec["optimizer"], budget=BUDGET, seeds=[seed or 0],
                    free=FREE[name], fixed=FIXED[name])
    ev = evaluate(model, unit["test"], res.best.best_params)
    return {"rmse_gap": float(ev["rmse_gap"]), "rmse_speed": float(ev["rmse_speed"])}


def run_example(seed: int = 20261220,
                folder: Path | None = None) -> tuple[ExperimentResult, int]:
    """Run the universe on the drivers (resumable store in ``folder``) and save the result."""
    units = drivers(seed)
    store = None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        store = folder / "cells.jsonl"
    res = run(universe(), units, evaluate_spec, seed=seed, store=store,
              unit_info={u: {"family": "synthetic IDM drivers"} for u in units},
              note="SoftwareX update, illustrative example")
    if folder is not None:
        res.save(folder, overwrite=True)
    return res, len(units)


def figure(curve: Any, path: Path) -> Path:
    """Specification curve: median validation gap RMSE, with the options below."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dims = list(curve.labels)
    x = np.arange(len(curve.value))
    fig, axes = plt.subplots(1 + len(dims), 1, figsize=(5.5, 4.2), sharex=True,
                             gridspec_kw={"height_ratios": [3] + [1] * len(dims)})
    axes[0].plot(x, curve.value, "o", color="#2b6cb0")
    axes[0].set_ylabel("Median validation\ngap RMSE (m)")
    axes[0].set_ylim(bottom=0)
    for ax, d in zip(axes[1:], dims, strict=True):
        opts = list(dict.fromkeys(sorted(curve.labels[d])))
        y = [opts.index(v) for v in curve.labels[d]]
        ax.plot(x, y, "s", color="#444444", ms=4)
        ax.set_yticks(range(len(opts)), opts, fontsize=7)
        ax.set_ylim(-0.6, len(opts) - 0.4)
        ax.set_ylabel(d, fontsize=8, rotation=0, ha="right", va="center")
    axes[-1].set_xticks(x, [str(i + 1) for i in x], fontsize=7)
    axes[-1].set_xlabel("Specification (sorted)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return path
