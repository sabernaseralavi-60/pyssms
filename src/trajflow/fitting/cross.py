"""Cross-calibration: the leakage-checked splits of :mod:`trajflow.ml` applied to calibration.

Each fold calibrates the model on its training episodes with :func:`~.runner.calibrate` and
evaluates the best parameters on the training and the held-out episodes with
:func:`~.runner.evaluate`. :func:`episode_design` gives every episode its follower as a protected
``"vehicle"`` group (made unique with the data set and recording when given), so a follower is
never calibrated and tested at once. The leader is model input, not target; a vehicle that leads
in a test episode may follow in a training one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trajflow.behavior.car_following import CarFollowingModel, EpisodeData
from trajflow.fitting.runner import CalibrationResult, calibrate, evaluate
from trajflow.ml.benchmark import _jsonable, summarise
from trajflow.ml.resampling import Resampling
from trajflow.ml.task import Design, group_key
from trajflow.summary import Describable

__all__ = [
    "CrossCalibration",
    "FoldCalibration",
    "cross_calibrate",
    "episode_design",
]


def episode_design(
    episodes: Sequence[EpisodeData],
    recording: Any = None,
    site: Any = None,
    dataset: Any = None,
    groups: Mapping[str, Any] | None = None,
    name: str = "episodes",
) -> Design:
    """Design of ``episodes``: groups ``vehicle`` (follower), ``episode`` and the given ones.

    Args:
        episodes: Episodes.
        recording: Recording id, one for all or one per episode (prefixes the vehicle id).
        site: Site, scalar or per episode.
        dataset: Data set, scalar or per episode (prefixes the vehicle id).
        groups: Further groups.
        name: Label.

    Times are the first and last time of each episode (s).
    """
    n = len(episodes)
    if n == 0:
        raise ValueError("no episodes")

    def col(v: Any) -> Any:
        a = np.asarray(v)
        return np.full(n, a.item()) if a.ndim == 0 else a

    g: dict[str, Any] = {}
    for role, v in (("dataset", dataset), ("recording", recording), ("site", site)):
        if v is not None:
            g[role] = col(v)
    g.update(dict(groups or {}))
    prefix = [g[r] for r in ("dataset", "recording") if r in g]
    g["vehicle"] = group_key(*prefix, [e.follower for e in episodes])
    g["episode"] = group_key(*prefix, [e.episode for e in episodes])
    return Design(n, g, [float(e.leader.t[0]) for e in episodes],
                  [float(e.leader.t[-1]) for e in episodes], name=name)  # fmt: skip


@dataclass
class FoldCalibration(Describable):
    """One fold: the calibration and the metrics of its best parameters.

    Attributes:
        fold: Fold number.
        result: Calibration on the training episodes.
        train: :func:`~.runner.evaluate` on the training episodes.
        test: :func:`~.runner.evaluate` on the held-out episodes.
    """

    fold: int
    result: CalibrationResult
    train: dict[str, Any]
    test: dict[str, Any]


@dataclass
class CrossCalibration(Describable):
    """Folds of a cross-calibration and the splits that produced them."""

    splits: dict[str, Any]
    folds: list[FoldCalibration] = field(default_factory=list)

    def table(self) -> list[dict[str, Any]]:
        """One row per fold: sizes, best value and parameters, train and test metrics."""
        rows = []
        for f in self.folds:
            b = f.result.best
            r: dict[str, Any] = {"fold": f.fold, "n_train": f.train["n_episodes"],
                                 "n_test": f.test["n_episodes"], "best_value": b.best_value,
                                 "seed": b.seed, **{f"param_{k}": v for k, v in
                                                    b.best_params.items()}}  # fmt: skip
            for side, ev in (("train", f.train), ("test", f.test)):
                r.update({f"{side}_{k}": v for k, v in ev.items() if k != "data"})
            rows.append(r)
        return rows

    def aggregate(self, level: float = 0.95, corrected: bool = False) -> dict[str, Any]:
        """:func:`~trajflow.ml.summarise` of every numeric test metric and parameter over folds."""
        rows = self.table()
        ratio = (float(np.mean([r["n_test"] / r["n_train"] for r in rows])) if corrected
                 else None)  # fmt: skip
        keys = [k for k in rows[0] if k.startswith(("test_", "param_")) or k == "best_value"]
        return {k: summarise([r[k] for r in rows], level, ratio) for k in keys}

    def record(self, repo: str | Path | None = None, note: str = "") -> dict[str, Any]:
        """Run record with the splits, every fold's calibration record and the aggregate."""
        from trajflow.ml.benchmark import ML_PACKAGES
        from trajflow.provenance import run_record

        cfg = dict(self.folds[0].result.config) if self.folds else {}
        rec = run_record(config=_jsonable(cfg), data=_jsonable({"splits": self.splits}),
                         packages=ML_PACKAGES, repo=repo, note=note)  # fmt: skip
        rec["kind"] = "cross_calibration"
        rec["folds"] = [
            _jsonable(
                {
                    "fold": f.fold,
                    "calibration": f.result.record(with_trace=False),
                    "train": f.train,
                    "test": f.test,
                }
            )
            for f in self.folds
        ]
        rec["table"] = _jsonable(self.table())
        rec["aggregate"] = self.aggregate()
        return rec

    def save(self, path: str | Path, overwrite: bool = False, **kw: Any) -> Path:
        """Write :meth:`record` as JSON."""
        from trajflow.provenance import write_record

        return write_record(self.record(**kw), path, overwrite=overwrite)


def cross_calibrate(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    resampling: Resampling,
    design: Design | None = None,
    measures: Sequence[str] = ("gap", "speed"),
    data: Mapping[str, Any] | None = None,
    **calibrate_kw: Any,
) -> CrossCalibration:
    """Calibrate on each training fold and evaluate on its held-out episodes.

    Args:
        model: Car-following model.
        episodes: All episodes.
        resampling: Strategy of :mod:`trajflow.ml.resampling` (for instance
            ``GroupCV("vehicle", 5)`` or ``LeaveOneGroupOut("recording")``).
        design: Groups and times of the episodes (default :func:`episode_design`).
        measures: Measures of the evaluation metrics.
        data: Description added to every fold's calibration record.
        **calibrate_kw: Passed to :func:`~.runner.calibrate` (objective, optimizer, budget, seeds,
            free, fixed, bounds, scheme, init).

    Raises:
        LeakageError: The splits leak (for instance a follower on both sides).
    """
    d = design if design is not None else episode_design(episodes)
    if d.n != len(episodes):
        raise ValueError(f"design has {d.n} units for {len(episodes)} episodes")
    splits = resampling.instantiate(d)
    desc = splits.describe(d)
    out = CrossCalibration(desc)
    obj, scheme = calibrate_kw.get("objective"), calibrate_kw.get("scheme")
    for k, (tr, te) in enumerate(splits):
        train = [episodes[i] for i in tr]
        test = [episodes[i] for i in te]
        info = {**dict(data or {}), "split": {"resampling": desc["resampling"], "fold": k,
                                              "sha256": desc["sha256"]}}  # fmt: skip
        res = calibrate(model, train, data=info, **calibrate_kw)
        p = res.best.best_params
        out.folds.append(FoldCalibration(
            k, res, evaluate(model, train, p, obj, measures, scheme),
            evaluate(model, test, p, obj, measures, scheme)))  # fmt: skip
    return out
