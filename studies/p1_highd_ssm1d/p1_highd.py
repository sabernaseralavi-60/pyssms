"""P1, first frozen universe: car-following surrogate safety measures on highD (aggregates only).

Units are the 60 highD recordings; sites are the six highD locations (one freeway family). The
input of each recording is the 1-s sample of follower-leader pair-frames written by
``tools/levelx_ssm1d.py`` (version 1: provider's ``precedingId`` leader, clear gap in (0, 200] m,
one pair-frame per second; ``runs_local/ssm1d/highD/NN.npz``, git-ignored). Exposure is the
provider's ``totalDrivenTime`` (vehicle-seconds) in ``NN_recordingMeta.csv``. Nothing here reads
or writes trajectory rows beyond those local files; outputs are per-recording or per-site rates.

A specification fixes the measure (``indicator``), the parameters of its story (``params``) and
the level of the critical threshold (``threshold``). Each outcome is one aggregation (P1, D7):

* ``share``: critical pair-frames / sampled pair-frames;
* ``events_per_veh_h``: follower-leader pairs with at least one critical sample per vehicle-hour;
* ``tet_s_per_veh_h``: critical seconds (samples x sampling step) per vehicle-hour.

A value of a measure that is undefined (NaN: the gap never closes, no closing speed) is not
critical. Descriptive only: no crash outcome is used, so no measure is validated.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from trajflow import ssm1d
from trajflow.experiments.run import UndefinedOutcome
from trajflow.experiments.universe import Spec
from trajflow.geometry import FloatArray

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "runs_local" / "ssm1d" / "highD"
SAMPLE_VERSION = 1
FIELDS = ("follower", "leader", "gap", "v_f", "v_l", "a_f", "a_l")


def data_home() -> Path:
    """``TRAJFLOW_DATA_HOME`` (default ``data_raw`` of the repository)."""
    return Path(os.environ.get("TRAJFLOW_DATA_HOME", ROOT / "data_raw"))


class Recording:
    """Lazy inputs of one recording: the cached sample, its metadata and the exposure."""

    def __init__(self, sample: Path, meta_csv: Path) -> None:
        """Store the paths; nothing is read until :meth:`arrays` is called."""
        self.sample, self.meta_csv = Path(sample), Path(meta_csv)
        self._arrays: dict[str, FloatArray] | None = None
        self._values: dict[tuple[str, str], FloatArray] = {}
        self.info: dict[str, Any] = {}

    def meta(self) -> dict[str, str]:
        """The provider's recording metadata row."""
        with self.meta_csv.open(encoding="utf-8") as fh:
            return next(csv.DictReader(fh))

    def arrays(self) -> dict[str, FloatArray]:
        """Sample columns plus ``step_s`` and ``veh_h`` (sample version checked)."""
        if self._arrays is None:
            with np.load(self.sample, allow_pickle=False) as z:
                info = json.loads(str(z["_meta"]))
                if info.get("version") != SAMPLE_VERSION:
                    raise ValueError(f"{self.sample}: sample version {info.get('version')}")
                arr = {k: np.asarray(z[k], dtype=float) for k in FIELDS}
            m = self.meta()
            arr["step_s"] = np.array(float(info["step"]) / float(m["frameRate"]))
            arr["veh_h"] = np.array(float(m["totalDrivenTime"]) / 3600.0)
            self.info = {"n_sample": int(info["n_sample"]), "n_pair_frames": info["n_pair_frames"]}
            self._arrays = arr
        return self._arrays

    def measure(self, name: str, params: dict[str, float], key: str) -> FloatArray:
        """Values of a measure (cached per measure and parameter label)."""
        if (name, key) not in self._values:
            self._values[(name, key)] = compute(name, self.arrays(), params)
        return self._values[(name, key)]


def compute(name: str, a: dict[str, FloatArray], p: dict[str, float]) -> FloatArray:
    """One measure of ``trajflow.ssm1d`` on the sample columns."""
    g, vl, vf, al, af = a["gap"], a["v_l"], a["v_f"], a["a_l"], a["a_f"]
    funcs = {
        "ttc1": lambda: ssm1d.ttc_poly(g, vl, vf),
        "ttc2": lambda: ssm1d.ttc_poly(g, vl, vf, al, af),
        "ttcd": lambda: ssm1d.ttcd(g, vl, vf, p["dec_l"]),
        "drac": lambda: ssm1d.drac(g, vl, vf),
        "mdrac": lambda: ssm1d.mdrac(g, vl, vf, p["reaction"]),
        "psd": lambda: ssm1d.psd(g, vf, p["dec_f"]),
        "mpsd": lambda: ssm1d.mpsd(g, vf, p["dec_f"], p["reaction"]),
    }
    if name not in funcs:
        raise ValueError(f"unknown measure {name!r}")
    return np.asarray(funcs[name](), dtype=float)


def critical(values: FloatArray, threshold: float, below: bool) -> NDArray[np.bool_]:
    """Critical mask; NaN (undefined) is not critical."""
    ok = np.isfinite(values)
    out = np.zeros(values.shape, dtype=bool)
    out[ok] = values[ok] < threshold if below else values[ok] > threshold
    return out


def outcomes(a: dict[str, FloatArray], crit: NDArray[np.bool_]) -> dict[str, float]:
    """The three aggregations of one critical mask."""
    n = crit.size
    if n == 0:
        raise UndefinedOutcome("no sampled pair-frame")
    veh_h = float(a["veh_h"])
    if veh_h <= 0:
        raise UndefinedOutcome("no exposure")
    pairs = {(f, ld) for f, ld in zip(a["follower"][crit].tolist(), a["leader"][crit].tolist(),
                                      strict=True)}
    k = int(crit.sum())
    return {"share": k / n, "events_per_veh_h": len(pairs) / veh_h,
            "tet_s_per_veh_h": k * float(a["step_s"]) / veh_h}


def evaluate(spec: Spec, rec: Recording) -> dict[str, float]:
    """Outcomes of one specification on one recording."""
    ind = spec["indicator"]
    a = rec.arrays()
    vals = rec.measure(ind["measure"], spec["params"], spec.labels["params"])
    thr = float(spec["threshold"][ind["kind"]])
    return outcomes(a, critical(vals, thr, below=ind["critical"] == "below"))


def units(home: Path | None = None, samples: Path | None = None
          ) -> tuple[dict[str, Recording], dict[str, dict[str, str]]]:
    """Recordings with a cached sample, and their info columns (site, dataset, family)."""
    data = (home or data_home()) / "highD-dataset-v1.0" / "data"
    sdir = samples or SAMPLES
    out: dict[str, Recording] = {}
    info: dict[str, dict[str, str]] = {}
    for s in sorted(sdir.glob("[0-9][0-9].npz")):
        rid = s.stem
        meta = data / f"{rid}_recordingMeta.csv"
        if not meta.exists():
            continue
        rec = Recording(s, meta)
        out[f"highD-{rid}"] = rec
        info[f"highD-{rid}"] = {"site": f"highD-L{rec.meta()['locationId']}", "dataset": "highD",
                                "family": "freeway"}
    return out, info
