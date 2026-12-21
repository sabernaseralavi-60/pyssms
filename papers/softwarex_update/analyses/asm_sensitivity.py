"""Sensitivity of the wave speed to the adaptive-smoothing kernel, as a trajflow universe.

    python asm_sensitivity.py <k>      # NGSIM period k (0-5): results/asm_sens/<id>.json
    python asm_sensitivity.py summary  # results/asm_sensitivity.json

Universe: sigma in {15, 30, 60} m x tau in {2.5, 5, 10} s x estimator in {cross-correlation,
shear}; units are the six NGSIM periods (one per process). Each cell reconstructs the speed field
from the same Edie observations (5 s x 20 m) and estimates the wave speed.
"""

from __future__ import annotations

import sys

import numpy as np
from common import NGSIM_FREEWAY, RESULTS, data_home, load, save, tag

from trajflow import catalog
from trajflow.behavior.lane_change import LaneTopology
from trajflow.context import RoadCoordinates
from trajflow.experiments import Dimension, Universe, run
from trajflow.flow import SpeedObservations, adaptive_smoothing, edie_grid, oscillations, wave_speed

UNIVERSE = Universe([Dimension("sigma_m", [15.0, 30.0, 60.0], "spatial kernel width"),
                     Dimension("tau_s", [2.5, 5.0, 10.0], "temporal kernel width"),
                     Dimension("estimator", ["cross_correlation", "shear"],
                               "wave-speed estimator")],
                    name="asm-sensitivity")


class Period:
    """Lazy observations of one period."""

    def __init__(self, rid: str) -> None:  # noqa: D107
        self.rid, self._obs = rid, None

    def obs(self):
        """Speed observations of the period, read once."""
        if self._obs is None:
            tr = catalog.recording("NGSIM", self.rid, data_home()).read(
                extra_columns=("lane_id",), coordinates="local")
            top = LaneTopology.from_ngsim(tr)
            rc = RoadCoordinates.from_axis(top.axis[1], handedness=top.handedness)
            lo, hi = top.section[1]
            sub = tr.select(np.isin(tr.column("lane_id"), (1, 2, 3, 4, 5)))
            t0, t1 = float(sub.t.min()) + 60.0, float(sub.t.max()) - 60.0
            g = edie_grid(sub, np.arange(t0, t1, 5.0), np.arange(lo, hi, 20.0), road=rc)
            self._obs = (SpeedObservations.from_grid(g, weight="time"), np.arange(t0, t1, 4.0),
                         np.arange(lo, hi, 10.0))
        return self._obs


def evaluate(spec, unit: Period) -> dict:
    """Wave speed (km/h) of one kernel and estimator."""
    obs, t, s = unit.obs()
    f = adaptive_smoothing(obs, t, s, sigma=spec["sigma_m"], tau=spec["tau_s"])
    if spec["estimator"] == "shear":
        return {"wave_kmh": wave_speed(f, "shear").speed * 3.6}
    sh = wave_speed(f, "shear").speed
    v = np.asarray(f.series(float(s[len(s) // 2])), float)
    ok = np.isfinite(v)
    p = np.nan
    if ok.sum() > 10:  # small kernels leave gaps; interpolate them for the periodogram only
        p = float(oscillations(t, np.interp(t, t[ok], v[ok])).period)
    dmax = abs(sh) * p / 2 if np.isfinite(p) else 200.0
    return {"wave_kmh": wave_speed(f, "cross_correlation", max_distance=dmax).speed * 3.6}


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        rows = [x for r in NGSIM_FREEWAY for x in load(f"asm_sens/{tag(r)}")["rows"]]
        out = {"universe": UNIVERSE.to_dict(), "fingerprint": UNIVERSE.fingerprint(),
               "rows": rows, "per_period": {}}
        for r in NGSIM_FREEWAY:
            for e in ("cross_correlation", "shear"):
                v = [x["wave_kmh"] for x in rows if x["unit"] == r and x["estimator"] == e]
                out["per_period"][f"{r}|{e}"] = {"min": min(v), "max": max(v),
                                                 "median": float(np.median(v))}
        save("asm_sensitivity", out)
        print({k: (round(v["min"], 1), round(v["max"], 1)) for k, v in out["per_period"].items()})
    else:
        rid = NGSIM_FREEWAY[int(sys.argv[1])]
        res = run(UNIVERSE, {rid: Period(rid)}, evaluate,
                  store=RESULTS / "asm_sens" / f"{tag(rid)}.cells.jsonl")
        save(f"asm_sens/{tag(rid)}", {"rows": res.to_records(), "record": res.record})
        print(rid, "done", flush=True)
