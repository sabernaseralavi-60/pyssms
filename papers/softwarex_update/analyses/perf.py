"""Wall-clock time and peak memory of key operations on this machine (results/performance.json)."""

from __future__ import annotations

import os
import platform
import resource
import time

import numpy as np
from common import NGSIM_FREEWAY, data_home, save


def timed(fn, repeat: int = 3) -> float:
    """Best of ``repeat`` wall-clock times (s)."""
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return float(best)


def main() -> dict:
    """Time the operations of the performance table."""
    from trajflow import catalog
    from trajflow.behavior.car_following import episode_data, get_model
    from trajflow.behavior.lane_change import PRESETS, LaneTopology
    from trajflow.context import RoadCoordinates
    from trajflow.flow import SpeedObservations, adaptive_smoothing, edie_grid
    from trajflow.following import episode_table, following_pairs
    from trajflow.reference import random_encounters
    from trajflow.timetime import indicators

    out: dict = {"machine": {"cpus": os.cpu_count(), "python": platform.python_version(),
                             "system": platform.system(), "machine": platform.machine()}}
    rec = catalog.recording("highD", 1, data_home())
    cols = PRESETS["highD"]["extra_columns"] + ("precedingId",)
    tr = rec.read(extra_columns=cols)
    n = len(tr.t)
    out["read_highd"] = {"rows": n, "s": timed(lambda: rec.read(extra_columns=cols))}
    out["following_pairs"] = {"rows": n, "s": timed(lambda: following_pairs(tr, max_step=0.05))}
    top = LaneTopology.from_highd(tr)
    rc = RoadCoordinates.from_axis(top.axis[2], handedness=top.handedness)
    lo, hi = top.section[2]
    te = np.arange(float(tr.t.min()), float(tr.t.max()), 30.0)
    se = np.linspace(lo, hi, 5)
    out["edie_grid"] = {"rows": n, "cells": int((len(te) - 1) * 4),
                        "s": timed(lambda: edie_grid(tr, te, se, road=rc))}
    e = random_encounters(100_000, "generic", 7)
    out["polygon_indicators"] = {"encounters": 100_000, "s": timed(
        lambda: indicators(e.shape1, e.pos1, e.vel1, e.shape2, e.pos2, e.vel2))}
    tr2 = rec.read(extra_columns=("precedingId",))
    pairs = following_pairs(tr2, max_step=0.05).longer_than(10.0)
    ep = episode_data(pairs, int(episode_table(pairs)["episode"][0]))
    m = get_model("idm")
    out["idm_simulation"] = {"steps": int(ep.x.size),
                             "s": timed(lambda: m.simulate(ep.leader, ep.x0, ep.v0), 10)}
    ng = catalog.recording("NGSIM", NGSIM_FREEWAY[1], data_home()).read(
        extra_columns=("lane_id",), coordinates="local")
    tp = LaneTopology.from_ngsim(ng)
    rn = RoadCoordinates.from_axis(tp.axis[1], handedness=tp.handedness)
    a, b = tp.section[1]
    t = np.arange(float(ng.t.min()) + 60, float(ng.t.max()) - 60, 4.0)
    s = np.arange(a, b, 10.0)

    def asm() -> None:
        g = edie_grid(ng, np.arange(t[0], t[-1], 5.0), np.arange(a, b, 20.0), road=rn)
        adaptive_smoothing(SpeedObservations.from_grid(g, weight="time"), t, s, sigma=30.0,
                           tau=5.0)

    out["asm_field"] = {"rows": int(len(ng.t)), "grid": [int(t.size), int(s.size)],
                        "s": timed(asm, 1)}
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


if __name__ == "__main__":
    r = main()
    save("performance", r)
    print({k: v for k, v in r.items()})
