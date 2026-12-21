"""Macroscopic analysis of the NGSIM freeway periods (public data).

Edie FD points per lane, the ASM speed field, and the congestion wave speed by three
independent routes.

    python macro.py period <k>   # one of common.NGSIM_FREEWAY (0-5): results/macro/<id>.json
    python macro.py fd           # pooled FD fits, quantile curves, bootstrap: results/macro_fd.json

Routes to the wave speed (Treiber and Kesting 2025, ch. 9 and sec. 6.2; Daganzo 1997, ch. 4;
Newell 2002): cross-correlation of the ASM field, Newell's shifts of congested follower-leader
episodes (harmonic mean of delta / tau), and the congested branch of the triangular FD.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from common import NGSIM_FREEWAY, data_home, load, save, tag

from trajflow import catalog
from trajflow.behavior.lane_change import LaneTopology
from trajflow.context import RoadCoordinates
from trajflow.flow import (
    FDPoints,
    SpeedObservations,
    adaptive_smoothing,
    bootstrap_fd,
    edie_grid,
    fit_fd,
    newell_shifts,
    oscillations,
    stochastic_fd,
    wave_speed,
)
from trajflow.following import following_pairs

MAIN_LANES = (1, 2, 3, 4, 5)
CELL_T, N_SECTIONS = 30.0, 4  # FD cells: 30 s x (section / 4) per lane
ASM = {"dt": 4.0, "ds": 10.0, "sigma": 30.0, "tau": 5.0}  # field grid and kernel widths
CONGESTED = 15.0  # m/s: Newell shifts only on episodes whose follower stays below this speed
FD_MODELS = ("greenshields", "greenberg", "underwood", "northwestern", "pipes_munjal", "newell",
             "triangular", "van_aerde")


def period(k: int) -> dict:
    """All aggregates of one NGSIM period."""
    rid = NGSIM_FREEWAY[k]
    t_start = time.time()
    tr = catalog.recording("NGSIM", rid, data_home()).read(
        extra_columns=("lane_id", "leader_id"), coordinates="local")
    top = LaneTopology.from_ngsim(tr)
    rc = RoadCoordinates.from_axis(top.axis[1], handedness=top.handedness)
    lo, hi = top.section[1]
    sub = tr.select(np.isin(tr.column("lane_id"), MAIN_LANES))
    t0, t1 = float(sub.t.min()) + 60.0, float(sub.t.max()) - 60.0
    s_edges = np.linspace(lo + 30.0, hi - 30.0, N_SECTIONS + 1)
    fd = {"lane": [], "interval": [], "density": [], "flow": [], "speed": []}
    for lane in MAIN_LANES:
        g = edie_grid(sub, np.arange(t0, t1, CELL_T), s_edges, road=rc, lane_column="lane_id",
                      lanes=[lane])
        p = FDPoints.from_grid(g, min_time=10.0)
        fd["lane"] += [lane] * len(p.density)
        fd["interval"] += [f"{tag(rid)}#{int(x)}" for x in p.group]
        fd["density"] += p.density.tolist()
        fd["flow"] += p.flow.tolist()
        fd["speed"] += p.speed.tolist()
    fine = edie_grid(sub, np.arange(t0, t1, 5.0), np.arange(lo, hi, 20.0), road=rc)
    obs = SpeedObservations.from_grid(fine, weight="time")
    tt, ss = np.arange(t0, t1, ASM["dt"]), np.arange(lo, hi, ASM["ds"])
    field = adaptive_smoothing(obs, tt, ss, sigma=ASM["sigma"], tau=ASM["tau"])
    mid = float(ss[len(ss) // 2])
    osc = oscillations(tt, field.series(mid))
    period_s = float(osc.period)
    # documented rule (docs/flow.md): pairs closer than |c| P / 2, with c of the shear estimate
    sh = wave_speed(field, "shear")
    dmax = abs(sh.speed) * period_s / 2 if np.isfinite(period_s) else 200.0
    ws = wave_speed(field, "cross_correlation", max_distance=dmax)
    lengths = {}
    for u, ln in zip(tr.uid.tolist(), np.asarray(tr.length, float).tolist(), strict=True):
        lengths.setdefault(int(u), float(ln))
    pairs = following_pairs(sub, max_step=0.15).longer_than(20.0)
    ns = newell_shifts(pairs, lengths=lengths, max_speed=CONGESTED)
    ok = np.isfinite(ns.wave_speed) & (ns.tau > 0.2) & (ns.tau < 3.9) & (ns.delta > 0)
    return {"recording": rid, "section_m": [lo, hi], "fd": fd,
            "asm": {"t": (tt - t0).tolist(), "s": (ss - lo).tolist(),
                    "speed": np.round(np.asarray(field.speed, float), 3).tolist(), **ASM},
            "wave_asm": {"speed": ws.speed, "correlation": ws.correlation, "n_pairs": ws.n_pairs,
                         "max_distance": dmax, "shear_speed": sh.speed,
                         "shear_correlation": sh.correlation, "period_s": period_s},
            "newell": {"tau": ns.tau[ok].tolist(), "delta": ns.delta[ok].tolist(),
                       "wave_speed": ns.wave_speed[ok].tolist(), "n_used": int(ok.sum()),
                       "n_all": int(ns.tau.size)},
            "seconds": round(time.time() - t_start, 1)}


def pooled_fd() -> dict:
    """FD model comparison, quantile curves and bootstrap on the pooled per-lane points."""
    d = {"density": [], "flow": [], "group": [], "site": []}
    for rid in NGSIM_FREEWAY:
        r = load(f"macro/{tag(rid)}")["fd"]
        d["density"] += r["density"]
        d["flow"] += r["flow"]
        d["group"] += r["interval"]
        d["site"] += [rid.split("/")[0]] * len(r["density"])
    groups = {g: i for i, g in enumerate(dict.fromkeys(d["group"]))}
    pts = FDPoints.from_arrays(np.array(d["density"]), flow=np.array(d["flow"]),
                               group=np.array([groups[g] for g in d["group"]]))
    out: dict = {"n_points": len(pts.density), "n_intervals": len(groups), "models": {}}
    for m in FD_MODELS:
        f = fit_fd(pts, m, target="flow", weights="density_bins", seed=0)
        out["models"][m] = {"params": f.params, **{k: v for k, v in f.describe().items()
                                                    if isinstance(v, int | float)}}
    q = stochastic_fd(pts, "triangular", (0.1, 0.5, 0.9), target="flow", seed=0)
    out["quantiles"] = {str(k): v.params for k, v in q.items()}
    b = bootstrap_fd(pts, "triangular", n_boot=200, seed=0, target="flow",
                     weights="density_bins")
    out["bootstrap_triangular"] = b.describe()
    return out


if __name__ == "__main__":
    if sys.argv[1] == "period":
        k = int(sys.argv[2])
        r = period(k)
        save(f"macro/{tag(NGSIM_FREEWAY[k])}", r)
        print(NGSIM_FREEWAY[k], r["seconds"], r["wave_asm"], r["newell"]["n_used"],
              np.median(r["newell"]["wave_speed"]) if r["newell"]["wave_speed"] else None)
    else:
        r = pooled_fd()
        save("macro_fd", r)
        print({m: v for m, v in r["models"].items()})
