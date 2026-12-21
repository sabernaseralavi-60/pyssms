"""Optimizers on calibration problems with a known answer, with wall-clock times.

    python opt_synth.py run <k> <n>   # problems k, k+n, ...: results/opt_synth/<name>.json
    python opt_synth.py summary       # results/opt_synth_summary.json

Problem d: IDM with the parameters calibrated for driver d (cf.py) is simulated behind driver d's
observed leader (calibration part), without noise, and recalibrated from it. The optimum is
known (gap RMSE 0 at the true parameters), so convergence uses the known optimum and parameter
recovery can be measured. Same budget, seeds and start points as opt.py; each run is timed.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from cf import FIXED, SPLIT, _pairs, all_cells, split
from common import RESULTS, load, save
from opt import BUDGET, OPTIMIZERS, SEEDS

from trajflow.behavior.car_following import LeaderInput, episode_data, get_model
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.fitting import Objective, calibration_problem
from trajflow.optim import (
    average_ranks,
    data_profile,
    evaluations_to_target,
    friedman_test,
    optimize,
)

N, OUT, FREE = 12, RESULTS / "opt_synth", ("T", "s0", "a", "b")


def synthetic(d: int, cache: dict) -> tuple[EpisodeData, dict]:
    """Noise-free IDM follower of driver d's leader, with its true parameters."""
    drv = load("cf_drivers")[d]
    rid = drv["recording"]
    if rid not in cache:
        cache.clear()
        cache[rid] = _pairs(rid)
    cal, _ = split(episode_data(cache[rid], drv["episode"]), SPLIT)
    truth = next(c["params"] for c in all_cells() if c["driver"] == d and c["model"] == "idm")
    sim = get_model("idm").simulate(cal.leader, cal.x0, cal.v0, truth)
    x, v = np.asarray(sim.x, float), np.asarray(sim.v, float)
    gap = cal.leader.x_rear - x
    a = np.gradient(v, cal.leader.t)
    ep = EpisodeData(cal.episode, cal.follower, LeaderInput(cal.leader.t, cal.leader.x_rear,
                                                            cal.leader.v), x, v, gap, a)
    return ep, {k: float(truth[k]) for k in FREE}


def run(k: int, n: int) -> None:
    """All optimizers and seeds on problems k, k + n, ..."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    for d in range(k, N, n):
        name = f"idm-synthetic-driver{d:02d}"
        if (OUT / f"{name}.json").exists():
            continue
        ep, truth = synthetic(d, cache)
        spec = calibration_problem(get_model("idm"), [ep], Objective(), fixed=FIXED["idm"],
                                   free=list(FREE), name=name)
        out = {"problem": name, "driver": d, "truth": truth, "dim": spec.space.dim, "runs": {}}
        for o in OPTIMIZERS:
            rows = []
            for s in SEEDS:
                t0 = time.perf_counter()
                r = optimize(spec, optimizer=o, budget=BUDGET, seeds=(s,)).runs[0]
                dt = time.perf_counter() - t0
                err = {q: abs(r.best_params[q] - truth[q]) / truth[q] for q in FREE}
                rows.append({"seed": s, "start_value": float(r.start_value),
                             "best_value": float(r.best_value), "n_evals": int(r.n_evals),
                             "seconds": dt, "rel_error": err,
                             "trace": np.round(np.minimum.accumulate(np.where(
                                 np.isfinite(r.trace), r.trace, np.inf)), 6).tolist()})
            out["runs"][o] = rows
        save(f"opt_synth/{name}", out)
        print(name, flush=True)


def summary() -> dict:
    """Known-optimum convergence, ranks, recovery error and wall-clock time per optimizer."""
    res = [load(f"opt_synth/idm-synthetic-driver{d:02d}") for d in range(N)]
    lab = list(OPTIMIZERS)
    t, dims, med = [], [], []
    for r in res:
        for i in range(len(SEEDS)):
            runs = [r["runs"][o][i] for o in lab]
            f0 = runs[0]["start_value"]
            t.append([evaluations_to_target(np.array(x["trace"], float), f0, 0.0, 1e-2)
                      for x in runs])
            dims.append(r["dim"])
        med.append([np.median([x["best_value"] for x in r["runs"][o]]) for o in lab])
    t = np.array(t, float)
    mp = np.array(med)
    err = {o: float(np.median([np.median(list(x["rel_error"].values())) for r in res
                               for x in r["runs"][o]])) for o in lab}
    secs = {o: float(np.median([x["seconds"] for r in res for x in r["runs"][o]])) for o in lab}
    kap = np.geomspace(1, BUDGET / (len(FREE) + 1), 60)
    return {"labels": lab, "n_problems": len(res), "solved_share": np.mean(np.isfinite(t),
            axis=0).tolist(), "average_ranks": average_ranks(mp).tolist(),
            "friedman": friedman_test(mp), "median_rel_param_error": err,
            "median_seconds_per_run": secs, "kappas": kap.tolist(),
            "data_profile": data_profile(t, dims, kap).tolist()}


def blocked_real() -> dict:
    """Real problems: ranks with drivers as blocks (both models averaged) and per model."""
    o = load("opt_summary")
    lab = o["labels"]
    from opt import problems
    per = {}
    for name, m, d in problems():
        r = load(f"opt/{name}")
        per[(m, d)] = [np.median([x["best_value"] for x in r["runs"][k]]) for k in lab]
    out = {}
    for m in ("idm", "gipps"):
        v = np.array([per[(m, d)] for d in range(N)])
        out[m] = {"average_ranks": average_ranks(v).tolist(), "friedman": friedman_test(v)}
    rk = np.mean([np.argsort(np.argsort(per[(m, d)])) + 1 for m in ("idm", "gipps")
                  for d in range(N)], axis=0)
    drv = np.array([np.mean([np.argsort(np.argsort(per[(m, d)])) + 1 for m in ("idm", "gipps")],
                            axis=0) for d in range(N)])
    out["drivers_as_blocks"] = {"average_ranks": drv.mean(axis=0).tolist(),
                                "friedman": friedman_test(-drv * 0 + drv)}
    out["labels"] = lab
    out["check_mean_rank"] = rk.tolist()
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        s = summary()
        s["real_blocked"] = blocked_real()
        save("opt_synth_summary", s)
        print(dict(zip(s["labels"], np.round(s["average_ranks"], 1), strict=True)))
        print({k: round(v, 3) for k, v in s["median_rel_param_error"].items()})
        print({k: round(v, 2) for k, v in s["median_seconds_per_run"].items()})
