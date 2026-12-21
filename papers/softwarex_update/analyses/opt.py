"""Fair benchmark of optimizers on car-following calibration problems (NGSIM drivers).

    python opt.py run <k> <n>   # problems k, k+n, ...: results/opt/<problem>.json
    python opt.py summary       # results/opt.json

Every optimizer gets the same problems, budget, seeds and start points (trajflow.optim). Problems
are the calibration objectives (gap RMSE, global approach) of IDM and Gipps on the calibration
part of the first drivers of cf.py, with the same fixed parameters. Convergence test, performance
and data profiles (Dolan and More 2002; More and Wild 2009) and Friedman ranks.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from cf import FIXED, SPLIT, _pairs, split
from common import RESULTS, load, save

from trajflow.behavior.car_following import episode_data, get_model
from trajflow.fitting import Objective, calibration_problem
from trajflow.optim import (
    average_ranks,
    data_profile,
    evaluations_to_target,
    friedman_test,
    optimize,
    pairwise_wilcoxon,
    performance_profile,
)

OPTIMIZERS = ("random", "nelder-mead", "powell", "l-bfgs-b", "differential-evolution", "cma-es",
              "pymoo-ga", "pymoo-pso", "optuna-tpe", "nevergrad", "mealpy")
MODELS, N_DRIVERS, BUDGET, SEEDS = ("idm", "gipps"), 12, 400, (0, 1, 2, 3, 4)
OUT = RESULTS / "opt"


def problems() -> list[tuple[str, str, int]]:
    """(name, model, driver) of every problem."""
    return [(f"{m}-driver{d:02d}", m, d) for d in range(N_DRIVERS) for m in MODELS]


def run(k: int, n: int) -> None:
    """Every optimizer and seed on problems k, k + n, ..."""
    drivers = load("cf_drivers")
    OUT.mkdir(parents=True, exist_ok=True)
    cache: dict[str, object] = {}
    for name, m, d in problems()[k::n]:
        if (OUT / f"{name}.json").exists():
            continue
        t0 = time.time()
        rid, e = drivers[d]["recording"], drivers[d]["episode"]
        if rid not in cache:
            cache = {rid: _pairs(rid)}
        cal, _ = split(episode_data(cache[rid], e), SPLIT)
        model = get_model(m)
        spec = calibration_problem(model, [cal], Objective(), fixed=FIXED[m], name=name,
                                   free=[q.name for q in model.params if q.name not in FIXED[m]])
        out = {"problem": name, "model": m, "driver": d, "dim": spec.space.dim, "runs": {}}
        for o in OPTIMIZERS:
            r = optimize(spec, optimizer=o, budget=BUDGET, seeds=SEEDS)
            out["runs"][o] = [{"seed": s, "start_value": float(x.start_value),
                               "best_value": float(x.best_value), "n_evals": int(x.n_evals),
                               "trace": np.round(np.minimum.accumulate(
                                   np.where(np.isfinite(x.trace), x.trace, np.inf)), 5).tolist()}
                              for s, x in zip(SEEDS, r.runs, strict=True)]
        out["seconds"] = round(time.time() - t0, 1)
        save(f"opt/{name}", out)
        print(name, out["seconds"], flush=True)


def summary() -> dict:
    """Convergence test, profiles, ranks and median traces."""
    res = [load(f"opt/{name}") for name, _, _ in problems() if (OUT / f"{name}.json").exists()]
    labels = list(OPTIMIZERS)
    t_rows, dims, finals, med_by_problem = [], [], [], []
    tau = 1e-2
    for r in res:
        for i in range(len(SEEDS)):
            runs = [r["runs"][o][i] for o in labels]
            f_low = min(x["best_value"] for x in runs)
            f0 = runs[0]["start_value"]
            t_rows.append([evaluations_to_target(np.array(x["trace"], float), f0, f_low, tau)
                           for x in runs])
            dims.append(r["dim"])
            finals.append([x["best_value"] for x in runs])
        med_by_problem.append([np.median([x["best_value"] for x in r["runs"][o]]) for o in labels])
    t = np.array(t_rows, float)
    alphas = np.r_[1.0, np.geomspace(1.01, 64, 60)]
    kappas = np.geomspace(1, BUDGET / 4, 60)
    mp = np.array(med_by_problem)
    # relative gap to the best value found on the instance, per evaluation (median over instances)
    curves = {}
    for o in labels:
        rows = []
        for r in res:
            best = min(x["best_value"] for oo in labels for x in r["runs"][oo])
            for x in r["runs"][o]:
                tr = np.array(x["trace"], float)
                tr = np.r_[tr, np.full(BUDGET - tr.size, tr[-1])] if tr.size < BUDGET else tr
                rows.append((tr[:BUDGET] - best) / max(best, 1e-9))
        a = np.array(rows)
        curves[o] = {"median": np.median(a, axis=0).tolist(),
                     "q25": np.quantile(a, 0.25, axis=0).tolist(),
                     "q75": np.quantile(a, 0.75, axis=0).tolist()}
    return {"labels": labels, "n_problems": len(res), "n_instances": int(t.shape[0]),
            "budget": BUDGET, "seeds": list(SEEDS), "tau": tau,
            "solved_share": np.mean(np.isfinite(t), axis=0).tolist(),
            "alphas": alphas.tolist(), "performance_profile":
            performance_profile(t, alphas).tolist(), "kappas": kappas.tolist(),
            "data_profile": data_profile(t, dims, kappas).tolist(),
            "average_ranks_problem": average_ranks(mp).tolist(),
            "friedman": friedman_test(mp), "pairwise": pairwise_wilcoxon(mp, labels),
            "median_final_rmse": np.median(np.array(finals), axis=0).tolist(),
            "curves": curves}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        s = summary()
        save("opt_summary", s)
        ranks = np.round(s["average_ranks_problem"], 2)
        print(s["n_problems"], dict(zip(s["labels"], ranks, strict=True)))
