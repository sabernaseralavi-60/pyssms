"""Car-following models calibrated driver by driver on congested NGSIM episodes (public data).

    python cf.py select              # drivers: results/cf_drivers.json
    python cf.py run <k> <n>         # drivers k, k+n, ...: appended to results/cf_cells.jsonl
    python cf.py summary             # results/cf.json

Each driver's episode is split in time: the first two thirds calibrate (global approach, gap
RMSE; Punzo and Montanino 2016), the last third validates. Differential evolution with an equal
budget for every model. Linear string stability of every calibrated driver at the equilibrium
speeds below (Treiber and Kesting 2025, ch. 16).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
from common import NGSIM_FREEWAY, RESULTS, data_home, load, save

from trajflow import catalog
from trajflow.behavior.car_following import LeaderInput, episode_data, get_model
from trajflow.behavior.car_following.analysis import has_acceleration, linear_stability
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.fitting import calibrate, evaluate
from trajflow.following import episode_table, following_pairs

MODELS = ("idm", "iidm", "acc", "gipps", "ovm", "fvdm", "newell")
PER_PERIOD, MIN_DURATION, MAX_MEAN_SPEED = 8, 60.0, 15.0
BUDGET, SEED = 1000, 0
SPLIT = 2 / 3
V_LIMIT = 29.0  # m/s (65 mph): desired speeds are not identified in congestion, so held fixed
FIXED = {"idm": {"v0": V_LIMIT, "delta": 4.0}, "iidm": {"v0": V_LIMIT, "delta": 4.0},
         "acc": {"v0": V_LIMIT, "delta": 4.0}, "gipps": {"V": V_LIMIT}, "ovm": {"v0": V_LIMIT},
         "fvdm": {"v0": V_LIMIT}, "newell": {"v_free": V_LIMIT}}
SPEEDS = (4.0, 8.0, 12.0, 16.0)  # m/s, equilibrium speeds for string stability
CELLS_DIR = RESULTS / "cf_cells"  # one JSON-lines file per worker (parallel runs)


def _pairs(rid: str):
    tr = catalog.recording("NGSIM", rid, data_home()).read(
        extra_columns=("lane_id", "leader_id"), coordinates="local")
    sub = tr.select(np.isin(tr.column("lane_id"), (1, 2, 3, 4, 5)))
    return following_pairs(sub, max_step=0.15).longer_than(MIN_DURATION)


def select() -> list[dict]:
    """Seeded sample of congested episodes per period (follower mean speed below the limit)."""
    out = []
    rng = np.random.default_rng(20261220)
    for rid in NGSIM_FREEWAY:
        p = _pairs(rid)
        et = episode_table(p)
        ok = [int(e) for e in et["episode"]
              if np.nanmean(p.v_f[p.episode == e]) < MAX_MEAN_SPEED]
        pick = sorted(rng.choice(ok, size=min(PER_PERIOD, len(ok)), replace=False).tolist())
        out += [{"recording": rid, "episode": e} for e in pick]
    return out


def split(ep: EpisodeData, frac: float) -> tuple[EpisodeData, EpisodeData]:
    """Two episodes of one driver: ``[0, i]`` and ``[i, end]`` (i at ``frac`` of the samples)."""
    i = int(round(frac * (ep.x.size - 1)))

    def part(a: int, b: int) -> EpisodeData:
        ld = LeaderInput(ep.leader.t[a:b], ep.leader.x_rear[a:b], ep.leader.v[a:b])
        return EpisodeData(ep.episode, ep.follower, ld, ep.x[a:b], ep.v[a:b], ep.gap[a:b],
                           ep.a[a:b])

    return part(0, i + 1), part(i, ep.x.size)


def all_cells() -> list[dict]:
    """Every stored cell."""
    out = []
    for f in sorted(CELLS_DIR.glob("*.jsonl")) if CELLS_DIR.exists() else []:
        out += [json.loads(x) for x in f.open(encoding="utf-8") if x.strip()]
    return out


def run(k: int, n: int) -> None:
    """Calibrate every model on drivers k, k + n, ... (skips cells already stored)."""
    drivers = load("cf_drivers")
    CELLS_DIR.mkdir(parents=True, exist_ok=True)
    cells = CELLS_DIR / f"worker_{k}_of_{n}.jsonl"
    done = {(r["driver"], r["model"]) for r in all_cells()}
    cache: dict[str, object] = {}
    for d in range(k, len(drivers), n):
        rid, e = drivers[d]["recording"], drivers[d]["episode"]
        todo = [m for m in MODELS if (d, m) not in done]
        if not todo:
            continue
        if rid not in cache:
            cache = {rid: _pairs(rid)}
        cal, val = split(episode_data(cache[rid], e), SPLIT)
        for m in todo:
            t0 = time.time()
            model = get_model(m)
            res = calibrate(model, [cal], optimizer="differential-evolution", budget=BUDGET,
                            seeds=(SEED,), fixed=FIXED[m],
                            free=[q.name for q in model.params if q.name not in FIXED[m]],
                            data={"recording": rid, "episode": e})
            p = {**FIXED[m], **res.best.best_params}
            out = evaluate(model, [val], p)
            stab = {}
            if has_acceleration(model):
                for v in SPEEDS:
                    try:
                        ls = linear_stability(model, v, p)
                        stab[str(v)] = {"string_stable": bool(ls.string_stable),
                                        "max_gain": float(ls.max_gain)}
                    except ValueError:
                        stab[str(v)] = None
            rec = {"driver": d, "recording": rid, "episode": e, "model": m, "params": p,
                   "cal_rmse_gap": float(res.best.best_value),
                   "val_rmse_gap": float(out["rmse_gap"]),
                   "duration_s": float(cal.leader.t[-1] - cal.leader.t[0] + val.leader.t[-1]
                                       - val.leader.t[0]),
                   "mean_speed": float(np.mean(np.r_[cal.v, val.v])),
                   "stability": stab, "seconds": round(time.time() - t0, 2)}
            with cells.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        print(d, rid, e, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        s = select()
        save("cf_drivers", s)
        print(len(s))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))


def summary() -> dict:
    """Per model: errors, parameters and string-stability shares (medians and quartiles)."""
    cells = all_cells()
    out: dict = {"n_drivers": len({c["driver"] for c in cells}), "budget": BUDGET,
                 "fixed": FIXED, "split": SPLIT, "speeds": list(SPEEDS), "models": {}}
    for m in MODELS:
        cs = sorted((c for c in cells if c["model"] == m), key=lambda c: c["driver"])
        q = {}
        for key in ("cal_rmse_gap", "val_rmse_gap"):
            v = np.array([c[key] for c in cs], float)
            q[key] = {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)),
                      "q75": float(np.quantile(v, 0.75)), "values": v.tolist()}
        free = [k for k in cs[0]["params"] if k not in FIXED[m]]
        q["params"] = {k: {"median": float(np.median([c["params"][k] for c in cs])),
                           "q25": float(np.quantile([c["params"][k] for c in cs], 0.25)),
                           "q75": float(np.quantile([c["params"][k] for c in cs], 0.75)),
                           "values": [c["params"][k] for c in cs]} for k in free}
        st = {}
        for v in SPEEDS:
            ok = [c["stability"].get(str(v)) for c in cs]
            ok = [x for x in ok if x]
            st[str(v)] = (float(np.mean([not x["string_stable"] for x in ok])) if ok else None,
                          len(ok))
        q["string_unstable_share"] = st
        q["n"] = len(cs)
        out["models"][m] = q
    return out


if __name__ == "__main__" and sys.argv[1] == "summary":
    s = summary()
    save("cf_summary", s)
    for m, q in s["models"].items():
        print(m, q["n"], round(q["cal_rmse_gap"]["median"], 2),
              round(q["val_rmse_gap"]["median"], 2),
              {k: round(v[0], 2) if v[0] is not None else None for k, v in
               q["string_unstable_share"].items()})
