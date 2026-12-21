"""A response variable made with the package and a leakage-checked ML benchmark (highD).

    python ml.py cells <k> <n>   # recordings k, k+n, ...: results/ml_cells/<rec>.json
    python ml.py benchmark       # results/ml.json

Unit: one Edie cell (60 s x half the section x one lane) of a highD recording. Response:
whether at least one follower-leader pair-frame in the cell has TTC1 below 3 s (constant speeds;
trajflow.ssm1d; provider's leader). Predictors describe the traffic state of the cell: Edie
density, flow and speed (Daganzo 1997, ch. 4; Treiber and Kesting 2025, ch. 2), the standard
deviation of follower speeds, the truck share, lane changes into the lane, the lane's rank and
the number of lanes. Aggregates only; descriptive prediction, not a causal or crash model.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from common import RESULTS, data_home, load, save

from trajflow import catalog, ssm1d
from trajflow.behavior.lane_change import PRESETS, LaneTopology, detect_lane_changes
from trajflow.context import RoadCoordinates
from trajflow.flow import edie_grid
from trajflow.following import following_pairs

CELL_T, TTC_CRIT, N_REC = 60.0, 3.0, 60
OUT = RESULTS / "ml_cells"
FEATURES = ("density_veh_km", "flow_veh_h", "speed_kmh", "speed_sd", "truck_share",
            "lane_changes_in", "lane_rank", "n_lanes")


def cells(rec: int) -> dict:
    """Cells of one recording (both directions, every lane)."""
    r = catalog.recording("highD", rec, data_home())
    tr = r.read(extra_columns=PRESETS["highD"]["extra_columns"] + ("precedingId",))
    loc = tr.meta["recording"]["locationId"]
    top = LaneTopology.from_highd(tr)
    ev = detect_lane_changes(tr, **PRESETS["highD"]["detect"])
    pairs = following_pairs(tr, max_step=0.05)
    ttc = ssm1d.ttc_poly(pairs.gap, pairs.v_l, pairs.v_f)
    lane = np.asarray(tr.column("lane_id"))
    truck = np.asarray(tr.kind) == "Truck"
    t0, t1 = float(tr.t.min()) + 30.0, float(tr.t.max()) - 30.0
    t_edges = np.arange(t0, t1 + 1e-9, CELL_T)
    rows: dict[str, list] = {k: [] for k in ("recording", "site", "direction", "lane", "t_index",
                                             "s_index", "critical", "n_pair_frames",
                                             *FEATURES)}
    for d, lanes in top.order.items():
        rc = RoadCoordinates.from_axis(top.axis[d], handedness=top.handedness)
        lo, hi = top.section[d]
        s_edges = np.linspace(lo + 20.0, hi - 20.0, 3)
        sp = rc.project(tr.x[pairs.row_f], tr.y[pairs.row_f])["s"]
        sa = rc.project(tr.x, tr.y)["s"]
        se = rc.project(tr.x[ev.row_after], tr.y[ev.row_after])["s"] if len(ev.uid) else []
        for rank, ln in enumerate(lanes):
            g = edie_grid(tr, t_edges, s_edges, road=rc, lane_column="lane_id", lanes=[ln])
            pm = lane[pairs.row_f] == ln
            ti = np.digitize(pairs.t[pm], t_edges) - 1
            si = np.digitize(sp[pm], s_edges) - 1
            am = lane == ln
            ta, sa_ = np.digitize(tr.t[am], t_edges) - 1, np.digitize(sa[am], s_edges) - 1
            em = np.asarray(ev.to_lane) == ln
            te = np.digitize(np.asarray(ev.t_cross)[em], t_edges) - 1
            sei = np.digitize(np.asarray(se)[em], s_edges) - 1 if len(ev.uid) else np.array([])
            for i in range(len(t_edges) - 1):
                for j in range(len(s_edges) - 1):
                    if not (g.total_time[i, j] > 30.0):
                        continue
                    c = (ti == i) & (si == j)
                    a = (ta == i) & (sa_ == j)
                    vf = pairs.v_f[pm][c]
                    rows["recording"].append(f"highD-{rec:02d}")
                    rows["site"].append(f"highD-L{loc}")
                    rows["direction"].append(int(d))
                    rows["lane"].append(int(ln))
                    rows["t_index"].append(i)
                    rows["s_index"].append(j)
                    rows["n_pair_frames"].append(int(c.sum()))
                    rows["critical"].append(int(np.any(ttc[pm][c] < TTC_CRIT)))
                    rows["density_veh_km"].append(float(g.density[i, j]) * 1000)
                    rows["flow_veh_h"].append(float(g.flow[i, j]) * 3600)
                    rows["speed_kmh"].append(float(g.speed[i, j]) * 3.6)
                    rows["speed_sd"].append(float(np.std(vf)) if vf.size > 1 else 0.0)
                    rows["truck_share"].append(float(truck[am][a].mean()) if a.any() else 0.0)
                    rows["lane_changes_in"].append(int(((te == i) & (sei == j)).sum()))
                    rows["lane_rank"].append(rank)
                    rows["n_lanes"].append(len(lanes))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "cells":
        k, n = int(sys.argv[2]), int(sys.argv[3])
        for rec in range(1 + k, N_REC + 1, n):
            if (OUT / f"{rec:02d}.json").exists():
                continue
            t = time.time()
            c = cells(rec)
            save(f"ml_cells/{rec:02d}", c)
            print(rec, len(c["critical"]), np.mean(c["critical"]), round(time.time() - t, 1),
                  flush=True)


# ------------------------------------------------------------------------- learning
def task():
    """The classification task over all cells (groups: recording and site)."""
    from trajflow.ml import Task

    cols: dict[str, list] = {}
    for rec in range(1, N_REC + 1):
        r = load(f"ml_cells/{rec:02d}")
        for k, v in r.items():
            cols.setdefault(k, []).extend(v)
    a = {k: np.asarray(v) for k, v in cols.items()}
    return Task.from_columns("critical cell", a, target="critical", features=list(FEATURES),
                             groups=["recording", "site"], kind="classification",
                             question="unseen recordings; unseen sites"), a


def space():
    """Hyperparameter space of the gradient-boosting learner (trajflow.optim)."""
    from trajflow.optim import Integer, Real, SearchSpace

    return SearchSpace([Real("learning_rate", 0.01, 0.3, log=True),
                        Integer("max_leaf_nodes", 4, 64), Integer("min_samples_leaf", 5, 200),
                        Real("l2_regularization", 1e-4, 10.0, log=True)])


def learners(tuned_search: str = "optuna-tpe", n_iter: int = 30) -> dict:
    """Learners compared on the same splits."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from trajflow.ml import GroupCV, Tuner

    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                    n_jobs=4, random_state=0),
            "gradient boosting": HistGradientBoostingClassifier(random_state=0),
            "gradient boosting (tuned)": Tuner(HistGradientBoostingClassifier(random_state=0),
                                               space(), inner=GroupCV("recording", 3),
                                               measure="logloss", search=tuned_search,
                                               n_iter=n_iter, seed=0)}


MEASURES = ("auc", "brier", "logloss", "balanced_accuracy")


def bench(which: str) -> dict:
    """Benchmark under one resampling (``recording``: GroupCV 5; ``site``: leave one site out)."""
    from trajflow.ml import GroupCV, LeaveOneGroupOut, benchmark

    tk, a = task()
    rs = GroupCV("recording", 5) if which == "recording" else LeaveOneGroupOut("site")
    res = benchmark(tk, learners(), rs, measures=MEASURES, store_predictions=True)
    return {"aggregate": res.aggregate(corrected=which == "recording"), "rows": res.table(),
            "n_cells": int(len(a["critical"])), "n_critical": int(a["critical"].sum())}


def tune(search: str, seeds=(0, 1, 2), n_iter: int = 40) -> dict:
    """Inner-fold loss against evaluations for one optimizer backend (all cells, GroupCV 3)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from trajflow.ml import GroupCV, Tuner

    tk, _ = task()
    out = []
    for s in seeds:
        t = Tuner(HistGradientBoostingClassifier(random_state=0), space(),
                  inner=GroupCV("recording", 3), measure="logloss", search=search,
                  n_iter=n_iter, seed=s).fit_task(tk)
        tr = np.asarray(t.optimization_.runs[0].trace, float)
        out.append({"seed": s, "best_so_far": np.minimum.accumulate(tr).tolist(),
                    "best_params": t.best_params_, "best_score": t.best_score_})
    return {"search": search, "n_iter": n_iter, "runs": out}


def importance() -> dict:
    """Permutation importance (AUC drop) on held-out recordings, default gradient boosting."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance

    from trajflow.ml import GroupCV

    tk, _ = task()
    sp = GroupCV("recording", 5).instantiate(tk)
    imp = []
    for tr, te in sp:
        m = HistGradientBoostingClassifier(random_state=0).fit(tk.X[tr], tk.y[tr])
        r = permutation_importance(m, tk.X[te], tk.y[te], scoring="roc_auc", n_repeats=10,
                                   random_state=0)
        imp.append(r.importances_mean.tolist())
    return {"features": list(FEATURES), "per_fold": imp,
            "mean": np.mean(imp, axis=0).tolist(), "sd": np.std(imp, axis=0, ddof=1).tolist()}


if __name__ == "__main__" and sys.argv[1] != "cells":
    t0 = time.time()
    if sys.argv[1] == "bench":
        save(f"ml_bench_{sys.argv[2]}", bench(sys.argv[2]))
    elif sys.argv[1] == "tune":
        save(f"ml_tune_{sys.argv[2]}", tune(sys.argv[2]))
    elif sys.argv[1] == "importance":
        save("ml_importance", importance())
    print(sys.argv[1:], round(time.time() - t0, 1))
