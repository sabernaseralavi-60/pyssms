"""Temporal prediction of critical cells (highD): the traffic state now, critical encounters later.

    python ml_temporal.py bench <horizon> <recording|site>   # results/mlt_bench_h<h>_<w>.json
    python ml_temporal.py calibration                        # results/mlt_calibration.json

Predictors come from one 60-s Edie cell of a lane and section; the response is whether the same
lane and section has a pair-frame with TTC1 < 3 s in the window ``horizon`` cells later (1: the
next 60 s; 2: 60-120 s ahead; 3: 120-180 s ahead). Windows do not overlap. Recordings are
whole groups in every split (grouped five-fold or leave one site out), so no training window
shares time with a test window. Besides the prevalence baseline, a persistence learner uses only
whether the current window is critical. Two measures are given to trajflow as ``Measure`` objects
(no change of the package): average precision and the binary Brier score.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from common import load, save
from ml import FEATURES, N_REC, space

from trajflow.ml import GroupCV, LeaveOneGroupOut, Task, Tuner, benchmark
from trajflow.ml.measures import Measure


def _p1(p, classes):
    return np.asarray(p)[:, list(classes).index(1)]


def _ap(y, p, classes) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(np.asarray(y) == 1, _p1(p, classes)))


def _brier(y, p, classes) -> float:
    return float(np.mean((_p1(p, classes) - (np.asarray(y) == 1)) ** 2))


AP = Measure("average_precision", "classification", False, True, "-", _ap)
BRIER = Measure("brier_binary", "classification", True, True, "-", _brier)
MEASURES = ("auc", AP, BRIER, "logloss")


def lagged(horizon: int) -> dict[str, np.ndarray]:
    """Rows: predictors of cell (lane, section, t) and the response of (lane, section, t + h)."""
    out: dict[str, list] = {}
    for rec in range(1, N_REC + 1):
        r = {k: np.asarray(v) for k, v in load(f"ml_cells/{rec:02d}").items()}
        key = [f"{d}|{ln}|{s}" for d, ln, s in zip(r["direction"], r["lane"], r["s_index"],
                                                     strict=True)]
        idx = {(k, int(t)): i for i, (k, t) in enumerate(zip(key, r["t_index"], strict=True))}
        for i, (k, t) in enumerate(zip(key, r["t_index"], strict=True)):
            j = idx.get((k, int(t) + horizon))
            if j is None:
                continue
            for f in FEATURES:
                out.setdefault(f, []).append(r[f][i])
            out.setdefault("critical_now", []).append(int(r["critical"][i]))
            out.setdefault("critical", []).append(int(r["critical"][j]))
            out.setdefault("recording", []).append(r["recording"][i])
            out.setdefault("site", []).append(r["site"][i])
    return {k: np.asarray(v) for k, v in out.items()}


def tasks(horizon: int):
    """The full task and the persistence task on the same rows."""
    a = lagged(horizon)
    kw = {"target": "critical", "groups": ["recording", "site"], "kind": "classification",
          "question": f"critical in {horizon} window(s) ahead; unseen recordings or sites"}
    full = Task.from_columns(f"h{horizon}", a, features=[*FEATURES, "critical_now"], **kw)
    pers = Task.from_columns(f"h{horizon}", a, features=["critical_now"], **kw)
    return full, pers, a


def learners() -> dict:
    """Learners on the full task (the persistence learner runs on its own task)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                    n_jobs=1, random_state=0),
            "gradient boosting": HistGradientBoostingClassifier(random_state=0),
            "gradient boosting (tuned)": Tuner(HistGradientBoostingClassifier(random_state=0),
                                               space(), inner=GroupCV("recording", 3),
                                               measure="logloss", search="optuna-tpe",
                                               n_iter=30, seed=0)}


def bench(horizon: int, which: str) -> dict:
    """One horizon under one resampling; the BSS is computed per fold against the baseline."""
    from sklearn.linear_model import LogisticRegression

    full, pers, a = tasks(horizon)
    rs = GroupCV("recording", 5) if which == "recording" else LeaveOneGroupOut("site")
    r1 = benchmark(full, learners(), rs, measures=MEASURES)
    rs2 = GroupCV("recording", 5) if which == "recording" else LeaveOneGroupOut("site")
    r2 = benchmark(pers, {"persistence": LogisticRegression()}, rs2, measures=MEASURES,
                   with_baseline=False)
    rows = r1.table() + r2.table()
    base = {row["fold"]: row["brier_binary"] for row in rows if row["learner"] == "baseline"}
    for row in rows:
        row["bss"] = 1.0 - row["brier_binary"] / base[row["fold"]]
    agg: dict[str, dict] = {}
    for lr in dict.fromkeys(row["learner"] for row in rows):
        rr = [row for row in rows if row["learner"] == lr]
        agg[lr] = {}
        for m in ("auc", "average_precision", "brier_binary", "bss", "logloss"):
            v = np.array([row[m] for row in rr], float)
            n = v.size
            se = v.std(ddof=1) / np.sqrt(n)
            if which == "recording":  # Nadeau-Bengio corrected resampled t (test share 1/5)
                se = np.sqrt((1 / n + 0.25) * v.var(ddof=1))
            from scipy import stats

            t = stats.t.ppf(0.975, n - 1)
            agg[lr][m] = {"mean": float(v.mean()), "low": float(v.mean() - t * se),
                          "high": float(v.mean() + t * se), "n": n}
    return {"horizon": horizon, "resampling": which, "n_rows": int(len(a["critical"])),
            "prevalence": float(np.mean(a["critical"])),
            "splits_sha256": {k: v["sha256"] for k, v in r1.splits.items()}, "aggregate": agg}


def calibration() -> dict:
    """Out-of-fold probabilities (grouped five-fold, horizon 1) in ten equal-count bins."""
    from sklearn.base import clone

    full, pers, a = tasks(1)
    sp = GroupCV("recording", 5).instantiate(full)
    out = {}
    lr = learners()
    from sklearn.linear_model import LogisticRegression

    models = {"logistic": (full, lr["logistic"]),
              "gradient boosting": (full, lr["gradient boosting"]),
              "persistence": (pers, LogisticRegression())}
    for name, (tk, est) in models.items():
        p = np.full(len(tk.y), np.nan)
        for tr, te in sp:
            m = clone(est).fit(tk.X[tr], tk.y[tr])
            p[te] = m.predict_proba(tk.X[te])[:, list(m.classes_).index(1)]
        q = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        b = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
        ks = [k for k in range(len(q) - 1) if (b == k).any()]
        out[name] = {"pred": [float(p[b == k].mean()) for k in ks],
                     "obs": [float(tk.y[b == k].mean()) for k in ks],
                     "n": [int((b == k).sum()) for k in ks]}
    return out


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "bench":
        h, w = int(sys.argv[2]), sys.argv[3]
        save(f"mlt_bench_h{h}_{w}", bench(h, w))
    elif sys.argv[1] == "calibration":
        save("mlt_calibration", calibration())
    print(sys.argv[1:], round(time.time() - t0, 1), flush=True)
