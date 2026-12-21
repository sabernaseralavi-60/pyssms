"""Robustness checks asked for in review.

Driver/model variance, bootstrap intervals, zero handling in the multiverse, the eight FD
models, and the two-dimensional core on LevelX data.

    python extras.py     # results/extras.json
"""

from __future__ import annotations

import json

import numpy as np
from cf import all_cells
from common import NGSIM_FREEWAY, ROOT, load, save, tag

RNG = np.random.default_rng(20261221)


def cf_extra() -> dict:
    """Two-way decomposition of log validation RMSE and bootstrap intervals of instability."""
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    c = pd.DataFrame([{"model": x["model"], "driver": x["driver"],
                       "val": np.log(x["val_rmse_gap"]), "cal": np.log(x["cal_rmse_gap"])}
                      for x in all_cells()])
    out = {}
    for y in ("val", "cal"):
        fit = ols(f"{y} ~ C(model) + C(driver)", data=c).fit()
        a = sm.stats.anova_lm(fit, typ=2)
        tot = float(((c[y] - c[y].mean()) ** 2).sum())
        out[f"anova_{y}"] = {"driver": float(a.loc["C(driver)", "sum_sq"] / tot),
                             "model": float(a.loc["C(model)", "sum_sq"] / tot),
                             "residual": float(a.loc["Residual", "sum_sq"] / tot),
                             "p_model": float(a.loc["C(model)", "PR(>F)"]),
                             "p_driver": float(a.loc["C(driver)", "PR(>F)"])}
    st = {}
    for m in ("idm", "iidm", "acc", "gipps", "ovm", "fvdm"):
        cs = sorted((x for x in all_cells() if x["model"] == m), key=lambda x: x["driver"])
        for v in ("4.0", "8.0", "12.0", "16.0"):
            u = np.array([not x["stability"][v]["string_stable"] for x in cs
                          if x["stability"].get(v)], float)
            b = [RNG.choice(u, u.size).mean() for _ in range(2000)]
            st[f"{m}|{v}"] = {"share": float(u.mean()), "low": float(np.quantile(b, 0.025)),
                              "high": float(np.quantile(b, 0.975)), "n": int(u.size)}
    out["unstable"] = st
    return out


def newell_ci() -> dict:
    """Bootstrap 95 % interval of the median Newell wave speed per period (km/h)."""
    out = {}
    for r in NGSIM_FREEWAY:
        w = np.array(load(f"macro/{tag(r)}")["newell"]["wave_speed"]) * 3.6
        b = [np.median(RNG.choice(w, w.size)) for _ in range(2000)]
        out[r] = {"median": float(np.median(w)), "low": float(np.quantile(b, 0.025)),
                  "high": float(np.quantile(b, 0.975))}
    return out


def multiverse_zeros() -> dict:
    """Variance shares with the 18 zero site-values replaced by half the smallest positive."""
    from trajflow.experiments import load_result, variance_decomposition

    res = load_result(ROOT / "studies" / "p1_highd_ssm1d" / "results" / "sites")
    out = {}
    for label, fill in (("dropped", None), ("half_min", 0.5), ("min", 1.0)):
        y = res.values["share"].copy()
        if fill is not None:
            y[y == 0] = fill * y[y > 0].min()
        r2 = load_result(ROOT / "studies" / "p1_highd_ssm1d" / "results" / "sites")
        r2.values["share"] = y
        vd = variance_decomposition(r2, "share", "log", unit="unit")
        out[label] = dict(zip(vd.terms, [float(x) for x in vd.share], strict=True))
        out[label]["n"] = int(vd.n)
    return out


def two_d() -> dict:
    """Interacting pairs by level of the time-time polygon, per LevelX data set (docs/diamond_*)."""
    out = {}
    for ds in ("inD", "rounD", "uniD", "exiD", "highD"):
        d = json.loads((ROOT / "docs" / f"diamond_{ds}.json").read_text(encoding="utf-8"))
        tot: dict[str, float] = {}
        for k, v in d.items():
            if not isinstance(v, dict) or "levels" not in v:
                continue
            kind = k.split("/")[1]
            for lev, row in zip(v["levels"], v["counts"], strict=True):
                tot[f"{kind}|{lev}"] = tot.get(f"{kind}|{lev}", 0) + sum(row)
        for kind in ("motor-motor", "motor-VRU"):
            g = {k.split("|")[1]: n for k, n in tot.items() if k.startswith(kind)}
            if not g:
                continue
            a = sum(n for k, n in g.items() if k.startswith("A"))
            b = sum(n for k, n in g.items() if k.startswith("B"))
            out[f"{ds}|{kind}"] = {
                "recordings": len(d["recordings"]) if isinstance(d["recordings"], list)
                else d["recordings"], "pairs": int(sum(g.values())), "A": int(a), "B": int(b),
                "share_B_of_overlap": b / (a + b) if a + b else float("nan"),
                "ttc_lt_1_5": int(g.get("A: TTC 0-1.5 s", 0)),
                "tadv_lt_1": int(g.get("B: TAdv 0-0.5 s", 0) + g.get("B: TAdv 0.5-1 s", 0))}
    return out


if __name__ == "__main__":
    r = {"cf": cf_extra(), "newell_ci": newell_ci(), "multiverse_zeros": multiverse_zeros(),
         "two_d": two_d()}
    save("extras", r)
    print(json.dumps({k: r["cf"][k] for k in ("anova_val", "anova_cal")}, indent=0)[:600])
    print({k: {t: round(v, 3) for t, v in x.items() if t in ("indicator", "threshold", "unit")}
           for k, x in r["multiverse_zeros"].items()})
    print({k: (v["pairs"], v["A"], v["B"], round(v["share_B_of_overlap"], 2), v["ttc_lt_1_5"],
               v["tadv_lt_1"]) for k, v in r["two_d"].items()})
