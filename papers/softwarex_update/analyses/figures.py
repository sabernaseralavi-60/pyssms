"""Figures of the article, drawn from the aggregates in ../results (python figures.py [n])."""

from __future__ import annotations

import csv
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from common import ARTICLE, NGSIM_FREEWAY, ROOT, load, tag
from figstyle import META, WIDTH, C, apply, finish

FIG = ARTICLE / "figures"
PERIOD_LABEL = ["US-101\n7:50", "US-101\n8:05", "US-101\n8:20", "I-80\n16:00", "I-80\n17:00",
                "I-80\n17:15"]


def _save(fig, name: str) -> None:
    panels = [ax for ax in fig.axes
              if ax.get_title(loc="left") and not getattr(ax, "_no_letter", False)]
    finish(fig, list(zip(panels, "abcdefgh", strict=False)))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    chk = ROOT / "runs_local" / "figcheck"  # git-ignored working copies for the eye check
    chk.mkdir(parents=True, exist_ok=True)
    fig.savefig(chk / f"{name}.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Figure 2: macroscopic
def fig_macro() -> None:
    """Figure 2: speed field, fundamental diagram and wave speeds (NGSIM)."""
    from trajflow.flow import FD_MODELS

    per = [load(f"macro/{tag(r)}") for r in NGSIM_FREEWAY]
    fd = load("macro_fd")
    fig = plt.figure(figsize=(WIDTH, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0], wspace=0.62)
    # (a) speed field
    ax = fig.add_subplot(gs[0])
    p = per[1]
    t, s = np.array(p["asm"]["t"]) / 60, np.array(p["asm"]["s"])
    V = np.array(p["asm"]["speed"], float).T * 3.6
    im = ax.pcolormesh(t, s, V, cmap="viridis", vmin=0, vmax=80, shading="auto",
                       rasterized=True)
    c = p["wave_asm"]["speed"]  # m/s
    t0, s0 = 4.0, s.max() - 40
    tt = np.array([t0, t0 + (s.min() + 40 - s0) / c / 60])
    ax.plot(tt, s0 + c * (tt - t0) * 60, color="white", lw=1.3, ls="--")
    ax.text(tt[1] + 0.3, s.min() + 50, f"\u2212{abs(c) * 3.6:.0f} km/h", color="white",
            fontsize=7, va="bottom")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Position (m)")
    ax.set_title("Waves travel upstream", fontsize=9)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.ax.set_title("km/h", fontsize=7, loc="left", pad=3)
    cb.ax._no_letter = True
    cb.ax.tick_params(labelsize=7)
    # (b) fundamental diagram
    ax = fig.add_subplot(gs[1])
    k = np.concatenate([np.array(load(f"macro/{tag(r)}")["fd"]["density"]) for r in NGSIM_FREEWAY])
    q = np.concatenate([np.array(load(f"macro/{tag(r)}")["fd"]["flow"]) for r in NGSIM_FREEWAY])
    ax.scatter(k * 1000, q * 3600, s=2, color=C["light"], lw=0, rasterized=True, zorder=1)
    kk = np.linspace(0, 0.15, 300)
    tri = FD_MODELS["triangular"]()
    lo, hi = (tri.flow(kk, fd["quantiles"][x]) * 3600 for x in ("0.1", "0.9"))
    ax.fill_between(kk * 1000, lo, hi, color=C["blue"], alpha=0.18, lw=0, zorder=2)
    ax.plot(kk * 1000, tri.flow(kk, fd["quantiles"]["0.5"]) * 3600, color=C["blue"], lw=1.6,
            zorder=4)
    for m, col, ls in (("greenshields", C["orange"], "--"), ("underwood", C["green"], ":")):
        f = FD_MODELS[m]()
        ax.plot(kk * 1000, f.flow(kk, fd["models"][m]["params"]) * 3600, color=col, lw=1.0,
                ls=ls, zorder=3)
    ax.text(72, 2330, "triangular:\nmedian, 10\u201390 %", color=C["blue"], fontsize=7,
            ha="left", va="top")
    ax.text(84, 120, "Greenshields", color="#A86F00", fontsize=7, ha="right")
    ax.text(112, 470, "Underwood", color="#007A5A", fontsize=7, ha="left")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 2600)
    ax.set_xlabel("Density (veh/km/lane)")
    ax.set_ylabel("Flow (veh/h/lane)")
    ax.set_title("Per-lane Edie cells", fontsize=9)
    # (c) wave speed by three routes
    ax = fig.add_subplot(gs[2])
    x = np.arange(len(per))
    b = fd["bootstrap_triangular"]["intervals"]["w"]
    ax.axhspan(-b[1] * 3.6, -b[0] * 3.6, color=C["light"], alpha=0.6, lw=0, zorder=0)
    ax.text(5.4, -b[0] * 3.6 + 0.3, "FD congested branch", fontsize=7, color=META, ha="right",
            va="bottom")
    nw = [np.array(p["newell"]["wave_speed"]) * 3.6 for p in per]
    med = [np.median(w) for w in nw]
    q1 = [np.quantile(w, 0.25) for w in nw]
    q3 = [np.quantile(w, 0.75) for w in nw]
    ax.errorbar(x + 0.18, med, yerr=[np.subtract(med, q1), np.subtract(q3, med)], fmt="D",
                ms=4, color=C["green"], lw=0.7, alpha=0.9, capsize=0,
                label="Newell shifts (median, IQR)")
    sens = load("asm_sensitivity")["per_period"]
    for i, r in enumerate(NGSIM_FREEWAY):
        v = sens[f"{r}|cross_correlation"]
        ax.plot([i - 0.18, i - 0.18], [v["min"], v["max"]], color=C["blue"], lw=2.6, alpha=0.35,
                solid_capstyle="butt", zorder=1)
    ax.plot(x - 0.18, [p["wave_asm"]["speed"] * 3.6 for p in per], "o", ms=4.5,
            color=C["blue"], label="ASM cross-correlation", zorder=3)
    ax.plot(x, [p["wave_asm"]["shear_speed"] * 3.6 for p in per], "s", ms=4, mfc="white",
            color=C["red"], label="ASM shear")
    ax.set_xticks(x, ["1", "2", "3", "1", "2", "3"])
    for xm, name in ((1, "US-101"), (4, "I-80")):
        ax.text(xm, -0.11, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8)
    ax.set_ylim(-26, -8)
    ax.set_ylabel("Wave speed (km/h)")
    ax.set_title("Field and shifts agree", fontsize=9)
    ax.legend(loc="lower left", fontsize=7, handletextpad=0.3, borderaxespad=0.1,
              labelspacing=0.3)
    ax.margins(x=0.06)
    _save(fig, "Figure_2")


# ------------------------------------------------------------------ Figure 3: car following
MODEL_LABEL = {"idm": "IDM", "iidm": "IIDM", "acc": "ACC", "gipps": "Gipps", "ovm": "OVM",
               "fvdm": "FVDM", "newell": "Newell"}


def fig_cf() -> None:
    """Figure 3: calibrated car-following models and string stability."""
    cf = load("cf_summary")
    ms = sorted(cf["models"], key=lambda m: cf["models"][m]["val_rmse_gap"]["median"])
    fig = plt.figure(figsize=(WIDTH, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.42)
    # (a) calibration and validation errors per model
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(ms))
    for off, key, col, lab in ((-0.19, "cal_rmse_gap", C["sky"], "calibration (first 2/3)"),
                               (0.19, "val_rmse_gap", C["blue"], "validation (last 1/3)")):
        data = [cf["models"][m][key]["values"] for m in ms]
        bp = ax.boxplot(data, positions=x + off, widths=0.32, whis=(5, 95), showfliers=False,
                        patch_artist=True, medianprops={"color": "black", "lw": 1.0},
                        boxprops={"lw": 0.6}, whiskerprops={"lw": 0.6}, capprops={"lw": 0})
        for b in bp["boxes"]:
            b.set_facecolor(col)
        ax.plot([], [], "s", color=col, ms=6, label=lab)
    ax.set_xticks(x, [MODEL_LABEL[m] for m in ms], rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_ylabel("Gap RMSE (m)")
    ax.set_ylim(0, 10.5)
    ax.set_title("Drivers differ more than models", fontsize=9)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1)
    # (b) IDM parameters across drivers, by string stability at 8 m/s
    ax = fig.add_subplot(gs[1])
    cells = {}
    from cf import all_cells
    for c in all_cells():
        if c["model"] == "idm":
            cells[c["driver"]] = c
    T = np.array([cells[d]["params"]["T"] for d in sorted(cells)])
    a = np.array([cells[d]["params"]["a"] for d in sorted(cells)])
    st = np.array([bool(cells[d]["stability"]["8.0"]["string_stable"]) for d in sorted(cells)])
    ax.scatter(T[st], a[st], s=16, marker="o", color=C["blue"], lw=0, label="string stable")
    ax.scatter(T[~st], a[~st], s=20, marker="^", color=C["orange"], lw=0,
               label="string unstable")
    ax.set_xlabel("Time gap T (s)")
    ax.set_ylabel("Acceleration a (m/s\u00b2)")
    ax.set_title("IDM drivers at 8 m/s", fontsize=9)
    ax.text(0.12, 4.45, "string stable", color=C["blue"], fontsize=7)
    ax.text(0.12, 3.05, "string unstable", color="#B07800", fontsize=7)
    ax.margins(0.05)
    # (c) share of string-unstable drivers against the equilibrium speed
    ax = fig.add_subplot(gs[2])
    v = np.array(cf["speeds"])
    cols = {"idm": C["blue"], "iidm": C["sky"], "acc": C["purple"], "gipps": C["orange"],
            "ovm": C["green"], "fvdm": C["red"]}
    marks = {"idm": "o", "iidm": "s", "acc": "D", "gipps": "^", "ovm": "v", "fvdm": "P"}
    ends = []
    for m in cols:
        y = [cf["models"][m]["string_unstable_share"][str(sp)][0] for sp in cf["speeds"]]
        ci = load("extras")["cf"]["unstable"]
        lo = [ci[f"{m}|{sp}"]["low"] * 100 for sp in cf["speeds"]]
        hi = [ci[f"{m}|{sp}"]["high"] * 100 for sp in cf["speeds"]]
        if m in ("idm", "gipps"):
            ax.fill_between(v, lo, hi, color=cols[m], alpha=0.12, lw=0)
        ax.plot(v, np.array(y) * 100, marker=marks[m], ms=3.5, color=cols[m], lw=1.0)
        ends.append((y[-1] * 100, m))
    ends.sort()
    last = -99.0
    for yv, m in ends:
        yy = max(yv, last + 4.2)
        ax.text(v[-1] + 0.6, yy, MODEL_LABEL[m], color=cols[m], fontsize=7, va="center")
        last = yy
    ax.set_xlim(v[0] - 1, v[-1] + 5)
    ax.set_ylim(0, 85)
    ax.set_xticks(v)
    ax.set_xlabel("Equilibrium speed (m/s)")
    ax.set_ylabel("Unstable calibrated drivers (%)")
    ax.set_title("About half amplify disturbances", fontsize=9)
    _save(fig, "Figure_3")


# ------------------------------------------------------------------ Figure 4: optimizers
OPT_LABEL = {"random": "random", "nelder-mead": "Nelder-Mead", "powell": "Powell",
             "l-bfgs-b": "L-BFGS-B", "differential-evolution": "DE (SciPy)", "cma-es": "CMA-ES",
             "pymoo-ga": "GA (pymoo)", "pymoo-pso": "PSO (pymoo)", "optuna-tpe": "TPE (Optuna)",
             "nevergrad": "NGOpt (Nevergrad)", "mealpy": "mealpy"}
FOCAL = {"nevergrad": C["blue"], "cma-es": C["orange"], "pymoo-pso": C["green"],
         "differential-evolution": C["purple"], "random": C["black"]}


def fig_opt() -> None:
    """Figure 4: fair benchmark of optimizers on calibration problems."""
    o = load("opt_summary")
    labels = o["labels"]
    fig = plt.figure(figsize=(WIDTH, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.75)
    ev = np.arange(1, o["budget"] + 1)
    # (a) convergence
    ax = fig.add_subplot(gs[0])
    floor = 1e-4
    for k in labels:
        y = np.maximum(np.array(o["curves"][k]["median"]), floor)
        if k in FOCAL:
            ax.plot(ev, y, color=FOCAL[k], lw=1.4, zorder=3)
        else:
            ax.plot(ev, y, color=C["light"], lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Excess gap RMSE (relative)")
    ax.set_title("Median of 120 runs", fontsize=9)
    # (b) data profile
    ax = fig.add_subplot(gs[1])
    kap = np.array(o["kappas"])
    dp = np.array(o["data_profile"])
    for j, k in enumerate(labels):
        if k in FOCAL:
            ax.plot(kap, dp[:, j] * 100, color=FOCAL[k], lw=1.4, zorder=3)
        else:
            ax.plot(kap, dp[:, j] * 100, color=C["light"], lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Budget (simplex gradients)")
    ax.set_ylabel("Instances solved (%)")
    ax.set_title(f"Data profile (\u03c4 = {o['tau']:g})", fontsize=9)
    for k in FOCAL:
        ax.plot([], [], color=FOCAL[k], lw=1.4, label=OPT_LABEL[k])
    ax.plot([], [], color=C["light"], lw=0.8, label="six others")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.4, handletextpad=0.4,
              labelspacing=0.25, borderaxespad=0.0)
    # (c) average ranks on three problem sets
    ax = fig.add_subplot(gs[2])
    sy = load("opt_synth_summary")
    rb = sy["real_blocked"]
    sets = [("IDM, real", np.array(rb["idm"]["average_ranks"]), "o", C["blue"], "full"),
            ("Gipps, real", np.array(rb["gipps"]["average_ranks"]), "^", C["orange"], "full"),
            ("IDM, known optimum", np.array(sy["average_ranks"]), "s", "black", "none")]
    order = np.argsort(np.mean([x[1] for x in sets], axis=0))[::-1]
    for i, j in enumerate(order):
        vals = [x[1][j] for x in sets]
        ax.plot([min(vals), max(vals)], [i, i], color=C["light"], lw=0.9, zorder=1)
    for lab_, r_, mk, col, fill in sets:
        ax.plot(r_[order], np.arange(len(order)), mk, ms=4.5, color=col, mfc=col
                if fill == "full" else "white", label=lab_, zorder=3, lw=0)
    ax.set_yticks(range(len(order)), [OPT_LABEL[labels[j]] for j in order])
    ax.set_ylim(-0.6, len(order) + 2.6)
    ax.spines["left"].set_bounds(-0.6, len(order) - 0.4)
    ax.set_xlim(0.5, 11.5)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("Average rank (1 = best)")
    ax.set_title("Ranks depend on the problem", fontsize=9)
    ax.legend(loc="upper right", fontsize=7, handletextpad=0.2, borderaxespad=0.0,
              labelspacing=0.25)
    _save(fig, "Figure_4")


# ------------------------------------------------------------------ Figure 5: machine learning
LEARNERS = ("logistic", "random forest", "gradient boosting", "gradient boosting (tuned)")
L_LABEL = {"logistic": "logistic", "random forest": "random forest",
           "gradient boosting": "boosting", "gradient boosting (tuned)": "boosting, tuned"}
FEAT_LABEL = {"density_veh_km": "density", "flow_veh_h": "flow", "speed_kmh": "speed",
              "speed_sd": "speed SD", "truck_share": "truck share",
              "lane_changes_in": "lane changes in", "lane_rank": "lane rank",
              "n_lanes": "number of lanes"}


def fig_ml() -> None:
    """Figure 5: temporal prediction of critical cells from the traffic state (highD)."""
    fig = plt.figure(figsize=(WIDTH, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.6)
    names = ["persistence", "logistic", "random forest", "gradient boosting",
             "gradient boosting (tuned)"]
    nl = {"persistence": "persistence", "logistic": "logistic", "random forest": "random forest",
          "gradient boosting": "boosting", "gradient boosting (tuned)": "boosting, tuned"}
    # (a) discrimination one window ahead
    ax = fig.add_subplot(gs[0])
    for off, w, col, mk in ((-0.13, "recording", C["blue"], "o"), (0.13, "site", C["orange"], "s")):
        agg = load(f"mlt_bench_h1_{w}")["aggregate"]
        y = np.arange(len(names))[::-1] + off
        m = [agg[k]["auc"]["mean"] for k in names]
        lo = [agg[k]["auc"]["low"] for k in names]
        hi = [agg[k]["auc"]["high"] for k in names]
        ax.errorbar(m, y, xerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt=mk, ms=4,
                    color=col, lw=0.9, capsize=0)
    top = len(names) - 1
    ax.text(0.555, top + 0.42, "unseen sites", fontsize=7, color="#B07800", ha="left",
            va="center")
    ax.text(0.585, top - 0.42, "unseen recordings", fontsize=7, color=C["blue"], ha="left",
            va="center")
    ax.axvline(0.5, color=C["light"], lw=0.8, zorder=0)
    ax.set_yticks(np.arange(len(names))[::-1], [nl[k] for k in names])
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_xlim(0.45, 0.85)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("AUC, next 60 s (mean, 95 % CI)")
    ax.set_title("The state ranks future risk", fontsize=9)
    # (b) skill against the horizon
    ax = fig.add_subplot(gs[1])
    hz = [1, 2, 3]
    show = {"gradient boosting (tuned)": C["green"], "random forest": C["purple"],
            "persistence": C["black"]}
    for k, col in show.items():
        for w, ls in (("recording", "-"), ("site", "--")):
            v = [load(f"mlt_bench_h{h}_{w}")["aggregate"][k]["bss"]["mean"] * 100 for h in hz]
            ax.plot(hz, v, ls, color=col, marker="o", ms=3, lw=1.1)
    ax.axhline(0, color="black", lw=0.6)
    for k, col in show.items():
        ax.plot([], [], color=col, lw=1.1, label=nl[k])
    ax.plot([], [], "-", color=META, lw=1.0, label="unseen recordings")
    ax.plot([], [], "--", color=META, lw=1.0, label="unseen sites")
    ax.legend(loc="lower left", fontsize=7, handlelength=1.6, labelspacing=0.2,
              borderaxespad=0.0, ncol=1)
    ax.set_xticks(hz, ["0-60", "60-120", "120-180"])
    ax.set_xlabel("Horizon (s ahead)")
    ax.set_ylabel("Brier skill score (%)")
    ax.set_ylim(-7, 7)
    ax.set_title("Skill is small, flat in horizon", fontsize=9)
    # (c) reliability of out-of-fold probabilities
    ax = fig.add_subplot(gs[2])
    cal = load("mlt_calibration")
    cc = {"logistic": (C["blue"], "o"), "gradient boosting": (C["red"], "s"),
          "persistence": (C["black"], "D")}
    ax.plot([0, 0.35], [0, 0.35], color=C["light"], lw=0.9, zorder=0)
    for k, (col, mk) in cc.items():
        ax.plot(cal[k]["pred"], cal[k]["obs"], marker=mk, ms=3.5, color=col, lw=1.0,
                label={"gradient boosting": "boosting (default)"}.get(k, k))
    ax.set_xlim(0, 0.35)
    ax.set_ylim(0, 0.35)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Untuned boosting overconfident", fontsize=9)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.0,
              labelspacing=0.25)
    _save(fig, "Figure_5")


# ------------------------------------------------------------------ Figure 6: multiverse
IND_LABEL = {"ttc1": "TTC1", "ttc2": "TTC2", "ttcd": "TTCD", "drac": "DRAC", "mdrac": "MDRAC",
             "psd": "PSD", "mpsd": "MPSD"}
SITE_COL = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["sky"]]


def fig_multiverse() -> None:
    """Figure 6: the frozen P1-highD multiverse."""
    res = ROOT / "studies" / "p1_highd_ssm1d" / "results"
    rows = list(csv.DictReader((res / "sites" / "results.csv").open(encoding="utf-8")))
    rep = json.loads((res / "report.json").read_text(encoding="utf-8"))
    sites = sorted({r["unit"] for r in rows})
    specs = list(dict.fromkeys(r["spec"] for r in rows))
    lab = {r["spec"]: (r["indicator"], r["params"], r["threshold"]) for r in rows}
    Y = np.full((len(specs), len(sites)), np.nan)
    for r in rows:
        Y[specs.index(r["spec"]), sites.index(r["unit"])] = float(r["share"])
    med = np.nanmedian(Y, axis=1)
    order = np.argsort(med)
    floor = 1e-6
    fig = plt.figure(figsize=(WIDTH, 4.7))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.0], wspace=0.5)
    gl = outer[0].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.06)
    gr = outer[1].subgridspec(2, 1, height_ratios=[0.8, 1.0], hspace=0.95)
    ax = fig.add_subplot(gl[0])
    x = np.arange(len(specs))
    Ys = np.maximum(Y[order], floor)
    ax.vlines(x, Ys.min(axis=1), Ys.max(axis=1), color=C["light"], lw=2.4, zorder=1)
    for j in range(len(sites)):
        ax.plot(x, Ys[:, j], ".", ms=2.2, color=C["grey"], zorder=2)
    ax.plot(x, np.maximum(med[order], floor), "_", ms=6, mew=1.5, color=C["blue"], zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(floor / 2, 2)
    ax.set_xlim(-1, len(specs))
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Critical share of pair-frames")
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1], ["0", "10$^{-4}$", "10$^{-2}$", "1"])
    ax.set_title("Critical share: six sites per specification (dots, range, median)",
                 fontsize=9)
    # dashboard of choices
    axd = fig.add_subplot(gl[1], sharex=ax)
    rows_lab = ([("indicator", k) for k in IND_LABEL] + [("params", "p1"), ("params", "p2")]
                + [("threshold", f"L{i}") for i in range(1, 5)])
    names = ([IND_LABEL[k] for k in IND_LABEL] + ["1.0 s, 6 m/s\u00b2", "1.5 s, 4 m/s\u00b2"]
             + ["L1 lenient", "L2", "L3", "L4 strict"])
    for i, (dim, opt) in enumerate(rows_lab):
        yy = len(rows_lab) - 1 - i
        for xx, sid in enumerate(np.array(specs)[order]):
            ind, prm, thr = lab[sid]
            if {"indicator": ind, "params": prm, "threshold": thr}[dim] == opt:
                axd.plot(xx, yy, "s", ms=2.6, color="black")
        if i in (6, 8):
            axd.axhline(yy - 0.5, color=C["light"], lw=0.6)
    axd.set_yticks(range(len(rows_lab))[::-1], names)
    axd.tick_params(axis="y", labelsize=7, length=0)
    axd.tick_params(axis="x", length=0, labelbottom=False)
    axd.spines["bottom"].set_visible(False)
    axd.spines["left"].set_visible(False)
    axd.set_xlabel("44 specifications, ordered by median share")
    axd.set_ylim(-0.7, len(rows_lab) - 0.3)
    for yy_, t_ in ((11.5, "indicator"), (5.0, "story"), (1.5, "threshold")):
        axd.text(len(specs) + 0.6, yy_, t_, rotation=90, va="center", fontsize=7, color=META)
    # (b) variance shares
    ax = fig.add_subplot(gr[0])
    vd = rep["outcomes"]["share"]["variance_decomposition"]
    terms, sh = vd["terms"], np.array(vd["share"])
    top = np.argsort(sh)[::-1][:4]
    nice = {"indicator": "indicator", "threshold": "threshold", "unit": "site",
            "indicator:threshold": "indicator \u00d7\nthreshold",
            "indicator:unit": "indicator \u00d7\nsite",
            "indicator:params": "indicator \u00d7\nstory",
            "params": "story"}
    yy = np.arange(len(top))[::-1]
    ax.barh(yy, sh[top] * 100, color=C["blue"], height=0.6)
    for y_, v_ in zip(yy, sh[top] * 100, strict=True):
        ax.text(v_ + 2, y_, f"{v_:.1f}" if v_ < 10 else f"{v_:.0f}", va="center", fontsize=7,
                color=META)
    ax.set_yticks(yy, [nice.get(terms[i], terms[i]) for i in top])
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Variance of log share (%)")
    ax.set_title("The indicator dominates", fontsize=9)
    # (c) ranks of the sites over specifications
    ax = fig.add_subplot(gr[1])
    ok = np.isfinite(Y).all(axis=1)
    R = np.argsort(np.argsort(-Y[ok], axis=1), axis=1) + 1  # 1 = most critical
    left = np.zeros(len(sites))
    shades = ["#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#E0E0E0", "#F7F7F7"]
    for rk in range(1, len(sites) + 1):
        share = (R == rk).mean(axis=0) * 100
        ax.barh(np.arange(len(sites))[::-1], share, left=left, color=shades[rk - 1],
                height=0.65, edgecolor="#9E9E9E", lw=0.3,
                label=str(rk))
        left += share
    ax.set_yticks(np.arange(len(sites))[::-1], [s.replace("highD-", "site ") for s in sites])
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Specifications (%)")
    w = rep["outcomes"]["share"]["ranking_stability"]["kendall_w"]
    ax.set_title(f"Site ranks shift (W = {w:.2f})", fontsize=9, pad=30)
    lg = ax.legend(title="rank (1 = most critical)", ncol=6, loc="lower left",
                   bbox_to_anchor=(-0.02, 1.0), fontsize=7, title_fontsize=7, handlelength=0.8,
                   columnspacing=0.6, handletextpad=0.25, borderaxespad=0.15)
    lg._legend_box.align = "left"
    _save(fig, "Figure_6")


# ------------------------------------------------------------------ Figure 1: overview
def registry_counts() -> dict:
    """Entries per registry kind (the package's own registries)."""
    import trajflow.behavior.car_following  # noqa: F401
    import trajflow.behavior.gap_acceptance  # noqa: F401
    import trajflow.behavior.lane_change  # noqa: F401
    import trajflow.energy  # noqa: F401
    import trajflow.experiments  # noqa: F401
    import trajflow.flow  # noqa: F401
    import trajflow.ml  # noqa: F401
    import trajflow.optim  # noqa: F401
    from trajflow.registry import registries

    return {k: len(v["entries"]) for k, v in registries().items()}


def fig_overview() -> None:
    """Figure 1: the parts of the package and the theory behind them."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    n = registry_counts()
    cols = [
        ("Read and check", C["grey"], [
            ("catalog", "highD, inD, rounD, exiD,\nuniD, NGSIM readers"),
            ("quality", "consistency reports"),
            ("preprocessing", "Savitzky-Golay, sEMA"),
            ("maps", "Lanelet2, UTM, repair")],
         "T&K 3; Daganzo 1"),
        ("Measure", C["blue"], [
            ("flow", f"detectors, Edie, counts,\n{n['fundamental diagram']} FD models, quantiles"),
            ("headways", f"{n['distribution']} distributions, GOF"),
            ("waves", f"ASM, {n['wave-speed estimator']} wave-speed est.,\ncapacity, hysteresis"),
            ("safety", "2-D TTC polygon,\n10 car-following SSMs")],
         "T&K 2, 5, 6, 9; Daganzo 2, 4, 6;\nHoogendoorn 2-6; Ni 2-3, 26"),
        ("Model", C["green"], [
            ("car following", f"{n['car-following model']} models, stability"),
            ("simulation", f"{n['car-following scenario']} scenarios, human driver"),
            ("lane change", f"MOBIL, {n['choice model']} choice models"),
            ("gap acceptance", f"{n['gap estimator']} estimators"),
            ("energy", f"{n['energy model']} fuel and EV models")],
         "T&K 11-13, 15, 16, 23;\nHoogendoorn 11, 12"),
        ("Estimate", C["orange"], [
            ("fitting", "global, local, platoon,\nlikelihood, identifiability"),
            ("optim", f"{n['optimizer']} optimizers, profiles"),
            ("ml", f"{n['resampling']} grouped resamplings,\n{n['measure']} measures, tuning")],
         "T&K 17; Dolan-Mor\u00e9;\nMor\u00e9-Wild"),
        ("Report", C["purple"], [
            ("experiments", "frozen universes,\nseeds, resumable runs"),
            ("estimands", "spread, ranks, variance,\nspecification curves"),
            ("article", "facts \u2192 manuscript")],
         "Steegen 2016;\nSimonsohn 2020"),
    ]
    fig = plt.figure(figsize=(WIDTH, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    w, gap, x0 = 18.0, 2.3, 0.5
    for i, (head, col, mods, theory) in enumerate(cols):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 7.2), w, 31.2, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="white", ec=col, lw=0.9))
        ax.add_patch(FancyBboxPatch((x, 34.6), w, 3.8, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=col, ec=col, lw=0.9))
        ax.text(x + 0.9, 36.5, f"{i + 1}  {head}", color="white", fontsize=9,
                fontweight="bold", va="center")
        y = 33.0
        for name, desc in mods:
            ax.text(x + 0.9, y, name, fontsize=8, fontweight="bold", va="top")
            ax.text(x + 0.9, y - 2.0, desc, fontsize=7, va="top", color="#333333",
                    linespacing=1.15)
            y -= 2.0 + 1.7 * (desc.count("\n") + 1) + 1.4
        ax.text(x + 0.9, 6.3, theory, fontsize=7, va="top", color=META, linespacing=1.15)
        if i < len(cols) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.15, 36.5), (x + w + gap - 0.15, 36.5),
                                         arrowstyle="-|>", mutation_scale=8, color="#4D4D4D",
                                         lw=0.9))
    ax.text(x0, 1.0, f"{sum(n.values())} registered methods in {len(n)} registries; new "
            "methods plug in through entry points, checked by conformance tests",
            fontsize=7, color=META, va="bottom")
    _save_plain(fig, "Figure_1")


def _save_plain(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches=None)
    chk = ROOT / "runs_local" / "figcheck"
    chk.mkdir(parents=True, exist_ok=True)
    fig.savefig(chk / f"{name}.png", dpi=200, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    apply()
    which = sys.argv[1:] or ["2", "3", "4", "5", "6", "1"]
    funcs = {"1": fig_overview, "2": fig_macro, "3": fig_cf, "4": fig_opt, "5": fig_ml,
             "6": fig_multiverse}
    for w in which:
        if w in funcs:
            funcs[w]()
            print("figure", w)
