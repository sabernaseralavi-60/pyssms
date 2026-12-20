"""Draw the README gallery (``docs/figures/readme/gallery.png``) with trajflow itself.

Every panel is computed by the package on synthetic or simulated data (no licensed data):

    python tools/readme_figures.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.simplefilter("ignore")

from trajflow import energy, testing  # noqa: E402
from trajflow.behavior import gap_acceptance as ga  # noqa: E402
from trajflow.behavior.car_following import IDM, simulate_ring  # noqa: E402
from trajflow.behavior.car_following.analysis import stability_diagram  # noqa: E402
from trajflow.flow import fd  # noqa: E402
from trajflow.geometry import rectangle  # noqa: E402
from trajflow.timetime import conflict_polygon, indicators  # noqa: E402

OUT = ROOT / "docs" / "figures" / "readme" / "gallery.png"
FOCAL = "#0B6E99"  # one hue for the package's own result in every panel
GREY = "#8A8A8A"
ALERT = "#C2410C"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "savefig.dpi": 300, "savefig.bbox": "tight", "xtick.direction": "out",
    "ytick.direction": "out",
})


def ring(ax: plt.Axes) -> None:
    r = simulate_ring(IDM, 40, 1000.0, duration=900, perturbation=1.0, seed=1, record_every=10)
    keep = r.t >= 300
    t = r.t[keep] - 300
    for j in range(r.x.shape[1]):
        x = np.mod(r.x[keep, j], r.circumference)
        jump = np.r_[False, np.diff(x) < 0]
        x = x.astype(float)
        x[jump] = np.nan
        ax.scatter(t, x, c=r.v[keep, j], s=0.6, cmap="viridis", vmin=0, vmax=20, lw=0)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 20))
    cb = plt.colorbar(sm, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("speed (m/s)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position on ring (m)")
    ax.set_title("Stop-and-go waves emerge on a ring road")


def fundamental(ax: plt.Axes) -> None:
    p = testing.synthetic_fd_points("triangular", noise=0.25, seed=1, n=300)
    f = fd.fit_fd(p, "triangular")
    k = np.linspace(0, float(p.density.max()), 200)
    ax.scatter(p.density * 1000, p.flow * 3600, s=7, color=GREY, alpha=0.7, lw=0,
               label="synthetic data")
    ax.plot(k * 1000, f.predict(k) * k * 3600 if f.target == "speed" else f.predict(k) * 3600,
            color=FOCAL, lw=2, label="triangular fit")
    ax.set_xlabel("density (veh/km)")
    ax.set_ylabel("flow (veh/h)")
    ax.legend(loc="upper right", handlelength=1.2)
    ax.set_title(f"Fundamental diagram: capacity {f.capacity * 3600:,.0f} veh/h")


def stability(ax: plt.Axes) -> None:
    sd = stability_diagram(IDM, n=200)
    k, q = sd.density * 1000, sd.flow * 3600
    ax.plot(k, q, color=GREY, lw=1.2, label="equilibrium (string stable)")
    unstable = ~np.asarray(sd.string_stable, bool)
    qq = np.where(unstable, q, np.nan)
    ax.plot(k, qq, color=ALERT, lw=2.4, label="string unstable")
    ax.set_xlabel("density (veh/km)")
    ax.set_ylabel("flow (veh/h)")
    ax.legend(loc="lower left", handlelength=1.2)
    ax.set_title("Where small disturbances grow (IDM)")


def safety(ax: plt.Axes) -> None:
    s1 = rectangle(np.array([0.0]), 4.5, 1.8)
    s2 = rectangle(np.array([np.pi / 2]), 4.5, 1.8)
    poly = conflict_polygon(s1, (-20, 0), (10, 0), s2, (0, -30), (0, 10))
    k = indicators(s1, np.array([[-20.0, 0]]), np.array([[10.0, 0]]),
                   s2, np.array([[0.0, -30]]), np.array([[0.0, 10]]))
    pts = np.vstack([poly, poly[:1]])
    ax.fill(pts[:, 0], pts[:, 1], color=FOCAL, alpha=0.25, lw=0)
    ax.plot(pts[:, 0], pts[:, 1], color=FOCAL, lw=1.6, label="conflict polygon K")
    lim = (0, 4.2)
    ax.plot(lim, lim, color=GREY, lw=1, ls="--", label="same arrival time (collision)")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("arrival time, road user 1 (s)")
    ax.set_ylabel("arrival time, road user 2 (s)")
    ax.legend(loc="upper left", handlelength=1.2)
    ax.set_title(f"Exact safety indicators: T2 = {float(k.t2[0]):.2f} s")


def gaps(ax: plt.Axes) -> None:
    obs, _ = testing.synthetic_gaps(seed=2)
    est = ga.MaximumLikelihood().fit(obs)
    d = est.details
    size = np.asarray(obs.size, float)
    acc = np.asarray(obs.accepted, bool)
    bins = np.linspace(0, 12, 37)
    ax.hist(size[~acc], bins=bins, color=GREY, alpha=0.6, label="rejected gaps")
    ax.hist(size[acc], bins=bins, color=FOCAL, alpha=0.7, label="accepted gaps")
    ax2 = ax.twinx()
    from math import erf, sqrt
    x = np.linspace(0.05, 12, 300)
    cdf = 0.5 * (1 + np.vectorize(erf)((np.log(x) - d["mu"]) / (d["sigma"] * sqrt(2))))
    ax2.plot(x, cdf, color="black", lw=1.4)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("share of drivers who accept", fontsize=8)
    ax2.tick_params(labelsize=7)
    ax2.spines["top"].set_visible(False)
    ax.axvline(est.critical_gap, color="black", lw=0.8, ls=":")
    ax.set_xlabel("offered gap (s)")
    ax.set_ylabel("gaps")
    ax.legend(loc="center right", handlelength=1.2)
    ax.set_title(f"Critical gap {est.critical_gap:.1f} s by maximum likelihood")


def energy_panel(ax: plt.Axes) -> None:
    t, v, a = testing.synthetic_drive_cycle(stops=4, length=1200.0)
    bev = energy.energy_profile(energy.energy_model("bev"), t, v, a)
    ax.plot(t, v * 3.6, color=GREY, lw=1.2)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (km/h)")
    ax2 = ax.twinx()
    ax2.plot(t, bev.cumulative / 3.6e6 * 1000, color=FOCAL, lw=2)
    ax2.set_ylabel("battery energy used (Wh)", fontsize=8, color=FOCAL)
    ax2.tick_params(labelsize=7)
    ax2.spines["top"].set_visible(False)
    ax.set_title("Energy of an electric car, with recuperation")


BANNER = ROOT / "docs" / "figures" / "readme" / "banner.svg"


def banner() -> None:
    """Hero image: vehicle trajectories in a time-space plane with a backward-moving jam."""
    w, h = 1280, 300
    dt, c, band = 0.5, -4.5, 70.0
    sx = lambda t: 30 + t * 7.4  # noqa: E731
    sy = lambda x: h - 25 - x * 0.40  # noqa: E731
    lines = []
    for i in range(30):
        t, x, run, v_run = i * 2.4 - 6.0, 0.0, [], None
        while t < 70 and x < 640:
            centre = 330 + c * (t - 10)  # jam head moves upstream at c m/s
            v = 4.0 if abs(x - centre) < band / 2 and 8 < t < 66 else 22.0
            if v != v_run and run:
                run.append((t, x))
                col = "#FB923C" if v_run < 10 else "#5EEAD4"
                pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in run)
                lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                             'stroke-width="2.2" stroke-opacity="0.9" stroke-linecap="round"/>')
                run = []
            if v != v_run:
                v_run = v
            run.append((t, x))
            t += dt
            x += v * dt
        if len(run) > 1:
            col = "#FB923C" if v_run < 10 else "#5EEAD4"
            pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in run)
            lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                         'stroke-width="2.2" stroke-opacity="0.9" stroke-linecap="round"/>')
    font = "'Segoe UI', Helvetica, Arial, sans-serif"
    chips = ["Safety", "Traffic flow", "Car following", "Lane change", "Gap acceptance",
             "Calibration", "Energy"]
    chip_svg, x0 = [], 560
    for name in chips:
        cw = 16 + 7.1 * len(name)
        chip_svg.append(f'<rect x="{x0:.0f}" y="214" rx="13" width="{cw:.0f}" height="26" '
                        'fill="#ffffff" fill-opacity="0.12"/>'
                        f'<text x="{x0 + cw / 2:.0f}" y="232" text-anchor="middle" '
                        f'font-family="{font}" font-size="13" fill="#E6F1F7">{name}</text>')
        x0 += cw + 7
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#0B2233"/><stop offset="1" stop-color="#0B4F6C"/></linearGradient>
<clipPath id="plot"><rect x="20" y="20" width="510" height="{h - 40}" rx="12"/></clipPath></defs>
<rect width="{w}" height="{h}" rx="18" fill="url(#bg)"/>
<g clip-path="url(#plot)" opacity="0.95">{"".join(lines)}</g>
<text x="560" y="118" font-family="{font}" font-size="76" font-weight="700" fill="#FFFFFF">trajflow</text>
<text x="562" y="160" font-family="{font}" font-size="24" fill="#CFE6F2">From vehicle trajectories to traffic science, in Python</text>
<text x="562" y="192" font-family="{font}" font-size="16" fill="#9CC7DD">exact, tested, extensible; formerly pyssms</text>
{"".join(chip_svg)}
</svg>
'''
    BANNER.write_text(svg, encoding="utf-8")
    print(f"wrote {BANNER.relative_to(ROOT)}")


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    for f, ax in zip((ring, fundamental, stability, safety, gaps, energy_panel), axes.flat,
                     strict=True):  # fmt: skip
        f(ax)
        ax.margins(0.03)
    fig.tight_layout(w_pad=2.2, h_pad=2.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")
    banner()


if __name__ == "__main__":
    main()
