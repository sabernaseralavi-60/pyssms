"""Figure style of the article: plain matplotlib, journal sizes (183 mm page width)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDTH = 7.2  # in, SoftwareX full page width (183 mm)
# Okabe-Ito colours (safe for colour-vision deficiencies)
C = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
     "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7",
     "grey": "#7A7A7A", "light": "#BDBDBD"}
META = "#5E5E5E"


def apply() -> None:
    """Sizes 9/8/7 pt (base, legend and annotations, ticks), open frame, vector fonts."""
    plt.rcParams.update({
        "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9,
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic", "axes.titlepad": 5, "axes.titlesize": 9,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out",
        "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.2,
        "figure.constrained_layout.use": False})


def letter(ax, s: str, dx: float = -0.16, dy: float = 1.04) -> None:
    """Bold panel letter outside the top-left corner."""
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom",
            ha="left")


def cue(ax, text: str, loc: str = "upper right") -> None:
    """Small direction cue ("lower = better")."""
    arrow = "\u2193" if text.startswith("lower") else "\u2191"
    x, ha = (0.98, "right") if "right" in loc else (0.02, "left")
    y, va = (0.98, "top") if "upper" in loc else (0.02, "bottom")
    ax.text(x, y, f"{arrow} {text}", transform=ax.transAxes, fontsize=7, color=META, ha=ha,
            va=va)


def finish(fig, panels) -> None:
    """Panel letters, bold, at the left edge of each panel's labels, on its title's baseline.

    ``panels``: ``[(axes, "a"), ...]``. Letters of panels in one row share the baseline.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    rows: dict[float, float] = {}
    pos = []
    for ax, s in panels:
        bb = ax.get_tightbbox(r)
        title = ax._left_title if ax._left_title.get_text() else None
        x0 = inv.transform((bb.x0, 0))[0]
        if title is not None:
            y0 = inv.transform((0, title.get_window_extent(r).y0))[1]
        else:
            y0 = inv.transform((0, ax.get_window_extent(r).y1))[1] + 0.01
        key = round(ax.get_position().y1, 2)
        rows[key] = max(rows.get(key, 0.0), y0)
        pos.append((x0, key, s))
    for x0, key, s in pos:  # one baseline per row of panels
        fig.text(x0, rows[key], s, fontsize=10, fontweight="bold", ha="left", va="bottom")
