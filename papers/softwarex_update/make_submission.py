"""Assemble the SoftwareX submission folder from the built article (python make_submission.py).

Run after ``tools/build_article.py``. Writes ``submission/``: the LaTeX source and figures
(Figure_N.pdf, as the Guide for authors asks), highlights, a graphical abstract, the cover letter,
the data statement and a LaTeX source archive; numbers in highlights and the graphical abstract
are read from ``facts.json`` so they match the manuscript.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

# ruff: noqa: E501  (LaTeX letter and tile text are kept on one line each)

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission"
sys.path.insert(0, str(HERE / "analyses"))


def facts() -> dict:
    """Name -> rendered text of every fact."""
    return json.loads((HERE / "facts.json").read_text(encoding="utf-8"))


def num(f: dict, name: str, spec: str) -> str:
    """Format a fact's value with ``spec``."""
    return format(f[name]["value"], spec)


def highlights(f: dict) -> list[str]:
    """Three to five bullets of at most 85 characters each (Guide for authors)."""
    h = [
        "trajflow carries trajectory studies from raw data to auditable evidence",
        f"Wave speed: speed field and Newell shifts agree; a fitted FD is "
        f"{num(f, 'wave_fd_gap', '.0f')} km/h slower",
        f"Drivers explain {num(f, 'cf_var_driver', '.0%')} of validation error; "
        "the model choice almost none",
        "Optimizer rankings change with the calibration problem on equal budgets",
        f"2-D polygon finds TTC-free crossing conflicts in "
        f"{round(f['td_ind_share']['value'] * 100)}-"
        f"{num(f, 'td_exid_share', '.0%')} of pairs",
    ]
    bad = [x for x in h if len(x) > 85]
    if bad:
        raise ValueError(f"highlights over 85 characters: {bad}")
    return h


def graphical_abstract(f: dict, path: Path) -> None:
    """Five stages above six results, 2.5:1 (at least 1328 x 531 px)."""
    import matplotlib.pyplot as plt
    from figstyle import META, C, apply
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    apply()
    fig = plt.figure(figsize=(7.2, 2.88))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.text(1, 37.2, "trajflow 0.3.0: from vehicle trajectories to auditable traffic evidence",
            fontsize=10, fontweight="bold", va="center")
    stages = [("Read and check", C["grey"]), ("Measure", C["blue"]), ("Model", C["green"]),
              ("Estimate", C["orange"]), ("Report", C["purple"])]
    w, g = 17.6, 2.25
    for i, (s, col) in enumerate(stages):
        x = 1 + i * (w + g)
        ax.add_patch(FancyBboxPatch((x, 28.5), w, 5.0, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=col, ec=col))
        ax.text(x + w / 2, 31.0, s, color="white", fontsize=9, fontweight="bold",
                ha="center", va="center")
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w + 0.2, 31.0), (x + w + g - 0.2, 31.0),
                                         arrowstyle="-|>", mutation_scale=8, color="#4D4D4D"))
    tiles = [
        (f"{num(f, 'wave_lo', '.0f')} to {num(f, 'wave_hi', '.0f')} km/h".replace("-", "\u2212"),
         "congestion wave speed:\nfield and Newell agree"),
        (f"{num(f, 'cf_var_driver', '.0%')} vs {num(f, 'cf_var_model', '.1f')}%",
         "error variance: drivers\nvs models"),
        ("rank shifts", "optimizer ranks\ndepend on the problem"),
        (f"AUC {num(f, 'ml_auc_rec_tuned', '.2f')}", "state ranks the risk\nof the next minute"),
        (f"{num(f, 'td_round_share', '.0%')}", "roundabout pairs seen\nonly by the 2-D core"),
        (f"W = {num(f, 'mv_w', '.2f')}", "site ranking across\n44 analyst choices"),
    ]
    tw = 15.3
    for i, (big, small) in enumerate(tiles):
        x = 1 + i * (tw + 1.25)
        ax.add_patch(FancyBboxPatch((x, 2.0), tw, 22.5, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="#F4F6F8", ec="#C9CED6", lw=0.8))
        ax.text(x + tw / 2, 17.0, big, fontsize=9, fontweight="bold", ha="center", va="center",
                color="#1F2A36")
        ax.text(x + tw / 2, 8.6, small, fontsize=7, ha="center", va="center", color=META,
                linespacing=1.2)
    fig.savefig(path, bbox_inches=None)
    chk = HERE.parents[1] / "runs_local" / "figcheck"
    chk.mkdir(parents=True, exist_ok=True)
    fig.savefig(chk / "graphical_abstract.png", dpi=200, bbox_inches=None)
    plt.close(fig)


COVER = r"""\documentclass[11pt,a4paper]{letter}
\usepackage[margin=2.5cm]{geometry}
\usepackage{url}
\signature{Seyedsaber Naseralavi\\Department of Civil Engineering, Shahid Bahonar University of Kerman\\saber\_naseralavi@uk.ac.ir}
\address{Department of Civil Engineering\\Shahid Bahonar University of Kerman\\Kerman 7616914111, Iran}
\begin{document}
\begin{letter}{The Editors\\SoftwareX}
\opening{Dear Editors,}
We submit the software update ``Version 0.3.0 -- pyssms: one Python package for two-dimensional time-to-collision indicators and car-following surrogate safety measures'' for consideration in SoftwareX. It updates our article in SoftwareX 36 (2026) 103288 (\url{https://doi.org/10.1016/j.softx.2026.103288}) and follows the software-update template (version 6, March 2026), including the mandatory title format and code metadata.

Version 0.3.0, now named trajflow (the name pyssms remains an alias), keeps the exact two-dimensional safety core and embeds it in a tested, theory-grounded chain from trajectory data to auditable evidence: traffic-flow measurement after Daganzo, Hoogendoorn, Ni, and Treiber and Kesting; car-following, lane-change, gap-acceptance and energy models; calibration with interchangeable optimizers; leakage-checked machine learning; frozen multiverse experiments; and run records. Six examples on NGSIM and LevelX drone data show how the integration changes what can be claimed, from the speed of congestion waves to the robustness of safety rankings. Every number in the manuscript is generated by the package from a run record, and the scripts are part of the repository.

The code is open source (BSD 3-Clause) on GitHub and archived on Zenodo. The manuscript has not been published and is not under consideration elsewhere. All authors approved the submission. The use of generative AI in preparing the work is declared in the manuscript.
\closing{Sincerely,}
\end{letter}
\end{document}
"""

DATA = """Data statement

The software, the analysis scripts of the article and their aggregate results are openly available
in the GitHub repository given in the code metadata (C2, C3) and archived on Zenodo
(https://doi.org/10.5281/zenodo.24050396). NGSIM trajectories are public
(https://doi.org/10.21949/1504477). The highD, inD, rounD, uniD and exiD trajectories are
distributed by their providers under licence for non-commercial research and cannot be
redistributed by the authors; they can be requested from the providers (levelxdata.com), and the
scripts reproduce every reported aggregate from them.
"""


def main() -> None:
    """Write every submission file."""
    OUT.mkdir(exist_ok=True)
    f = facts()
    tex = (HERE / "manuscript.tex").read_text(encoding="utf-8")
    (OUT / "manuscript.tex").write_text(tex, encoding="utf-8")
    for p in sorted((HERE / "figures").glob("Figure_*.pdf")):
        shutil.copy2(p, OUT / p.name)
    h = highlights(f)
    (OUT / "highlights.txt").write_text("\n".join(f"- {x}" for x in h) + "\n", encoding="utf-8")
    graphical_abstract(f, OUT / "graphical_abstract.pdf")
    (OUT / "cover_letter.tex").write_text(COVER, encoding="utf-8")
    (OUT / "data_statement.txt").write_text(DATA, encoding="utf-8")
    with zipfile.ZipFile(OUT / "latex_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT / "manuscript.tex", "manuscript.tex")
        for p in sorted(OUT.glob("Figure_*.pdf")):
            z.write(p, p.name)
    print(json.dumps({"highlights": [(x, len(x)) for x in h],
                      "files": sorted(p.name for p in OUT.iterdir())}, indent=1))


if __name__ == "__main__":
    main()
