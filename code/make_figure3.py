"""Draw Figure 3 of the paper (instance-specific ranking skill) from data/figures/figure3_plot_data.csv.

Usage:  python code/make_figure3.py [--data data] [--out figures]
Needs pandas and matplotlib. Writes figure3_instance_skill.{pdf,png,svg} to --out.

The input holds one row per baseline (20 of the 22 in Table 1; the timing-only and composition-only controls have no C-state forecast),
as computed for the paper. This script only draws them.
- excess_spearman: observed Spearman correlation of p50 with the outcome minus its mean over 1,000 permutations within
  practice group x early-activity strata (marker; filled = Holm-adjusted p < 0.05 across the 20 baselines).
- null_crit_excess: the permutation null's 97.5th percentile minus its mean (grey bar, from 0).
- basic_ci_lo / basic_ci_hi: 95% client-cluster bootstrap CI of the excess (basic interval, 2,000 replicates; black whisker).
LLMs use state C; non-LLM baselines use their development-selected state.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = {"GPT-5.5": "#2474B5", "GLM Legal": "#D64A45"}
GREY = "#858585"
FAMILIES = ["Commercial LLMs", "Open-Weight LLMs", "Legal LLMs", "Supervised ML", "Retrieval Baselines", "Simple Baselines"]
DISPLAY = {r"kNN ($k{=}20$)": r"kNN ($k$=20)", r"Hier.\ prior": "Hier. prior"}
W_IN, H_IN = 3.03, 4.0  # ACL column width


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    a = ap.parse_args()
    D = pd.read_csv(Path(a.data) / "figures/figure3_plot_data.csv")
    assert len(D) == 20 and list(D.family.unique()) == FAMILIES, "unexpected rows in figure3_plot_data.csv"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.edgecolor": "#9A9A9A", "axes.linewidth": 0.6, "text.color": "#000000", "axes.labelcolor": "#000000",
                         "xtick.color": "#000000", "ytick.color": "#000000"})
    rows = []
    for fam in FAMILIES:
        rows.append(("head", fam, None))
        rows += [("model", r.label, r) for r in D[D.family == fam].itertuples()]
    ys, yy = [], 0.0
    for i, (kind, _, _) in enumerate(rows):
        if kind == "head" and i:
            yy -= 0.45
        ys.append(yy)
        yy -= 1.0
    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.30, right=0.86, top=0.99, bottom=0.17)
    yt, yl = [], []
    for (kind, lab, r), y in zip(rows, ys):
        if kind == "head":
            ax.text(0.02, y, lab, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData),
                    ha="left", va="center", fontsize=7.2, style="italic")
            continue
        c = KEY.get(lab, GREY)
        if lab in KEY:
            ax.axhspan(y - 0.5, y + 0.5, color="#EAF3FA" if lab == "GPT-5.5" else "#FCEEEE", lw=0, zorder=0)
        ax.barh(y, r.null_crit_excess, left=0, height=0.62, color="#DCDCDC", lw=0, zorder=1)
        lo, hi = r.basic_ci_lo, r.basic_ci_hi
        ax.plot([lo, hi], [y, y], color="#000000", lw=0.8, solid_capstyle="butt", zorder=2)
        ax.plot([lo, lo], [y - 0.18, y + 0.18], color="#000000", lw=0.8, zorder=2)
        ax.plot([hi, hi], [y - 0.18, y + 0.18], color="#000000", lw=0.8, zorder=2)
        sig = bool(r.significant_holm)
        ax.plot(r.excess_spearman, y, "o", ms=4.6 if lab in KEY else 3.8, mfc=c if sig else "white", mec=c if lab in KEY else "#555555",
                mew=0.9, zorder=3)
        ax.text(1.02, y, f"{r.excess_spearman:+.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7,
                fontweight="bold" if lab in KEY else "normal")
        yt.append(y)
        yl.append(DISPLAY.get(lab, lab))
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    for t in ax.get_yticklabels():
        if t.get_text() in KEY:
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(min(ys) - 0.6, 0.6)
    ax.set_xlim(-0.03, 0.48)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.axvline(0, color="#555555", lw=0.6, zorder=1.5)
    ax.set_xlabel(r"Excess Spearman $\rho$ over stratified permutation null", labelpad=2)
    ax.grid(axis="x", color="#EFEFEF", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.text(1.02, ys[0], r"$\Delta\rho$", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7)
    h = [Line2D([], [], marker="o", ls="", mfc="#858585", mec="#555555", ms=3.8, label=r"Holm $p<0.05$"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=3.8, label="not significant"),
         Line2D([], [], color="#000000", lw=0.8, marker="|", ms=4, label="95% bootstrap CI"),
         Patch(color="#DCDCDC", label="95% permutation null")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=2, frameon=False, fontsize=6.6, handlelength=1.3,
               handletextpad=0.4, columnspacing=1.0, labelspacing=0.3)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(out / f"figure3_instance_skill.{ext}")
    fig.savefig(out / "figure3_instance_skill.png", dpi=300)
    plt.close(fig)
    print("wrote", out / "figure3_instance_skill.{pdf,png,svg}")


if __name__ == "__main__":
    main()
