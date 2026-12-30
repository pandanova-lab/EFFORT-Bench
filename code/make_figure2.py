"""Draw Figure 2 of the paper (evidence grounding and forecasting accuracy) from data/figures/figure2_plot_data.csv.

Usage:  python code/make_figure2.py [--data data] [--out figures] [--note]
Needs numpy, pandas and matplotlib. Writes figure2_grounding.{pdf,png,svg} to --out.

The input holds one row per LLM and contrast (Panel A) and one row per LLM (Panel B): the effect in hours, its 95% paired
client-cluster bootstrap CI (2,000 replicates) and the Holm-adjusted p-value, as computed for the paper. This script only draws them.
- Panel A: grounding effects for four contrasts, each the mean pinball loss with altered evidence minus the loss with the matter's own
  evidence: B - BS (own vs donor records), C - CS (own vs donor narratives), C - N (own narratives vs neutral text), C - B (narratives
  added). Positive: the own evidence lowers the loss. Filled marker: Holm-adjusted p < 0.05.
- Panel B: (i) C-state mean pinball loss (the C column of Table 1); (ii) the C - CS effect.
Values outside the common axis range (Mistral-7B) are drawn as edge arrows; Panel B (i) prints the exact value.
--note adds the line "Arrows indicate out-of-range estimates or confidence intervals." under Panel A (the paper states it in the caption).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = ["B − BS", "C − CS", "C − N", "C − B"]  # the minus sign is U+2212, as in the CSV
MODELS = [("GPT-5.5", "Commercial LLMs"), ("Gemini 3.1 FL", "Commercial LLMs"), ("GPT-4o-mini", "Commercial LLMs"),
          ("Claude Haiku", "Commercial LLMs"), ("Qwen3-8B", "Open-Weight LLMs"), ("Qwen3-32B", "Open-Weight LLMs"),
          ("Gemma-3-27B", "Open-Weight LLMs"), ("GPT-oss-20B", "Open-Weight LLMs"), ("Llama-3.3-70B", "Open-Weight LLMs"),
          ("Mistral-7B", "Open-Weight LLMs"), ("GLM Legal", "Legal LLMs"), ("SaulLM-7B", "Legal LLMs")]
FAMILY = [("Commercial LLMs", "Commercial\nLLMs", "#EAF3FA"), ("Open-Weight LLMs", "Open-weight\nLLMs", "#F0F0F0"),
          ("Legal LLMs", "Legal\nLLMs", "#FCEEEE")]
KEY = {"GPT-5.5": ("#2474B5", "#EAF3FA"), "GLM Legal": ("#D64A45", "#FCEEEE")}  # highlighted models: colour, row background
GREY, INK, RULE = "#858585", "#000000", "#C8C8C8"
OFFSCALE = {"Mistral-7B"}       # excluded when setting the common axis ranges
LABEL_LOSS = {"GPT-5.5", "GLM Legal", "Mistral-7B"}  # C-state losses printed in Panel B (i)
STRIP_PT, GAP_PT, EDGE_PT = 20.0, 5.0, 3.0
# geometry (inches): panel heights, gap between panels, top and bottom margins
H1, H2, GAP, TOP_IN, BOTTOM_IN, NOTE_LINE_IN = 2.128, 2.021, 0.95, 0.45, 0.37, 0.16
NOTE = "Arrows indicate out-of-range estimates or confidence intervals."


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7.5,
                         "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7.5, "axes.edgecolor": "#9A9A9A",
                         "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "stix"})
    return plt


def rows():
    labs = [m for m, _ in MODELS]
    fams = [f for _, f in MODELS]
    ypos, y = {}, 0.0
    for i, f in enumerate(fams):
        if i and f != fams[i - 1]:
            y += 0.6
        ypos[labs[i]] = y
        y += 1.0
    return labs, fams, ypos


def col(lab):
    return KEY[lab][0] if lab in KEY else GREY


def frame(ax, labs, fams, ypos):
    for lab, (_, bg) in KEY.items():
        ax.axhspan(ypos[lab] - 0.5, ypos[lab] + 0.5, color=bg, zorder=0, lw=0)
    for i in range(1, len(labs)):
        if fams[i] != fams[i - 1]:
            ax.axhline(ypos[labs[i]] - 0.8, color=RULE, lw=0.6, zorder=1)
    ax.grid(axis="x", color="#EFEFEF", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9A9A9A")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2, pad=1.5, colors=INK)


def point(ax, x, y, lab, sig):
    c = col(lab)
    ax.plot(x, y, marker="o", ms=4.6 if lab in KEY else 3.9, mew=0.9, mfc=c if sig else "white", mec=c, zorder=4, ls="none")


def forest(ax, AU, short, labs, fams, ypos, lim):
    frame(ax, labs, fams, ypos)
    ax.axvline(0, color="#5A5A5A", lw=0.7, ls=(0, (3, 2)), zorder=2)
    for lab in labs:
        r = AU[(AU.model == lab) & (AU.contrast == short)].iloc[0]
        c, yy = col(lab), ypos[lab]
        lo, hi, est = r.abs_ci95_lo_hours, r.abs_ci95_hi_hours, r.effect_hours_source
        clo, chi = max(lo, -lim), min(hi, lim)
        if chi > clo:
            ax.plot([clo, chi], [yy, yy], color=c, lw=1.3 if lab in KEY else 0.9, solid_capstyle="butt", zorder=3)
        for edge, cut in ((-lim, lo < -lim), (lim, hi > lim)):
            if cut:
                ax.plot(edge, yy, marker="<" if edge < 0 else ">", ms=4.4, color=c, mec=c, zorder=5, clip_on=False)
        if -lim <= est <= lim:
            point(ax, est, yy, lab, bool(r.significant_holm_source))
    ax.set_xlim(-lim, lim)
    ax.set_xticks([-8, -4, 0, 4, 8] if lim >= 9 else [-4, -2, 0, 2, 4])
    ax.set_title(short, fontsize=8, pad=3, fontweight="bold")


def model_names(ax, labs, ypos):
    ax.set_yticks([ypos[l] for l in labs])
    ax.set_yticklabels(labs)
    ax.set_ylim(max(ypos.values()) + 0.7, -0.7)
    for t, lab in zip(ax.get_yticklabels(), labs):
        if lab in KEY:
            t.set_fontweight("bold")


def family_strip(fig, ax, labs, fams, ypos, wpt):
    W = fig.get_figwidth() * 72
    p = ax.get_position()
    right = p.x0 - (wpt + GAP_PT) / W
    s = fig.add_axes([right - STRIP_PT / W, p.y0, STRIP_PT / W, p.height], sharey=ax)
    s.set_xlim(0, 1)
    for key, text, bg in FAMILY:
        ys = [ypos[l] for l, ff in zip(labs, fams) if ff == key]
        s.axhspan(min(ys) - 0.5, max(ys) + 0.5, xmin=0, xmax=1, color=bg, lw=0, zorder=0)
        s.text(0.5, np.mean(ys), text, rotation=90, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#000000",
               linespacing=0.95, rotation_mode="anchor", zorder=2)
    s.axis("off")


def draw(AU, PD, out: Path, note: bool):
    plt = setup_matplotlib()
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    gap = GAP if note else GAP - NOTE_LINE_IN
    H = H1 + H2 + gap + TOP_IN + BOTTOM_IN
    labs, fams, ypos = rows()
    W = 6.3
    pt = 1 / 72 / H
    fig = plt.figure(figsize=(W, round(H, 3)))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1, 0.95], hspace=gap / ((H1 + H2) / 2), left=0.2, right=0.978,
                     top=1 - TOP_IN / H, bottom=BOTTOM_IN / H)
    top = outer[0].subgridspec(1, 4, wspace=0.10)
    bot = outer[1].subgridspec(1, 2, wspace=0.08)
    on = AU[~AU.model.isin(OFFSCALE)]
    lim = float(np.ceil(max(abs(on.abs_ci95_lo_hours.min()), abs(on.abs_ci95_hi_hours.max())) + 0.5))
    axes = []
    for j, short in enumerate(CONTRASTS):
        ax = fig.add_subplot(top[0, j], sharey=axes[0] if axes else None)
        axes.append(ax)
        forest(ax, AU, short, labs, fams, ypos, lim)
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.spines["left"].set_visible(False)
    model_names(axes[0], labs, ypos)
    axp = fig.add_subplot(bot[0, 0])
    axg = fig.add_subplot(bot[0, 1], sharey=axp)
    for ax in (axp, axg):
        frame(ax, labs, fams, ypos)
    model_names(axp, labs, ypos)
    plt.setp(axg.get_yticklabels(), visible=False)
    axg.spines["left"].set_visible(False)

    # left margin from the measured model-name width, then re-place every axis and add the family strips
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    wpt = max(t.get_window_extent(rend).width for ax in (axes[0], axp) for t in ax.get_yticklabels()) * 72 / fig.dpi + 3.5
    outer.update(left=(EDGE_PT + STRIP_PT + GAP_PT + wpt) / (W * 72))
    for ax in fig.axes:
        ax.set_position(ax.get_subplotspec().get_position(fig))
    family_strip(fig, axes[0], labs, fams, ypos, wpt)
    family_strip(fig, axp, labs, fams, ypos, wpt)

    a0, a3 = axes[0].get_position(), axes[3].get_position()
    fig.text((a0.x0 + a3.x1) / 2, a0.y0 - 20 * pt, "Effect on mean pinball loss (hours; > 0: correct evidence helps)", ha="center", va="top",
             fontsize=7.2)
    if note:
        fig.text((a0.x0 + a3.x1) / 2, a0.y0 - 31 * pt, NOTE, ha="center", va="top", fontsize=6.8, style="italic")
    ya = a0.y1 + 24 * pt
    fig.text(0.008, ya, "A", fontsize=11, fontweight="bold", va="center")
    fig.text(0.04, ya, "Evidence-grounding effects", fontsize=8.5, fontweight="bold", va="center")
    h = [Line2D([], [], ls="none", marker="o", ms=4, mfc="#555555", mec="#555555", label=r"Holm $p_{\mathrm{adj}}<0.05$"),
         Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec="#555555", label="not significant"),
         Line2D([], [], color="#555555", lw=0.9, label="95% CI (paired cluster bootstrap)")]
    fig.legend(handles=h, loc="center right", bbox_to_anchor=(0.985, ya), ncol=3, frameon=False, fontsize=6.8, handletextpad=0.3,
               columnspacing=0.9, handlelength=1.3, borderaxespad=0)

    onp = PD[~PD.model.isin(OFFSCALE)]
    pmin, pmax = np.floor(onp.pinball_C_hours.min() - 1.5), np.ceil(onp.pinball_C_hours.max() + 3.5)
    for r in PD.itertuples():
        yy, x, c = ypos[r.model], r.pinball_C_hours, col(r.model)
        axp.plot([pmin, pmax], [yy, yy], color="#ECECEC", lw=0.6, zorder=1)
        if x > pmax:
            axp.plot(pmax, yy, marker=">", ms=4.6, color=c, mec=c, zorder=5, clip_on=False)
            axp.annotate(f"{x:.2f}", xy=(pmax, yy), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=6.4)
        else:
            axp.plot(x, yy, "o", ms=4.6 if r.model in KEY else 3.9, color=c, mec=c, zorder=4)
            if r.model in LABEL_LOSS:
                axp.annotate(f"{x:.2f}", xy=(x, yy), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=6.4,
                             fontweight="bold" if r.model in KEY else "normal")
        axg.plot([r.C_minus_CS_ci_lo, r.C_minus_CS_ci_hi], [yy, yy], color=c, lw=1.3 if r.model in KEY else 0.9, solid_capstyle="butt",
                 zorder=3)
        point(axg, r.C_minus_CS_hours, yy, r.model, bool(r.C_minus_CS_holm_significant))
    axp.set_xlim(pmin, pmax)
    axp.set_xlabel("C-state mean pinball loss (hours; lower is better)", fontsize=7.2)
    g = float(np.ceil(max(abs(PD.C_minus_CS_ci_lo.min()), abs(PD.C_minus_CS_ci_hi.max())) + 0.5))
    axg.set_xlim(-g, g)
    axg.axvline(0, color="#5A5A5A", lw=0.7, ls=(0, (3, 2)), zorder=2)
    axg.set_xlabel("C − CS effect (hours; > 0: own narratives help)", fontsize=7.2)
    axp.set_title("(i) Accuracy at state C", fontsize=8, pad=3, fontweight="bold")
    axg.set_title("(ii) Grounding: C − CS", fontsize=8, pad=3, fontweight="bold")
    yb = axp.get_position().y1 + 22 * pt
    fig.text(0.008, yb, "B", fontsize=11, fontweight="bold", va="center")
    fig.text(0.04, yb, "Forecasting accuracy vs. evidence grounding", fontsize=8.5, fontweight="bold", va="center")

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(out / f"figure2_grounding.{ext}")
    fig.savefig(out / "figure2_grounding.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--note", action="store_true", help="add the out-of-range note under Panel A")
    a = ap.parse_args()
    d = pd.read_csv(Path(a.data) / "figures/figure2_plot_data.csv")
    AU = d[d.panel == "A"].copy()
    PD = d[d.panel == "B"].copy()
    AU["significant_holm_source"] = AU.significant_holm_source.astype(str).eq("True")
    PD["C_minus_CS_holm_significant"] = PD.C_minus_CS_holm_significant.astype(str).eq("True")
    labs = [m for m, _ in MODELS]
    assert sorted(PD.model) == sorted(labs) and len(AU) == len(labs) * len(CONTRASTS), "unexpected rows in figure2_plot_data.csv"
    draw(AU, PD, Path(a.out), a.note)
    print("wrote", Path(a.out) / "figure2_grounding.{pdf,png,svg}")


if __name__ == "__main__":
    main()
