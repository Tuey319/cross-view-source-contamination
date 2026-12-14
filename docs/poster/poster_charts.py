"""Poster charts, redrawn from saved CSVs (no new numbers).

Run from the repo root:  python docs/poster/poster_charts.py
Writes docs/poster/chart_realiad.png and docs/poster/chart_b1_leak.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
E1 = ROOT / "results/20261115T223822Z_riad-summary_fdc319/e1_by_dataset.csv"
B1 = ROOT / "results/20261117T101719Z_figures_b6b0f5/fig6_b1_leak.csv"

INK, PAPER, BLUE, ORANGE, GREY, BAND = "#172033", "#F6F5F1", "#2A78D6", "#EB6834", "#8A8F99", "#E2E0D8"
plt.rcParams.update({
    "font.family": ["Inter", "Segoe UI", "Arial"], "font.size": 15,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER, "savefig.dpi": 300,
})


def chart_realiad():
    d = pd.read_csv(E1)
    d["label"] = d.category.str.replace("_", " ") + " " + d.res.astype(str) + d.encoder.map(
        {"dinov2": "", "ijepa": " · I-JEPA"})
    order = list(dict.fromkeys(d.label))[::-1]
    y = {lab: i for i, lab in enumerate(order)}
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.8), sharex=True)
    for ax, stratum, title in zip(axes, ["suppression (defective target)", "false alarm (defect-free target)"],
                                  ["Defective target: does it get hidden?", "Clean target: does it get flagged?"]):
        s = d[d.stratum == stratum]
        for _, r in s.drop_duplicates("label").iterrows():  # noise band per dataset (unrestricted row)
            n = s[(s.label == r.label)].noise_pct_of_tde.min()
            ax.barh(y[r.label], 2 * n, left=-n, height=0.8, color=BAND, zorder=0)
        for model, color, off in [("unrestricted", INK, 0.17), ("prototype", BLUE, -0.17)]:
            m = s[s.model == model]
            yy = [y[l] + off for l in m.label]
            ax.errorbar(m.effect_pct_of_tde, yy, xerr=[m.effect_pct_of_tde - m.ci_pct_lo, m.ci_pct_hi - m.effect_pct_of_tde],
                        fmt="o", ms=7, color=color, elinewidth=2, capsize=0, zorder=3)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(order)), order, fontsize=13)
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=8)
        ax.set_xlim(-10, 10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("Score change, % of the target's own defect signal")
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK, ms=8, label="unrestricted"),
               plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="normal-prototype"),
               plt.Rectangle((0, 0), 1, 1, color=BAND, label="clean camera-swap noise")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "chart_realiad.png")


def chart_b1():
    d = pd.read_csv(B1)
    d = d[d.endpoint == "SR"].set_index("arm")
    rows = [("L-unrestricted", "Unrestricted, with copy path", ORANGE),
            ("Q-unrestricted", "Unrestricted, no copy path (control)", GREY),
            ("L-prototype", "Normal-prototype", BLUE)][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (arm, label, color) in enumerate(rows):
        r = d.loc[arm]
        v, lo, hi = 100 * r.value, 100 * r.ci_lo, 100 * r.ci_hi
        ax.barh(i, v, color=color, height=0.62)
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], color=INK, elinewidth=1.5, capsize=4)
        ax.text(hi + 0.6, i, f"{v:.1f}%" if v >= 2 else f"{v:.2f}%", va="center", fontsize=17, fontweight="bold", color=color)
    ax.axvline(10, color=INK, ls=(0, (4, 3)), lw=1.5)
    ax.text(10.3, 2.42, "preset 10% threshold", fontsize=12, va="bottom")
    ax.set_yticks(range(3), [r[1] for r in rows], fontsize=14)
    ax.set_xlim(0, 24)
    ax.set_ylim(-0.5, 2.75)
    ax.set_xlabel("Defect signal lost (leak), %  ·  SYNTHETIC")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(OUT / "chart_b1_leak.png")


if __name__ == "__main__":
    chart_realiad()
    chart_b1()
