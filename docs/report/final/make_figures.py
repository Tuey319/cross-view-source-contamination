"""Figures for the final semester report that are not already saved under results/.

Run from the repository root:  python docs/report/final/make_figures.py
Writes PNG files to docs/report/final/figures/. Data figures read saved CSVs, the ledger,
the raw Real-IAD archive, or numbers copied from docs/STATUS.md (marked where used).
Diagram figures are schematic drawings, not data.
"""
import io
import json
import re
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
RAW = ROOT / "data/raw/realiad/realiad_256/audiojack.zip"
CAMS = ROOT / "docs/report/figures"

INK, BLUE, ORANGE, GREY, GREEN, LIGHT = "#172033", "#2A78D6", "#EB6834", "#8A8F99", "#2E9E6B", "#EEF2F8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=INK, fs=9, bold=False, tc=INK, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.005,rounding_size={r}",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, wrap=True)


def arrow(ax, x0, y0, x1, y1, color=INK, ls="-", lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=lw, linestyle=ls))


def canvas(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def raw_img(z, path):
    return Image.open(io.BytesIO(z.read(path))).convert("RGB")


# ---------------------------------------------------------------- data from the raw archive
def fig_capture_sets():
    z = zipfile.ZipFile(RAW)
    names = z.namelist()
    ok = sorted(n for n in names if n.startswith("audiojack/OK/S0001/") and n.endswith(".jpg"))
    ng = sorted(n for n in names if n.startswith("audiojack/NG/BX/S0023/") and n.endswith(".jpg"))
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
    for row, files, tag in [(0, ok, "normal set\nid 0001"), (1, ng, "defective set\nid 0023 (BX)")]:
        for k, f in enumerate(files[:5]):
            ax = axes[row, k]
            ax.imshow(raw_img(z, f)); ax.set_xticks([]); ax.set_yticks([])
            cam = re.search(r"_(C\d)_", f).group(1)
            m = f[:-4] + ".png"
            if row == 1 and m in names:                         # ground-truth mask exists only for defect views
                mk = np.array(Image.open(io.BytesIO(z.read(m))).convert("L")) > 127
                ax.contour(mk, levels=[0.5], colors=[ORANGE], linewidths=1.6)
                ax.set_title(f"{cam}: defect visible", fontsize=9, color=ORANGE)
            else:
                ax.set_title(f"{cam}" + (": no defect visible" if row == 1 else ""), fontsize=9)
            for s in ax.spines.values():
                s.set_color(ORANGE if (row == 1 and m in names) else GREY)
        axes[row, 0].set_ylabel(tag, fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_capture_sets.png")


def fig_crop_pipeline():
    z = zipfile.ZipFile(RAW)
    f = "audiojack/NG/BX/S0023/audiojack__0023_NG_BX_C1_20231023112059.jpg"
    img = np.array(raw_img(z, f))
    gt = np.array(Image.open(io.BytesIO(z.read(f[:-4] + ".png"))).convert("L")) > 127
    grey = np.array(Image.fromarray(img).convert("L"))
    fg = grey < 200                                             # R1 object rule for white backgrounds
    ys, xs = np.nonzero(fg)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * 1.15 / 2
    y0, y1, x0, x1 = int(cy - half), int(cy + half), int(cx - half), int(cx + half)
    pad = np.full((img.shape[0] + 200, img.shape[1] + 200, 3), 255, np.uint8)
    pad[100:-100, 100:-100] = img
    crop = Image.fromarray(pad[y0 + 100:y1 + 100, x0 + 100:x1 + 100]).resize((448, 448), Image.BICUBIC)
    gpad = np.zeros(pad.shape[:2], bool); gpad[100:-100, 100:-100] = gt
    gcrop = np.array(Image.fromarray(gpad[y0 + 100:y1 + 100, x0 + 100:x1 + 100]).resize((448, 448), Image.NEAREST))
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    axes[0].imshow(img); axes[0].set_title("1. raw view (256 px release)", fontsize=9)
    axes[1].imshow(fg, cmap="gray_r"); axes[1].set_title("2. object = grey level < 200", fontsize=9)
    axes[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BLUE, lw=1.6))
    axes[2].imshow(crop); axes[2].set_title("3. square crop (+15%), 448 px", fontsize=9)
    axes[3].imshow(crop); axes[3].contour(gcrop, levels=[0.5], colors=[ORANGE], linewidths=1.6)
    axes[3].set_title("4. same box applied to the mask", fontsize=9)
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    save(fig, "fig_crop_pipeline.png")


def fig_patch_grid():
    im = Image.open(CAMS / "realiad_audiojack_0023_BX_C1.png").convert("RGB").resize((448, 448))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    ax.imshow(im)
    for k in range(0, 449, 14):
        ax.axhline(k - 0.5, color="white", lw=0.35, alpha=0.8); ax.axvline(k - 0.5, color="white", lw=0.35, alpha=0.8)
    r, c = 13, 9
    ax.add_patch(Rectangle((c * 14 - 0.5, r * 14 - 0.5), 14, 14, fill=False, ec=BLUE, lw=2))
    ax.set_title("448 x 448 crop = 32 x 32 patches of 14 x 14 px", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.02, 0.62, 0.26, 0.2, "one patch\n(14 x 14 x 3 pixels)", fc="white", ec=BLUE)
    arrow(ax, 0.29, 0.72, 0.355, 0.72)
    box(ax, 0.36, 0.55, 0.32, 0.34, "ViT-B/14 encoder\n(12 transformer blocks,\nself-attention over\nall 1,024 patches)", fc=LIGHT, fs=8.5)
    arrow(ax, 0.685, 0.72, 0.74, 0.72)
    vec = np.random.default_rng(0).normal(size=(24, 1))
    ax.imshow(vec, extent=(0.76, 0.80, 0.45, 0.98), cmap="coolwarm", aspect="auto")
    ax.text(0.82, 0.72, "768-d feature\n(token)", fontsize=9, va="center")
    ax.text(0.02, 0.33, "Every image becomes a 32 x 32 x 768 grid of features.\nAnomaly detectors in this project work on this grid,\n"
            "never on raw pixels. Scores are cosine distances\nbetween feature vectors.", fontsize=9, va="center")
    fig.tight_layout()
    save(fig, "fig_patch_grid.png")


def fig_cases():
    ims = {c: Image.open(CAMS / f"realiad_audiojack_0023_BX_{c}.png").convert("RGB").resize((160, 160)) for c in ["C1", "C2", "C3", "C4", "C5"]}
    cases = [("target-only", "C1", "C2", "target shows defect,\nsource clean"),
             ("both-views", "C1", "C3", "both show the defect\n(suppression risk)"),
             ("source-only", "C2", "C3", "target clean, source\ndefective (false-alarm risk)"),
             ("hidden", "C2", "C4", "part is defective but\nneither view shows it")]
    vis = {"C1": True, "C3": True, "C5": True, "C2": False, "C4": False}
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
    for k, (name, t, s, note) in enumerate(cases):
        for row, cam, role in [(0, t, "target"), (1, s, "source")]:
            ax = axes[row, k]
            ax.imshow(ims[cam]); ax.set_xticks([]); ax.set_yticks([])
            col = ORANGE if vis[cam] else BLUE
            for sp in ax.spines.values():
                sp.set_color(col); sp.set_linewidth(2.2)
            ax.set_title(f"{role}: {cam}", fontsize=9, color=col)
        axes[1, k].set_xlabel(note, fontsize=8.5)
        axes[0, k].text(0.5, 1.28, name, transform=axes[0, k].transAxes, ha="center", fontsize=11, fontweight="bold")
    fig.text(0.5, -0.02, "Fifth case, normal: a defect-free part (target and source both clean). "
             "Orange frame = defect visible in that view, blue = not visible.", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_cases.png")


def fig_bg_audit():
    src = ROOT / "results/20261116T181017Z_bg-audit_49c36f"
    cats = ["audiojack", "switch", "wooden_beads", "mint", "porcelain_doll", "toothbrush"]
    fig, axes = plt.subplots(len(cats), 1, figsize=(8, 1.45 * len(cats)))
    for ax, c in zip(axes, cats):
        ax.imshow(Image.open(src / f"{c}.png").convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        note = "excluded: black bristles fall outside the mask" if c == "toothbrush" else "included"
        ax.set_ylabel(f"{c}\n({note})" if c == "toothbrush" else c, fontsize=8, rotation=0, ha="right", va="center")
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig_bg_audit.png")


# ---------------------------------------------------------------- diagrams
def fig_pipeline():
    fig, ax = canvas(11, 3.6)
    steps = [("Real-IAD /\nM2AD images", "white"), ("object crop\n448 px", LIGHT), ("frozen encoder\nDINOv2 / I-JEPA", LIGHT),
             ("32x32x768\npatch features", LIGHT), ("detectors\nkNN + 3 predictors", LIGHT), ("score every\ntarget x source", LIGHT)]
    w, gap = 0.135, 0.028
    for k, (t, fc) in enumerate(steps):
        x = 0.01 + k * (w + gap)
        box(ax, x, 0.58, w, 0.28, t, fc=fc)
        if k:
            arrow(ax, x - gap + 0.002, 0.72, x - 0.002, 0.72)
    box(ax, 0.20, 0.08, 0.2, 0.26, "validity gate\n(can the model see the\ntarget's own defect?)", fc="#FFF1EA", ec=ORANGE)
    box(ax, 0.47, 0.08, 0.2, 0.26, "paired source-swap\nanalysis (E1)\nonly if gate = PASS", fc="#EAF2FC", ec=BLUE)
    box(ax, 0.74, 0.08, 0.22, 0.26, "id-level bootstrap,\nnoise proxy, standard\nmetrics, decision rule", fc=LIGHT)
    arrow(ax, 0.92, 0.58, 0.32, 0.34)
    arrow(ax, 0.405, 0.21, 0.465, 0.21); arrow(ax, 0.675, 0.21, 0.735, 0.21)
    ax.text(0.5, 0.97, "Every experiment uses the same pipeline; the protocol fixes each choice before scores exist",
            ha="center", fontsize=10, fontweight="bold")
    save(fig, "fig_pipeline.png")


def fig_detectors():
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2))
    specs = [("kNN memory bank", "single view",
              ["target patch feature", "nearest of 10% stored\nnormal patches", "score = 1 - max cos"], None),
             ("No-source predictor", "control",
              ["position + camera\nembeddings only", "4-layer transformer\n(width 384)", "linear head -> 768-d"], None),
             ("Unrestricted cross-view", "free output",
              ["queries: position +\ncamera embeddings", "cross-attention to\nsource tokens", "linear head -> any\n768-d vector"], "source"),
             ("Normal-prototype (proposed)", "restricted output",
              ["queries: position +\ncamera embeddings", "cross-attention to\nsource tokens", "softmax weights over\n2,048 normal prototypes"], "source")]
    for ax, (title, sub, rows, src) in zip(axes, specs):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ec = ORANGE if "proposed" in title else (BLUE if src else INK)
        ax.text(0.5, 0.97, title, ha="center", fontsize=10, fontweight="bold")
        ax.text(0.5, 0.90, sub, ha="center", fontsize=8.5, color=GREY)
        for k, r in enumerate(rows):
            y = 0.66 - k * 0.24
            box(ax, 0.12, y, 0.76, 0.17, r, fc=LIGHT if k else "white", ec=ec, fs=8.5)
            if k:
                arrow(ax, 0.5, y + 0.24 - 0.065, 0.5, y + 0.172)
        if src:
            box(ax, 0.62, 0.03, 0.36, 0.1, "source view\nfeatures", fc="#FFF1EA", ec=ORANGE, fs=8)
            arrow(ax, 0.80, 0.13, 0.80, 0.42, color=ORANGE)
        ax.text(0.5, 0.0 if not src else -0.06, "patch score = 1 - cos(pred, real)" if "kNN" not in title else "",
                ha="center", fontsize=8, color=GREY)
    fig.tight_layout()
    save(fig, "fig_detectors.png")


def fig_prototype_toy():
    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [2.5, 0.6], [1.2, 2.2], [-1.4, 1.6]])
    pts = np.concatenate([c + rng.normal(scale=0.35, size=(60, 2)) for c in centres])
    protos = np.concatenate([c + rng.normal(scale=0.25, size=(4, 2)) for c in centres])
    defect = np.array([3.4, 2.9])
    w = np.exp(-np.linalg.norm(protos - defect, axis=1) ** 2 / 1.0); w /= w.sum()
    proj = w @ protos
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(*pts.T, s=8, color=GREY, alpha=0.45, label="normal training features")
    ax.scatter(*protos.T, s=60, marker="D", color=BLUE, label="k-means prototypes")
    ax.scatter(*defect, s=120, marker="X", color=ORANGE, label="defect feature in the source")
    ax.scatter(*proj, s=110, marker="*", color=INK, label="best prototype mix (stays normal)")
    arrow(ax, defect[0] - 0.08, defect[1] - 0.08, proj[0] + 0.1, proj[1] + 0.1, color=INK, ls="--")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Illustration (toy 2-D data): the prototype output can only be\na weighted mix of normal prototypes", fontsize=10)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    save(fig, "fig_prototype_toy.png")


def fig_swap_design():
    fig, ax = canvas(10.5, 4.2)
    box(ax, 0.02, 0.62, 0.17, 0.22, "target view T\n(kept fixed)", fc="white", ec=INK, bold=True)
    box(ax, 0.02, 0.18, 0.17, 0.2, "source S_clean\n(defect not visible)", fc="#EAF2FC", ec=BLUE)
    box(ax, 0.22, 0.18, 0.17, 0.2, "source S_defective\n(defect visible)", fc="#FFF1EA", ec=ORANGE)
    box(ax, 0.46, 0.45, 0.17, 0.25, "same trained\npredictor", fc=LIGHT)
    arrow(ax, 0.19, 0.73, 0.455, 0.62); arrow(ax, 0.105, 0.38, 0.47, 0.5, color=BLUE); arrow(ax, 0.305, 0.38, 0.5, 0.46, color=ORANGE)
    box(ax, 0.68, 0.62, 0.31, 0.16, "a(T | S_clean)  and\na(T | S_defective)", fc="white")
    arrow(ax, 0.63, 0.6, 0.695, 0.68)
    box(ax, 0.70, 0.30, 0.27, 0.22, "Δ = a(T | S_def) - a(T | S_clean)\nminus camera-pair mean on\nnormal sets (adjustment)", fc=LIGHT)
    arrow(ax, 0.835, 0.62, 0.835, 0.525)
    ax.text(0.835, 0.17, "defective T: Δ < 0 means suppression\nclean T: Δ > 0 means false alarm\n"
            "compare |Δ| with the clean camera-swap noise proxy", ha="center", va="center", fontsize=9)
    ax.text(0.5, 0.96, "Paired source-swap test: one target, two sources, one model", ha="center", fontsize=10.5, fontweight="bold")
    save(fig, "fig_swap_design.png")


def fig_jepa():
    fig, ax = canvas(10.5, 4.0)
    g = np.zeros((8, 8)); g[1:4, 4:7] = 2; g[5:7, 1:3] = 2
    for i in range(8):
        for j in range(8):
            c = ORANGE if g[i, j] == 2 else LIGHT
            ax.add_patch(Rectangle((0.03 + j * 0.028, 0.72 - i * 0.07), 0.026, 0.065, fc=c, ec="white"))
    ax.text(0.14, 0.86, "image patches: context (grey)\nand hidden target blocks (orange)", ha="center", fontsize=8.5)
    box(ax, 0.32, 0.55, 0.16, 0.2, "context encoder\n(student)", fc=LIGHT)
    box(ax, 0.32, 0.12, 0.16, 0.2, "target encoder\n(EMA teacher)", fc="#EAF2FC", ec=BLUE)
    box(ax, 0.55, 0.55, 0.16, 0.2, "predictor\n(+ target positions)", fc=LIGHT)
    box(ax, 0.78, 0.33, 0.19, 0.24, "loss in FEATURE space:\npredicted vs teacher\nfeatures of hidden blocks", fc="#FFF1EA", ec=ORANGE)
    arrow(ax, 0.26, 0.6, 0.315, 0.65); arrow(ax, 0.26, 0.4, 0.315, 0.22, color=BLUE)
    arrow(ax, 0.485, 0.65, 0.545, 0.65); arrow(ax, 0.715, 0.62, 0.775, 0.52); arrow(ax, 0.485, 0.22, 0.775, 0.4, color=BLUE)
    ax.text(0.40, 0.04, "teacher weights = moving average of the student (no gradient)", ha="center", fontsize=8.5, color=GREY)
    ax.text(0.5, 0.97, "Joint-Embedding Predictive Architecture (JEPA): predict features of hidden parts, not pixels",
            ha="center", fontsize=10.5, fontweight="bold")
    save(fig, "fig_jepa.png")


def fig_copy_path():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, title, proto in [(axes[0], "L-unrestricted (B1): has a copy path", False),
                             (axes[1], "L-prototype (B1): no copy path possible", True)]:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.text(0.5, 0.96, title, ha="center", fontsize=10.5, fontweight="bold", color=BLUE if proto else ORANGE)
        box(ax, 0.03, 0.62, 0.25, 0.18, "aligned source\ntoken src[p]", fc="#FFF1EA", ec=ORANGE)
        box(ax, 0.38, 0.62, 0.26, 0.18, "query[p] = pos[p] +\ncam + W·src[p]", fc=LIGHT)
        box(ax, 0.38, 0.32, 0.26, 0.18, "decoder\n(cross-attention)", fc=LIGHT)
        arrow(ax, 0.28, 0.71, 0.375, 0.71); arrow(ax, 0.51, 0.62, 0.51, 0.505)
        if proto:
            box(ax, 0.70, 0.30, 0.28, 0.22, "softmax(head(h)/τ)\n· 2,048 normal\nprototypes", fc="#EAF2FC", ec=BLUE)
            arrow(ax, 0.645, 0.41, 0.695, 0.41)
            ax.text(0.5, 0.1, "the output is always a mix of normal features,\nso a defect cannot be copied through", ha="center", fontsize=9)
        else:
            box(ax, 0.70, 0.30, 0.28, 0.22, "pred[p] = U·src[p]\n+ head(h[p])\n(U starts as identity)", fc="#FFF1EA", ec=ORANGE)
            arrow(ax, 0.645, 0.41, 0.695, 0.41)
            arrow(ax, 0.155, 0.62, 0.78, 0.525, color=ORANGE, ls="--")
            ax.text(0.5, 0.1, "dashed path: the source token, including a defect,\ncan be copied straight into the prediction",
                    ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_copy_path.png")


def fig_p1_masking():
    rng = np.random.default_rng(1)
    obj = np.zeros((32, 32), bool); obj[5:28, 7:26] = True
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    blocks = np.zeros((32, 32))
    for _ in range(4):
        h, w = rng.integers(5, 9), rng.integers(5, 9); y, x = rng.integers(5, 28 - h), rng.integers(7, 26 - w)
        blocks[y:y + h, x:x + w] = 1
    tiles = np.zeros((32, 32))
    for ty in range(8):
        for tx in range(8):
            if ty % 2 == 0 and tx % 2 == 0:
                tiles[ty * 4:(ty + 1) * 4, tx * 4:(tx + 1) * 4] = 1
    for ax, m, t in [(axes[0], blocks, "training: 4 random blocks\n(5-15% of patches each)"),
                     (axes[1], tiles, "scoring pass 1 of 4: 4x4 tiles,\none parity pattern hidden"),
                     (axes[2], None, "after 4 passes every patch has\nbeen predicted exactly once")]:
        base = np.where(obj, 0.85, 1.0)
        rgb = np.stack([base] * 3, -1)
        if m is not None:
            rgb[m.astype(bool)] = matplotlib.colors.to_rgb(ORANGE)
        else:
            for k, (py, px) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
                for ty in range(8):
                    for tx in range(8):
                        if ty % 2 == py and tx % 2 == px:
                            rgb[ty * 4:(ty + 1) * 4, tx * 4:(tx + 1) * 4] = matplotlib.colors.to_rgb([ORANGE, BLUE, GREEN, "#9B6BD6"][k])
        ax.imshow(rgb, interpolation="nearest"); ax.set_title(t, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("P1 masked latent prediction on the 32 x 32 patch grid (grey = object, schematic)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_p1_masking.png")


# ---------------------------------------------------------------- data charts
def fig_gate():
    d = pd.read_csv(ROOT / "results/20261115T223822Z_riad-summary_fdc319/gate_by_dataset.csv")
    d = d[d.seed == 0]
    order = list(dict.fromkeys(d.dataset))
    models = [("knn", "kNN", INK), ("nosource", "no-source", GREY), ("unrestricted", "unrestricted", ORANGE), ("prototype", "prototype", BLUE)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (m, lab, col) in enumerate(models):
        s = d[d.model == m].set_index("dataset").reindex(order)
        y = np.arange(len(order)) + (k - 1.5) * 0.18
        ax.errorbar(s.within_set_diff, y, xerr=[s.within_set_diff - s.ci_lo, s.ci_hi - s.within_set_diff],
                    fmt="o", color=col, ms=5, capsize=2, label=lab)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(order)), order); ax.invert_yaxis()
    ax.set_xlabel("gate statistic: defect views minus defect-free views of the same capture set (score units)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Validity gate on Real-IAD, seed 0 (PASS = whole interval above 0)", fontsize=10)
    save(fig, "fig_gate.png")


def fig_auroc():
    # Numbers copied from docs/STATUS.md (R2 table and R1 table, DINOv2, own-source mean, seed 0).
    rows = {"audiojack 256": (0.868, 0.773, 0.755), "audiojack 512": (0.869, 0.780, 0.758),
            "wooden_beads": (0.923, 0.802, 0.793), "porcelain_doll": (0.874, 0.839, 0.825),
            "switch": (0.915, 0.750, 0.719), "mint": (0.799, 0.749, 0.727)}
    labs = list(rows); v = np.array(list(rows.values()))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(labs))
    for k, (lab, col) in enumerate([("kNN memory bank", INK), ("unrestricted cross-view", ORANGE), ("normal-prototype", BLUE)]):
        b = ax.bar(x + (k - 1) * 0.26, v[:, k], 0.25, color=col, label=lab)
        ax.bar_label(b, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, labs, fontsize=9); ax.set_ylim(0.5, 1.0); ax.set_ylabel("image AUROC")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig_auroc.png")


def fig_timeline():
    rows = []
    for line in (ROOT / "docs/LEDGER.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| `(\d{8})T\d{6}Z_([A-Za-z0-9.\-]+)_[0-9a-f]{6}` \| (\w+)", line)
        if m:
            rows.append(m.groups())
    d = pd.DataFrame(rows, columns=["day", "name", "status"])

    def fam(n):
        if n.startswith(("j1", "j2", "j3")):
            return "JEPA track (J1-J3)"
        if n.startswith("p1"):
            return "P1"
        if n.startswith(("b1", "b1q")):
            return "B1 / B1.4"
        if n.startswith("s1"):
            return "S1"
        if n.startswith(("riad", "realiad")):
            return "Real-IAD pipeline"
        return "M2AD pilot"
    d["family"] = d.name.map(fam)
    d["day"] = pd.to_datetime(d.day).dt.strftime("%d %b")
    t = d.pivot_table(index="day", columns="family", aggfunc="size", fill_value=0)
    cols = ["M2AD pilot", "Real-IAD pipeline", "S1", "JEPA track (J1-J3)", "P1", "B1 / B1.4"]
    t = t.reindex(columns=[c for c in cols if c in t.columns])
    colors = [GREY, BLUE, "#7FB3EE", ORANGE, GREEN, INK]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    t.plot.bar(stacked=True, ax=axes[0], color=colors[:len(t.columns)], width=0.7)
    axes[0].set_xlabel(""); axes[0].set_ylabel("runs started"); axes[0].set_ylim(0, t.sum(axis=1).max() * 1.08); axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(frameon=False, fontsize=8); axes[0].set_title(f"All {len(d)} ledger runs by start day (UTC)", fontsize=10)
    st = d.status.value_counts()
    b = axes[1].barh(st.index, st.values, color=[GREEN if s == "completed" else ORANGE for s in st.index])
    axes[1].bar_label(b, fontsize=8, padding=2); axes[1].set_xscale("log"); axes[1].set_title("run status", fontsize=10)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_timeline.png")
    print(st.to_dict(), len(d))


if __name__ == "__main__":
    for f in [fig_bg_audit, fig_capture_sets, fig_crop_pipeline, fig_patch_grid, fig_cases, fig_pipeline, fig_detectors,
              fig_prototype_toy, fig_swap_design, fig_jepa, fig_copy_path, fig_p1_masking, fig_gate, fig_auroc, fig_timeline]:
        f()
