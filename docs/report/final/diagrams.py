"""Schematic diagrams for the final report, drawn in one visual style.

Coordinates are in inches (the axes span the figure size with equal aspect), so the same font size
looks the same in every diagram. Colour by role: grey = data, ink = model, orange = source / defect,
blue = normal / prototype, green = analysis. Imported by make_figures.py.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

INK, BLUE, ORANGE, GREY, GREEN = "#172033", "#2A78D6", "#EB6834", "#8A8F99", "#2E9E6B"
MUTED = "#5A6275"


def board(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def node(ax, x, y, w, h, title, sub=None, color=INK, fill=None, badge=None, ts=10, ss=8.3, solid=False):
    """Rounded box with a bold title and an optional grey subtitle; tinted with its role colour."""
    face = color if solid else (fill or to_rgba(color, 0.07))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.09",
                                fc=face, ec=color, lw=1.4, zorder=2))
    tc = "white" if solid else INK
    if sub:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=ss, color="white" if solid else MUTED,
                zorder=3, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=tc,
                zorder=3, linespacing=1.15)
    if badge is not None:
        ax.add_patch(Circle((x + 0.02, y + h - 0.02), 0.15, fc=color, ec="white", lw=1.5, zorder=4))
        ax.text(x + 0.02, y + h - 0.02, str(badge), ha="center", va="center", fontsize=8, color="white",
                fontweight="bold", zorder=5)


def link(ax, p0, p1, color=INK, ls="-", conn="arc3", lw=1.4, label=None, lpos=0.5, loff=(0, 0.12), lcolor=None):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, zorder=1))
    if label:
        x = p0[0] + (p1[0] - p0[0]) * lpos + loff[0]
        y = p0[1] + (p1[1] - p0[1]) * lpos + loff[1]
        ax.text(x, y, label, ha="center", va="center", fontsize=8, color=lcolor or color, style="italic", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6))


def thumb(ax, img, x, y, s, color, label=None, sub=None):
    ax.imshow(img, extent=(x, x + s, y, y + s), zorder=2)
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=color, lw=2.2, zorder=3))
    if label:
        ax.text(x + s / 2, y - 0.13, label, ha="center", va="top", fontsize=8.5, fontweight="bold", color=color)
    if sub:
        ax.text(x + s / 2, y - 0.33, sub, ha="center", va="top", fontsize=7.8, color=MUTED)


# ------------------------------------------------------------------------------------------------
def pipeline(path):
    fig, ax = board(12, 4.3)
    ax.add_patch(FancyBboxPatch((0.08, 0.08), 11.84, 4.0, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec=GREY, lw=1, ls=(0, (4, 3))))
    ax.text(0.3, 3.86, "fixed in the registered protocol before any score of the test exists", fontsize=8.5,
            color=MUTED, style="italic", va="center")
    top = [("Images", "Real-IAD, M2AD", GREY), ("Object crop", "square box, 448 px", GREY),
           ("Frozen encoder", "DINOv2 or I-JEPA", INK), ("Patch features", "32 x 32 x 768", INK),
           ("Detectors", "kNN + 3 predictors", INK), ("Score matrix", "every target x source", INK)]
    w, h, g, y = 1.66, 0.95, 0.27, 2.55
    for k, (t, s, c) in enumerate(top):
        x = 0.3 + k * (w + g)
        node(ax, x, y, w, h, t, s, color=c, badge=k + 1)
        if k:
            link(ax, (x - g, y + h / 2), (x, y + h / 2))
    xr = 0.3 + 5 * (w + g)
    gx = xr - 0.55                                   # gate box sits under step 6, inside the dashed frame
    bot = [("Validity gate", "defect views score above\ndefect-free views?", ORANGE, gx, 2.3),
           ("Source-swap analysis", "camera-pair adjusted\npaired change Δ", BLUE, gx - 3.2, 2.3),
           ("Statistics and decision", "id bootstrap, noise proxy,\nregistered rule", GREEN, gx - 6.4, 2.3)]
    y2, h2 = 0.55, 1.15
    for k, (t, s, c, x, ww) in enumerate(bot):
        node(ax, x, y2, ww, h2, t, s, color=c, badge=7 + k)
    link(ax, (xr + w / 2, y), (xr + w / 2, y2 + h2))
    link(ax, (gx, y2 + h2 / 2), (gx - 0.9, y2 + h2 / 2), color=BLUE, label="PASS", loff=(0, 0.15))
    link(ax, (gx - 3.2, y2 + h2 / 2), (gx - 4.1, y2 + h2 / 2))
    ax.text(0.45, 1.12, "FAIL at step 7:\nstop, report the model as\n\"not a valid instrument\",\nno test-set tuning",
            fontsize=8.3, color=ORANGE, va="center", linespacing=1.25)
    fig.savefig(path); plt.close(fig)


def detectors(path):
    fig, ax = board(12, 4.9)
    cards = [("kNN memory bank", "single view (baseline)", INK, False,
              [("Target patch feature", None), ("Search the bank", "10% of normal patches"), ("Nearest neighbour", "score = 1 - max cos")]),
             ("No-source predictor", "control", GREY, False,
              [("Position + camera", "learned embeddings"), ("Transformer decoder", "4 layers, width 384"), ("Linear head", "any 768-d vector")]),
             ("Unrestricted cross-view", "free output", BLUE, True,
              [("Position + camera", "query tokens"), ("Cross-attention", "to the source tokens"), ("Linear head", "any 768-d vector")]),
             ("Normal-prototype", "proposed: restricted output", ORANGE, True,
              [("Position + camera", "query tokens"), ("Cross-attention", "to the source tokens"), ("Prototype mix", "softmax over 2,048")])]
    cw, gap = 2.8, 0.2
    for k, (title, sub, col, src, steps) in enumerate(cards):
        x = 0.1 + k * (cw + gap)
        ax.add_patch(FancyBboxPatch((x, 0.1), cw, 4.7, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=col, lw=1.4))
        ax.add_patch(FancyBboxPatch((x, 4.05), cw, 0.75, boxstyle="round,pad=0,rounding_size=0.12", fc=col, ec=col, lw=1.4))
        ax.add_patch(Rectangle((x, 4.05), cw, 0.2, fc=col, ec=col))
        ax.text(x + cw / 2, 4.52, title, ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        ax.text(x + cw / 2, 4.22, sub, ha="center", va="center", fontsize=8.2, color="white")
        nx, nw, nh = x + 0.15, 1.85, 0.78
        ys = [3.0, 1.85, 0.7]
        for j, (t, s) in enumerate(steps):
            node(ax, nx, ys[j], nw, nh, t, s, color=INK if j < 2 else col, ts=9, ss=7.8)
            if j:
                link(ax, (nx + nw / 2, ys[j - 1]), (nx + nw / 2, ys[j] + nh))
        sx, sw = x + 2.17, 0.5
        if src:
            node(ax, sx, 1.85, sw, 1.93, "", color=ORANGE)
            ax.text(sx + sw / 2, 2.8, "source view tokens", rotation=90, ha="center", va="center", fontsize=8.3,
                    fontweight="bold", color=ORANGE)
            link(ax, (sx, 2.24), (nx + nw, 2.24), color=ORANGE)
        else:
            ax.add_patch(FancyBboxPatch((sx, 1.85), sw, 1.93, boxstyle="round,pad=0,rounding_size=0.09",
                                        fc="none", ec=GREY, lw=1.1, ls=(0, (3, 2))))
            ax.text(sx + sw / 2, 2.8, "no source", rotation=90, ha="center", va="center", fontsize=8.3, color=GREY)
        ax.text(x + cw / 2, 0.36, "image score: top 1% of object patches", ha="center", fontsize=7.8, color=MUTED)
    fig.savefig(path); plt.close(fig)


def swap_design(path, ims):
    fig, ax = board(12, 4.6)
    s = 1.0
    rows = [(2.85, ims["C2"], BLUE, "source C2", "defect not visible", "a(T | S_clean)"),
            (0.75, ims["C3"], ORANGE, "source C3", "defect visible", "a(T | S_defective)")]
    for y, src, col, lab, sub, score in rows:
        thumb(ax, ims["C1"], 0.25, y, s, INK, "target C1", "kept fixed")
        ax.text(1.5, y + s / 2, "+", fontsize=16, ha="center", va="center", color=MUTED)
        thumb(ax, src, 1.75, y, s, col, lab, sub)
        node(ax, 3.35, y + 0.1, 1.9, 0.8, "Same trained", "predictor", color=INK)
        link(ax, (2.85, y + s / 2), (3.35, y + s / 2), color=col)
        node(ax, 5.65, y + 0.1, 1.95, 0.8, score, None, color=col, ts=9.5)
        link(ax, (5.25, y + s / 2), (5.65, y + s / 2))
    node(ax, 8.15, 0.85, 3.6, 2.9, "", color=GREEN)
    ax.text(9.95, 3.42, "Paired change", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(9.95, 2.9, r"$\Delta = a(T\,|\,S_{def}) - a(T\,|\,S_{clean})$", ha="center", va="center", fontsize=11)
    ax.text(9.95, 2.38, "minus the camera-pair mean on normal sets", ha="center", va="center", fontsize=8.3, color=MUTED)
    ax.plot([8.45, 11.45], [2.08, 2.08], color=to_rgba(GREEN, 0.5), lw=1)
    ax.text(9.95, 1.78, "defective target: Δ < 0 means suppression", ha="center", va="center", fontsize=8.5, color=ORANGE)
    ax.text(9.95, 1.46, "clean target: Δ > 0 means false alarm", ha="center", va="center", fontsize=8.5, color=ORANGE)
    ax.text(9.95, 1.1, "material only if the interval excludes 0 and\n|Δ| is larger than the clean camera-swap noise proxy",
            ha="center", va="center", fontsize=7.6, color=MUTED)
    link(ax, (7.6, 3.35), (8.15, 3.35), color=BLUE)
    link(ax, (7.6, 1.25), (8.15, 1.25), color=ORANGE)
    fig.savefig(path); plt.close(fig)


def jepa(path, crop):
    fig, ax = board(12, 4.1)
    s = 2.9
    x0, y0 = 0.25, 0.75
    ax.imshow(crop, extent=(x0, x0 + s, y0, y0 + s), zorder=1)
    n = 8
    hidden = {(3, 4), (3, 5), (3, 6), (4, 4), (4, 5), (4, 6), (4, 1), (4, 2), (5, 1), (5, 2)}
    for i in range(n):
        for j in range(n):
            px, py = x0 + j * s / n, y0 + s - (i + 1) * s / n
            hid = (i, j) in hidden
            ax.add_patch(Rectangle((px, py), s / n, s / n, fc=to_rgba(ORANGE, 0.72) if hid else "none",
                                   ec=to_rgba(INK, 0.35), lw=0.6, zorder=2))
    ax.text(x0 + s / 2, y0 - 0.2, "visible context + hidden target blocks (orange)", ha="center", va="top",
            fontsize=8.3, color=MUTED)
    node(ax, 4.0, 2.65, 2.1, 0.95, "Context encoder", "student, sees context", color=INK)
    node(ax, 4.0, 0.55, 2.1, 0.95, "Target encoder", "EMA teacher, full image", color=BLUE)
    node(ax, 6.85, 2.65, 2.0, 0.95, "Predictor", "+ target positions", color=INK)
    node(ax, 9.6, 1.45, 2.2, 1.3, "Loss in feature space", "predicted vs teacher\nfeatures of hidden blocks", color=ORANGE)
    link(ax, (x0 + s, 3.1), (4.0, 3.1), label="visible patches", loff=(0, 0.16))
    link(ax, (x0 + s, 1.0), (4.0, 1.0), color=BLUE, label="all patches", loff=(0, 0.16))
    link(ax, (6.1, 3.12), (6.85, 3.12))
    link(ax, (8.85, 3.12), (10.7, 2.75), color=INK, conn="angle3,angleA=0,angleB=90")
    link(ax, (6.1, 1.0), (10.7, 1.45), color=BLUE, conn="angle3,angleA=0,angleB=90")
    link(ax, (5.05, 2.65), (5.05, 1.5), color=GREY, ls=(0, (3, 2)), label="EMA of weights\n(no gradient)",
         loff=(0.62, 0), lcolor=MUTED)
    fig.savefig(path); plt.close(fig)


def copy_path(path):
    fig, ax = board(12, 4.4)
    ax.plot([6, 6], [0.25, 4.2], color="#D9D6CC", lw=1.2)
    for k, proto in enumerate([False, True]):
        ox = 0.15 + k * 6.0
        col = BLUE if proto else ORANGE
        ax.text(ox + 2.85, 4.1, "B1 prototype predictor" if proto else "B1 unrestricted predictor", ha="center",
                fontsize=10.5, fontweight="bold", color=col)
        ax.text(ox + 2.85, 3.8, "no copy path is possible" if proto else "has a copy path", ha="center",
                fontsize=8.5, color=MUTED)
        node(ax, ox, 2.35, 1.55, 0.95, "Source token", "aligned, src[p]", color=ORANGE)
        node(ax, ox + 2.05, 2.35, 1.6, 0.95, "Query", "pos + cam + W·src[p]", color=INK, ss=7.6)
        node(ax, ox + 2.05, 0.8, 1.6, 0.95, "Decoder", "cross-attention", color=INK)
        link(ax, (ox + 1.55, 2.82), (ox + 2.05, 2.82))
        link(ax, (ox + 2.85, 2.35), (ox + 2.85, 1.75))
        if proto:
            node(ax, ox + 4.1, 0.8, 1.55, 0.95, "Prototype mix", "softmax(h/τ)·C", color=BLUE)
            link(ax, (ox + 3.65, 1.27), (ox + 4.1, 1.27))
            for j, v in enumerate([0.15, 0.55, 0.25, 0.9, 0.35, 0.2]):
                ax.add_patch(Rectangle((ox + 4.3 + j * 0.2, 1.95), 0.14, v * 0.55, fc=to_rgba(BLUE, 0.6), ec="none"))
            ax.text(ox + 4.88, 2.7, "weights over 2,048\nnormal prototypes", ha="center", fontsize=7.8, color=MUTED)
            ax.text(ox + 2.85, 0.35, "the output is always a mix of normal features,\nso a defect cannot be copied through",
                    ha="center", va="center", fontsize=8.3, color=INK)
        else:
            node(ax, ox + 4.1, 0.8, 1.55, 0.95, "Output", "U·src[p] + head(h[p])", color=ORANGE, ss=7.6)
            link(ax, (ox + 3.65, 1.27), (ox + 4.1, 1.27))
            ax.plot([ox + 0.78, ox + 0.78, ox + 4.88], [2.35, 2.02, 2.02], color=ORANGE, lw=1.8, ls=(0, (4, 2)), zorder=1)
            link(ax, (ox + 4.88, 2.02), (ox + 4.88, 1.75), color=ORANGE, lw=1.8)
            ax.text(ox + 4.25, 2.2, "copy path (U starts as identity)", ha="center", fontsize=8.3, color=ORANGE,
                    style="italic", bbox=dict(fc="white", ec="none", pad=0.5))
            ax.text(ox + 2.85, 0.35, "a defect in the aligned source token can go\nstraight into the prediction",
                    ha="center", va="center", fontsize=8.3, color=INK)
    fig.savefig(path); plt.close(fig)


def patch_grid(path, crop):
    fig, ax = board(12, 4.6)
    s = 4.2
    x0, y0 = 0.2, 0.2
    ax.imshow(crop, extent=(x0, x0 + s, y0, y0 + s), zorder=1)
    for k in range(33):
        ax.plot([x0 + k * s / 32] * 2, [y0, y0 + s], color="white", lw=0.35, alpha=0.85, zorder=2)
        ax.plot([x0, x0 + s], [y0 + k * s / 32] * 2, color="white", lw=0.35, alpha=0.85, zorder=2)
    r, c = 13, 9
    px, py = x0 + c * s / 32, y0 + s - (r + 1) * s / 32
    ax.add_patch(Rectangle((px, py), s / 32, s / 32, fill=False, ec=BLUE, lw=2.2, zorder=3))
    ax.text(x0 + s / 2, y0 + s + 0.12, "448 x 448 crop = 32 x 32 patches of 14 x 14 px", ha="center", fontsize=8.8,
            color=MUTED)
    node(ax, 5.0, 2.55, 1.9, 1.0, "One patch", "14 x 14 x 3 pixels", color=BLUE)
    link(ax, (px + s / 32, py + s / 64), (5.0, 3.05), color=BLUE, conn="angle3,angleA=0,angleB=90")
    node(ax, 7.5, 2.4, 2.1, 1.3, "ViT-B/14 encoder", "12 transformer blocks,\nself-attention over\nall 1,024 patches", color=INK)
    link(ax, (6.9, 3.05), (7.5, 3.05))
    vec = np.random.default_rng(0).normal(size=(16, 1))
    ax.imshow(vec, extent=(10.3, 10.55, 2.25, 3.85), cmap="coolwarm", aspect="auto", zorder=2)
    ax.add_patch(Rectangle((10.3, 2.25), 0.25, 1.6, fill=False, ec=INK, lw=1))
    ax.text(10.75, 3.05, "768-d\nfeature\n(token)", fontsize=8.5, va="center")
    link(ax, (9.6, 3.05), (10.25, 3.05))
    ax.text(5.0, 1.35, "Every image becomes a 32 x 32 x 768 grid of features. The detectors in this\n"
            "project work only on this grid, never on raw pixels, and patch scores are\ncosine distances "
            "between feature vectors.", fontsize=8.8, va="center", color=INK, linespacing=1.4)
    fig.savefig(path); plt.close(fig)
