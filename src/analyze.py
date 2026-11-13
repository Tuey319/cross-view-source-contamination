"""Paired, specimen-level analysis of source-swap scores (see docs/PROTOCOL.md).

    python src/analyze.py --feat Tube_dinov2_448 --runs runs/<score run> runs/<score run> ...

Writes results/<analysis run id>/: summary tables (csv + md), per-pair deltas, figures. Everything is
recomputed from the saved scores.csv / std_maps.npy of the listed scoring runs.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from common import FEAT, ILLUMS, ROOT, VIEWS, Run, load_manifest

EPS, NBOOT = 1e-6, 2000
COL = {"unrestricted": "#2a78d6", "prototype": "#eb6834", "nosource": "#1baf7a", "knn": "#52514e"}
NAME = {"unrestricted": "Unrestricted cross-view", "prototype": "Normal-prototype", "nosource": "No-source predictor", "knn": "kNN memory bank"}


class Scores:
    """Dense tensors over (test specimen, target view, target illum[, neighbour dir, source illum])."""
    def __init__(self, rows, df=None, key="score"):
        test = [r for r in rows if r["split"] == "test"]
        self.specs = sorted({r["specimen"] for r in test})
        sp = {s: k for k, s in enumerate(self.specs)}
        S = len(self.specs)
        self.good = np.array(["/Good/" in s for s in self.specs])
        self.pos = {r["idx"]: (sp[r["specimen"]], VIEWS.index(r["view"]), ILLUMS.index(r["illum"])) for r in test}
        self.lab = np.zeros((S, 12), int); self.det = np.full((S, 12, 10), -1)
        for r in test:
            s, v, i = self.pos[r["idx"]]
            self.lab[s, v] = r["image_anomaly"]; self.det[s, v, i] = r["detectable"]
        if df is None:
            return
        P = np.array([self.pos[t] for t in df["tgt"]])
        val = df[key].to_numpy()
        self.none = np.full((S, 12, 10), np.nan); self.own = np.full((S, 12, 10, 2, 10), np.nan)
        acc = {k: [np.zeros((S, 12, 10, 2)), np.zeros((S, 12, 10, 2))] for k in ("xspec", "unrel", "synth")}
        kind = df["kind"].to_numpy()
        m = kind == "none"; self.none[P[m, 0], P[m, 1], P[m, 2]] = val[m]
        sv = df["src_view"].map(lambda x: VIEWS.index(f"{int(x):03d}") if str(x) not in ("", "nan") else 0).to_numpy()
        si = df["src_illum"].map(lambda x: int(x) - 1 if str(x) not in ("", "nan") else 0).to_numpy()
        d = (sv == (P[:, 1] + 1) % 12).astype(int)  # 0: source at -30 deg, 1: source at +30 deg
        m = kind == "own"; self.own[P[m, 0], P[m, 1], P[m, 2], d[m], si[m]] = val[m]
        for k, (a, n) in acc.items():
            m = kind == k
            dd = d[m] if k != "unrel" else np.zeros(m.sum(), int)
            np.add.at(a, (P[m, 0], P[m, 1], P[m, 2], dd), val[m]); np.add.at(n, (P[m, 0], P[m, 1], P[m, 2], dd), 1)
        with np.errstate(invalid="ignore"):
            self.xspec, self.synth = (acc[k][0] / acc[k][1] for k in ("xspec", "synth"))
            self.unrel = (acc["unrel"][0] / acc["unrel"][1])[..., 0]
        ii = np.arange(10)
        self.own_same = self.own[:, :, ii, :, ii].transpose(1, 2, 0, 3)  # [S, 12, 10, 2] source illum == target illum

    def src_status(self):
        """[S, 12 target views, 2 dirs, 10 source illums] -> 0 clean, 1 defective & detectable, 2 defective undetectable."""
        out = np.zeros((len(self.specs), 12, 2, 10), int)
        for d, off in enumerate((-1, 1)):
            sv = (np.arange(12) + off) % 12
            a, dt = self.lab[:, sv], self.det[:, sv]
            out[:, :, d] = np.where(a[..., None] == 0, 0, np.where(dt == 1, 1, 2))
        return out

    def tgt_status(self):
        """[S, 12, 10] -> 'normal' / 'def' / 'undet' for the target image."""
        return np.where(self.lab[..., None] == 0, "normal", np.where(self.det == 1, "def", "undet"))


def build_pairs(sc, mk):
    """All swap pairs for one model. Returns (DataFrame, control matrix [n_pairs, n_good] with NaN rows for E4)."""
    st, tg, G = sc.src_status(), sc.tgt_status(), np.flatnonzero(sc.good)
    rec, ctrl = [], []
    def add(exp, s, v, i, d, a_c, a_d, c, m_c=np.nan, m_d=np.nan):
        rec.append(dict(exp=exp, specimen=sc.specs[s], spec_good=bool(sc.good[s]), view=VIEWS[v], illum=ILLUMS[i], dir=d,
                        tgt=tg[s, v, i], a_clean=a_c, a_def=a_d, delta=a_d - a_c, in_clean=m_c, in_def=m_d))
        ctrl.append(c)
    nanc = np.full(len(G), np.nan)
    O, M = sc.own, mk.own
    for s in range(len(sc.specs)):
        for v in range(12):
            for i in range(10):
                if tg[s, v, i] == "undet":
                    continue
                if not sc.good[s]:
                    # E1 view swap: exactly one neighbour (same illum) shows a detectable defect, the other is clean
                    a, b = st[s, v, 0, i], st[s, v, 1, i]
                    if {a, b} == {0, 1}:
                        dd, dc = (1, 0) if b == 1 else (0, 1)
                        add("E1_view", s, v, i, dd, O[s, v, i, dc, i], O[s, v, i, dd, i], O[G, v, i, dd, i] - O[G, v, i, dc, i],
                            M[s, v, i, dc, i], M[s, v, i, dd, i])
                    for d in (0, 1):
                        det, und = st[s, v, d] == 1, st[s, v, d] == 2
                        # E2 illumination-detectability swap: same defective source view, detectable vs undetectable illuminations
                        if det.any() and und.any():
                            add("E2_illum", s, v, i, d, O[s, v, i, d, und].mean(), O[s, v, i, d, det].mean(),
                                O[G, v, i, d][:, det].mean(1) - O[G, v, i, d][:, und].mean(1), M[s, v, i, d, und].mean(), M[s, v, i, d, det].mean())
                        # E3 cross-specimen swap: own defective neighbour vs the same view from other normal specimens
                        if st[s, v, d, i] == 1:
                            add("E3_xspec", s, v, i, d, sc.xspec[s, v, i, d], O[s, v, i, d, i], O[G, v, i, d, i] - sc.xspec[G, v, i, d],
                                mk.xspec[s, v, i, d], M[s, v, i, d, i])
                    for d in (0, 1):  # E3 reference: own CLEAN neighbour vs other normal specimens, in a defective specimen
                        if st[s, v, d, i] == 0:
                            add("E3ref_cleanown", s, v, i, d, sc.xspec[s, v, i, d], O[s, v, i, d, i], O[G, v, i, d, i] - sc.xspec[G, v, i, d],
                                mk.xspec[s, v, i, d], M[s, v, i, d, i])
                for d in (0, 1):  # E4 synthetic exact swap on a clean real source
                    if st[s, v, d, i] == 0 and not np.isnan(sc.synth[s, v, i, d]):
                        add("E4_synth", s, v, i, d, O[s, v, i, d, i], sc.synth[s, v, i, d], nanc, M[s, v, i, d, i], mk.synth[s, v, i, d])
    return pd.DataFrame(rec), np.array(ctrl)


def boot_summary(df, ctrl, rng):
    """Specimen-level mean of (delta - control mean) with a joint specimen bootstrap."""
    has_c = not np.isnan(ctrl).all()
    spec, inv = np.unique(df["specimen"].to_numpy(), return_inverse=True)
    n = np.bincount(inv).astype(float)
    def spec_means(x):
        return np.bincount(inv, weights=x) / n
    delta = df["delta"].to_numpy()
    cm = ctrl.mean(1) if has_c else np.zeros(len(df))
    sm = spec_means(delta - cm)
    bs = np.empty(NBOOT)
    for b in range(NBOOT):
        c = ctrl[:, rng.integers(ctrl.shape[1], size=ctrl.shape[1])].mean(1) if has_c else 0.0
        bs[b] = spec_means(delta - c)[rng.integers(len(spec), size=len(spec))].mean()
    ratio = delta / (df["a_clean"].to_numpy() + EPS)
    inm = (df["in_def"] - df["in_clean"]).to_numpy()
    return dict(n_spec=len(spec), n_pairs=len(df), delta_raw=delta.mean(), ctrl_mean=cm.mean() if has_c else np.nan,
                ctrl_spec_sd=ctrl.mean(0).std(ddof=1) if has_c else np.nan,  # spread of the control across normal specimens
                effect=sm.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                wilcoxon_p=stats.wilcoxon(sm).pvalue if len(sm) >= 6 and np.any(sm != 0) else np.nan,
                frac_spec_negative=(sm < 0).mean(), ratio_median=np.median(ratio), a_clean_mean=df["a_clean"].mean(),
                a_clean_min=df["a_clean"].min(), inmask_delta_raw=np.nanmean(inm) if np.isfinite(inm).any() else np.nan), spec, sm


def auroc(y, s):
    return (stats.rankdata(s)[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))


def image_auroc(sc, arr, rng, nb=500):
    """arr [S,12,10]; label = defect visible in that view. Specimen bootstrap CI."""
    y = np.repeat(sc.lab[..., None], 10, 2)
    S = len(sc.specs); bs = []
    for _ in range(nb):
        k = rng.integers(S, size=S)
        if 0 < y[k].sum() < y[k].size: bs.append(auroc(y[k].ravel(), arr[k].ravel()))
    return auroc(y.ravel(), arr.ravel()), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pixel_metrics(rows, fdir, run_dir, fpr_max=0.3):
    """Pixel AUROC and AUPRO at 128 px from the saved standard-setting patch maps."""
    import torch, torch.nn.functional as F
    maps = torch.from_numpy(np.load(run_dir / "predictions" / "std_maps.npy").astype(np.float32))
    tgt = np.load(run_dir / "predictions" / "std_tgt.npy")
    g = int(maps.shape[1] ** 0.5)
    up = F.interpolate(maps.view(-1, 1, g, g), size=128, mode="bilinear", align_corners=False)[:, 0].numpy()
    m = np.load(fdir / "masks.npz"); mrow = {p: k for k, p in enumerate(m["paths"])}
    gt = np.zeros((len(tgt), 128, 128), bool)
    for n, t in enumerate(tgt):
        r = rows[t]
        if r["image_anomaly"]:
            gt[n] = m["m256"][mrow[r["mask_path"]]].reshape(128, 2, 128, 2).max((1, 3)) > 0
    neg = np.sort(up[~gt]); pos = up[gt]
    # pixel AUROC via ranks of positives within negatives
    au = (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / 2 / len(neg)
    thr = neg[np.clip((len(neg) * (1 - np.linspace(0, fpr_max, 200))).astype(int), 0, len(neg) - 1)]  # FPR 0..fpr_max
    pro = np.zeros(len(thr)); nreg = 0
    for n in np.flatnonzero(gt.any((1, 2))):
        lab, k = ndimage.label(gt[n])
        for q in range(1, k + 1):
            v = np.sort(up[n][lab == q]); pro += 1 - np.searchsorted(v, thr, "left") / len(v); nreg += 1
    pro /= nreg
    return au, np.trapezoid(pro, np.linspace(0, fpr_max, 200)) / fpr_max, nreg


def figures(summ, spec_means, noise, aur, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": "#52514e", "xtick.color": "#898781", "ytick.color": "#52514e",
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    panels = [(e, t) for e in ("E1_view", "E2_illum", "E3_xspec", "E4_synth") for t in ("def", "normal")]
    title = {"E1_view": "E1 view swap", "E2_illum": "E2 illumination swap", "E3_xspec": "E3 cross-specimen swap", "E4_synth": "E4 synthetic swap"}
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=False)
    rng = np.random.default_rng(0)
    for (e, t), ax in zip(panels, axes.T.ravel()):
        sub = summ[(summ.exp == e) & (summ.tgt == t) & (summ.seed == "avg")]
        for y, (_, r) in enumerate(sub.iterrows()):
            sm = spec_means[(r.model, "avg", e, t)]
            ax.scatter(sm, y + rng.uniform(-0.18, 0.18, len(sm)), s=9, color=COL[r.model], alpha=0.35, linewidths=0)
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color="#0b0b0b", lw=2); ax.scatter([r.effect], [y], s=40, color=COL[r.model], edgecolor="#fcfcfb", linewidths=2, zorder=3)
            nz = noise[(noise.model == r.model) & (noise.seed == "avg")].illum_swap_abs_mean.iloc[0]
            ax.plot([-nz, nz], [y - 0.38, y - 0.38], color="#898781", lw=1)
        ax.axvline(0, color="#c3c2b7", lw=1)
        ax.set_yticks(range(len(sub))); ax.set_yticklabels([NAME[m] for m in sub.model] if e == "E1_view" else [])
        ax.set_ylim(-0.7, max(len(sub), 1) - 0.4)
        ax.set_title(f"{title[e]}\ntarget {'defective' if t == 'def' else 'normal'}, n={int(sub.n_spec.iloc[0]) if len(sub) else 0} specimens", fontsize=9, color="#0b0b0b", loc="left")
        ax.grid(axis="x", color="#e1e0d9", lw=0.5)
    fig.supxlabel("Change in target anomaly score, defective minus clean source (control-adjusted for E1 to E3)\n"
                  "dot = specimen mean, large dot + bar = mean with 95% specimen-bootstrap interval, grey tick line = ± clean illumination-swap noise proxy", fontsize=8, color="#52514e")
    fig.suptitle("PILOT (M2AD Tube, DINOv2): effect of a defective source on a fixed target", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig_swap_effects.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    conds = ["own -30", "own +30", "other specimen", "unrelated", "no source"]
    a = aur[aur.seed == "avg"]
    for k, mname in enumerate([m for m in ("unrestricted", "prototype", "nosource", "knn") if m in set(a.model)]):
        s = a[a.model == mname]
        xs = [conds.index(c) + (k - 1.5) * 0.12 for c in s.source]
        ax.errorbar(xs, s.auroc, yerr=[s.auroc - s.ci_lo, s.ci_hi - s.auroc], fmt="o", ms=6, color=COL[mname], ecolor="#898781", elinewidth=1, label=NAME[mname], markeredgecolor="#fcfcfb")
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds); ax.set_ylabel("Image AUROC"); ax.grid(axis="y", color="#e1e0d9", lw=0.5)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax.set_title("PILOT: image AUROC by source condition (95% specimen-bootstrap interval)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_auroc_by_source.png", dpi=170); plt.close(fig)


def to_md(d):
    f = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
    lines = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(map(f, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="Tube_dinov2_448")
    ap.add_argument("--runs", nargs="+", required=True)
    cfg = vars(ap.parse_args())
    with Run("analyze", cfg) as run:
        out = ROOT / "results" / run.id; out.mkdir(parents=True)
        fdir = FEAT / cfg["feat"]
        rows = load_manifest(json.loads((fdir / "meta.json").read_text())["category"])
        rng = np.random.default_rng(0)
        loaded = {}
        for rd in map(Path, cfg["runs"]):
            mt = json.loads((rd / "metrics.json").read_text())
            df = pd.read_csv(rd / "predictions" / "scores.csv", dtype={"src_view": str, "src_illum": str})
            loaded[(mt["mode"], str(mt.get("train_seed", 0)))] = (rd, Scores(rows, df, "score"), Scores(rows, df, "score_inmask"))
        # seed-averaged pseudo-run per model (average of scores over training seeds)
        for mode in {m for m, _ in loaded}:
            ks = [k for k in loaded if k[0] == mode]
            a, b = Scores(rows), Scores(rows)
            for name in ("none", "own", "own_same", "xspec", "synth", "unrel"):
                for tgt_obj, j in ((a, 1), (b, 2)):
                    if hasattr(loaded[ks[0]][j], name):
                        setattr(tgt_obj, name, np.mean([getattr(loaded[k][j], name) for k in ks], 0))
            loaded[(mode, "avg")] = (None, a, b)
        summ, noise, aur, pix, spec_means = [], [], [], [], {}
        for (mode, seed), (rd, sc, mk) in sorted(loaded.items()):
            print("==", mode, seed)
            conds = {"no source": sc.none}
            if mode in ("unrestricted", "prototype"):
                conds = {"own -30": sc.own_same[..., 0], "own +30": sc.own_same[..., 1], "other specimen": sc.xspec.mean(-1),
                         "unrelated": sc.unrel, "no source": sc.none}
            for cname, arr in conds.items():
                au, lo, hi = image_auroc(sc, arr, rng)
                aur.append(dict(model=mode, seed=seed, source=cname, auroc=au, ci_lo=lo, ci_hi=hi))
            if rd is not None:
                pa, pro, nreg = pixel_metrics(rows, fdir, rd)
                pix.append(dict(model=mode, seed=seed, setting="own -30, same illumination" if mode in ("unrestricted", "prototype") else "no source",
                                pixel_auroc=pa, aupro_fpr30=pro, n_regions=nreg, run=rd.name))
            if mode not in ("unrestricted", "prototype"):
                continue
            G = sc.good
            ill = sc.own[G] - sc.own_same[G][..., None]  # change when only the clean source's illumination changes
            off = ~np.eye(10, dtype=bool)[None, None, :, None, :] & np.ones_like(ill, bool)
            xs = sc.xspec[G] - sc.own_same[G]
            noise.append(dict(model=mode, seed=seed, illum_swap_abs_mean=np.abs(ill[off]).mean(), illum_swap_sd=ill[off].std(),
                              illum_swap_spec_abs_mean=np.nanmean(np.abs(np.where(off, ill, np.nan)), axis=(1, 2, 3, 4)).mean(),
                              xspec_swap_mean=xs.mean(), xspec_swap_abs_mean=np.abs(xs).mean(), xspec_swap_sd=xs.std(),
                              score_normal_mean=sc.own_same[G].mean(), score_normal_sd=sc.own_same[G].std()))
            pairs, ctrl = build_pairs(sc, mk)
            pairs.insert(0, "seed", seed); pairs.insert(0, "model", mode)
            pairs.to_csv(out / f"pairs_{mode}_seed{seed}.csv", index=False)
            for (e, t), sub in pairs.groupby(["exp", "tgt"]):
                # E4 on normal targets: split normal specimens from clean views of defective specimens
                groups = [(t, sub)] if not (e == "E4_synth" and t == "normal") else [("normal", sub[sub.spec_good]), ("normal_in_defective_specimen", sub[~sub.spec_good])]
                for tt, ss in groups:
                    if len(ss) == 0: continue
                    res, spec, sm = boot_summary(ss, ctrl[ss.index.to_numpy()], rng)
                    summ.append(dict(model=mode, seed=seed, exp=e, tgt=tt, measure="DSS=-ratio" if t == "def" else "FAS=ratio", **res))
                    spec_means[(mode, seed, e, tt)] = sm
        summ, noise, aur, pix = map(pd.DataFrame, (summ, noise, aur, pix))
        for name, d in (("swap_summary", summ), ("noise_proxies", noise), ("image_auroc", aur), ("pixel_metrics", pix)):
            d.to_csv(out / f"{name}.csv", index=False)
            (out / f"{name}.md").write_text(to_md(d), encoding="utf-8")
            print(f"\n## {name}\n" + d.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        if len(summ):
            figures(summ, spec_means, noise, aur, out)
        run.save_json("metrics.json", dict(out=str(out), inputs=cfg["runs"]))


if __name__ == "__main__":
    main()
