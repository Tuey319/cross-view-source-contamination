"""EXPLORATORY (post hoc, not in PROTOCOL.md): do the scores respond to the target's defect at all?

  A. image level: normal specimens vs defect-free views of defective specimens vs defect views
  B. patch level: within each defective image, do defect patches score higher than the other patches?
  C. foreground: share of the top-10 patches on black background, and the same AUROCs with object-only scores
     (needs data/features/<feat>/fg_patch.npy: fraction of each 14 px patch with grey level > 40, uint8)

    python src/explore_sensitivity.py --runs runs/<knn or score run> ...
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import Scores, auroc, to_md
from common import FEAT, ROOT, Run, load_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--feat", default="Tube_dinov2_448")
ap.add_argument("--runs", nargs="+", required=True)
cfg = vars(ap.parse_args())
with Run("explore-sensitivity", cfg) as run:
    rows = load_manifest("Tube")
    m = np.load(FEAT / cfg["feat"] / "masks.npz"); mrow = {p: k for k, p in enumerate(m["paths"])}
    rng = np.random.default_rng(0)
    A, B, C = [], [], []
    fgall = np.load(FEAT / cfg["feat"] / "fg_patch.npy") > 127
    for rd in map(Path, cfg["runs"]):
        mt = json.loads((rd / "metrics.json").read_text()); name = f"{mt['mode']}_seed{mt.get('train_seed', 0)}"
        df = pd.read_csv(rd / "predictions" / "scores.csv", dtype={"src_view": str, "src_illum": str})
        sc = Scores(rows, df)
        a = sc.none if mt["mode"] in ("knn", "nosource") else sc.own_same[..., 0]  # standard setting
        G = sc.good; lab = np.repeat(sc.lab[..., None], 10, 2).astype(bool)
        g, nc, nd = a[G].ravel(), a[~G][~lab[~G]], a[~G][lab[~G]]
        sg, sn = a[G].mean((1, 2)), a[~G].mean((1, 2))
        z = lambda neg, pos: auroc(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
        A.append(dict(model=name, score_normal_specimens=g.mean(), score_clean_views_of_defective_specimens=nc.mean(),
                      score_defect_views=nd.mean(), auroc_cleanview_defective_vs_normal_specimen=z(g, nc),
                      auroc_defect_vs_clean_view_within_defective_specimens=z(nc, nd), auroc_specimen_level_mean_score=z(sg, sn)))
        maps = np.load(rd / "predictions" / "std_maps.npy").astype(np.float32); tgt = np.load(rd / "predictions" / "std_tgt.npy")
        f = fgall[tgt]; R = [rows[t] for t in tgt]
        bg = 1 - np.take_along_axis(f, np.argsort(-maps, 1)[:, :10], 1).mean()
        smax = np.where(f, maps, -1).max(1)
        gd = np.array(["/Good/" in x["specimen"] for x in R]); lb = np.array([x["image_anomaly"] for x in R])
        C.append(dict(model=name, top10_patches_on_background=bg, fg_max_auroc_all=auroc(lb, smax),
                      fg_max_auroc_defect_vs_clean_view_within_defective=z(smax[~gd & (lb == 0)], smax[~gd & (lb == 1)]),
                      fg_max_auroc_cleanview_defective_vs_normal_specimen=z(smax[gd], smax[~gd & (lb == 0)])))
        au, spec, top, det = [], [], [], []
        for n, t in enumerate(tgt):
            r = rows[t]
            if not r["image_anomaly"]:
                continue
            mp = m["mpatch"][mrow[r["mask_path"]]] > 0
            s = maps[n]; pos, neg = s[mp], s[~mp]
            au.append((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
            spec.append(r["specimen"]); det.append(r["detectable"]); top.append(mp[np.argsort(-s)[:10]].any())
        au, spec, top, det = map(np.array, (au, spec, top, det))
        sm = np.array([au[spec == s].mean() for s in np.unique(spec)])
        bs = [sm[rng.integers(len(sm), size=len(sm))].mean() for _ in range(2000)]
        B.append(dict(model=name, within_image_patch_auroc=sm.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                      detectable=au[det == 1].mean(), undetectable=au[det == 0].mean(), top10_patches_hit_defect=top.mean(), n_specimens=len(sm)))
    out = ROOT / "results" / run.id; out.mkdir(parents=True)
    for nm, d in (("exploratory_image_level", pd.DataFrame(A)), ("exploratory_patch_level", pd.DataFrame(B)), ("exploratory_foreground", pd.DataFrame(C))):
        d.to_csv(out / f"{nm}.csv", index=False); (out / f"{nm}.md").write_text(to_md(d), encoding="utf-8")
        print(f"\n## {nm}\n" + d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    run.save_json("metrics.json", dict(out=str(out)))
