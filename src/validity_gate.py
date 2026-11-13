"""Validity gate (PROTOCOL.md V2.2): does a method's image score respond to the target's own defect
WITHIN a defective specimen? Must pass before its swap results are interpreted.

Standard setting: own neighbour source at -30 degrees, same illumination (source-free methods: no source).
Gate statistic per defective specimen: mean score of views with a detectable defect minus mean score of
defect-free views. Pass = 95% specimen-bootstrap interval of the mean difference lies above zero.

    python src/validity_gate.py --runs runs/<knn or score run> ...
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import Scores, auroc, to_md
from common import ROOT, Run, load_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--key", default="score", help="score (primary) | score_max | score_mean")
cfg = vars(ap.parse_args())
with Run("validity-gate", cfg) as run:
    rows = load_manifest("Tube")
    rng = np.random.default_rng(0)
    out = []
    for rd in map(Path, cfg["runs"]):
        mt = json.loads((rd / "metrics.json").read_text())
        feat = json.loads((rd / "run.json").read_text())["config"].get("feat")
        df = pd.read_csv(rd / "predictions" / "scores.csv", dtype={"src_view": str, "src_illum": str})
        sc = Scores(rows, df, cfg["key"])
        a = sc.none if mt["mode"] in ("knn", "nosource") else sc.own_same[..., 0]
        tg = sc.tgt_status()  # 'normal' / 'def' / 'undet' per (specimen, view, illum)
        diffs, pos, neg = [], [], []
        for s in np.flatnonzero(~sc.good):
            d, c = a[s][tg[s] == "def"], a[s][tg[s] == "normal"]
            pos.append(d); neg.append(c)
            if len(d) and len(c):
                diffs.append(d.mean() - c.mean())
        diffs = np.array(diffs); pos, neg = np.concatenate(pos), np.concatenate(neg)
        bs = [diffs[rng.integers(len(diffs), size=len(diffs))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        g = a[sc.good].ravel()
        out.append(dict(model=mt["mode"], seed=mt.get("train_seed", 0), feat=feat, score=cfg["key"], n_specimens=len(diffs),
                        within_specimen_diff=diffs.mean(), ci_lo=lo, ci_hi=hi, frac_specimens_positive=(diffs > 0).mean(),
                        auroc_defect_vs_clean_view_within_defective=auroc(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]),
                        auroc_cleanview_defective_vs_normal_specimen=auroc(np.r_[np.zeros(len(g)), np.ones(len(neg))], np.r_[g, neg]),
                        gate="PASS" if lo > 0 else "FAIL", run=rd.name))
    d = pd.DataFrame(out)
    res = ROOT / "results" / run.id; res.mkdir(parents=True)
    d.to_csv(res / "validity_gate.csv", index=False); (res / "validity_gate.md").write_text(to_md(d), encoding="utf-8")
    print(d.drop(columns="run").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    run.save_json("metrics.json", dict(out=str(res), gates={f"{r['model']}_seed{r['seed']}": r["gate"] for r in out}))
