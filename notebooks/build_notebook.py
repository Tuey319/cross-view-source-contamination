import sys
import nbformat as nbf

md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())
C = []
C.append(md('''
# Source-swap pilot — M2AD Tube, DINOv2, protocol v2 (PILOT, no performance claims)

This notebook **drives** the pipeline in `src/` and displays its saved outputs. The scripts stay the single source of truth, so every run still gets a unique run directory, config, git state and log under `runs/`.

- Read `docs/STATUS.md` for the findings and limits, `docs/PROTOCOL.md` for definitions (version 2 = object crop, object-only scores, validity gate).
- `FEAT` selects the protocol: `Tube_dinov2_448crop` (v2, default) or `Tube_dinov2_448` (v1, full frame; its predictors failed the validity gate).
- Heavy stages are switched off by default (`RUN_* = False`). With all flags off the notebook only reads existing results and runs in under a minute.
- Approximate cost on an 8 GB GPU: download 16.7 GB; features 5 min; prep 10 min; each predictor 15 to 30 min; each scoring run 15 to 25 min; analysis 10 to 40 min.
'''))
C.append(code('''
import json, os, shlex, subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
os.chdir(ROOT)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format)

# switches for the heavy stages
FEAT = "Tube_dinov2_448crop"          # protocol v2; "Tube_dinov2_448" = protocol v1
CROP = FEAT.endswith("crop")
RUN_DOWNLOAD = RUN_EXTRACT = RUN_PREP = RUN_KNN = RUN_TRAIN = RUN_SCORE = RUN_GATE = RUN_ANALYZE = False
SEEDS = [0, 1, 2]

def sh(cmd):
    """Run a pipeline command from the repository root and show its output."""
    print("$", cmd)
    r = subprocess.run(shlex.split(cmd), cwd=ROOT, capture_output=True, text=True)  # no shell
    print(r.stdout[-4000:], r.stderr[-2000:])
    r.check_returncode()

def runs(kind, feat=None):
    """Completed, non-smoke-test run directories of one kind for one feature set (default FEAT), oldest first."""
    feat = feat or FEAT
    out = []
    for d in sorted((ROOT / "runs").glob(f"*_{kind}_*")):
        if not (d / "end.json").exists() or json.loads((d / "end.json").read_text())["status"] != "completed":
            continue
        c = json.loads((d / "run.json").read_text())["config"]
        if c.get("limit") or c.get("max_steps"):
            continue
        if "feat" in c and c["feat"] != feat:
            continue
        out.append(d)
    return out


def latest_result(prefix, needed):
    """Newest results/ folder of one analysis kind whose run used FEAT."""
    for p in sorted((ROOT / "results").glob(f"*_{prefix}_*"), reverse=True):
        rj = ROOT / "runs" / p.name / "run.json"
        if (p / needed).exists() and rj.exists() and json.loads(rj.read_text())["config"].get("feat", FEAT) == FEAT:
            return p
    return None

print("root:", ROOT.name)
'''))
C.append(md('## 1. Environment and data'))
C.append(code('''
import torch, numpy, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU", "| transformers", transformers.__version__)
for f in ["data/raw/m2ad/jsons.zip", "data/raw/m2ad/Tube.zip", f"data/features/{FEAT}/tokens.f16"]:
    p = ROOT / f
    print(f"{f}: {'%.2f GB' % (p.stat().st_size / 1e9) if p.exists() else 'MISSING'}")
'''))
C.append(code('''
# M2AD Tube (Apache-2.0), pinned revision. 16.7 GB. sha256 of Tube.zip: 2cee61f6...513a1c9b (see docs/DATA_AUDIT.md)
if RUN_DOWNLOAD:
    REV = "05abc5d03167354a7ef98541236b5c0bd00abadf"
    (ROOT / "data/raw/m2ad").mkdir(parents=True, exist_ok=True)
    for f in ["jsons.zip", "Tube.zip"]:
        sh(f"curl -L -C - -o data/raw/m2ad/{f} https://huggingface.co/datasets/ChengYuQi99/M2AD/resolve/{REV}/{f}")
'''))
C.append(md('### Manifest audit\nSpecimen, view, illumination and visibility structure, read from the official metadata.'))
C.append(code('''
sys.path.insert(0, str(ROOT / "src"))
from common import load_manifest
m = pd.DataFrame(load_manifest("Tube"))
m["kind"] = m.specimen.str.split("/").str[1]
display(m.groupby(["split", "kind"]).agg(specimens=("specimen", "nunique"), images=("idx", "size"),
                                         defect_visible=("image_anomaly", "sum"), undetectable=("detectable", lambda s: (s == 0).sum())))
ng = m[m.kind == "NG"]
v = ng.groupby(["specimen", "view"]).image_anomaly.max().groupby("specimen").sum()
print("defective specimens by number of views (of 12) that show the defect:")
display(v.value_counts().sort_index().to_frame("specimens").T)
assert m.groupby("specimen").split.nunique().max() == 1  # no specimen in two splits
'''))
C.append(md('## 2. Features and derived inputs'))
C.append(code('''
if RUN_EXTRACT: sh("python src/extract_features.py --category Tube --encoder dinov2 --res 448" + (" --crop" if CROP else ""))
if RUN_PREP:    sh(f"python src/eval_swap.py prep --feat {FEAT}")   # masks, synthetic sources, unrelated (MVTec) sources
meta = json.loads((ROOT / f"data/features/{FEAT}/meta.json").read_text())
print({k: meta.get(k) for k in ("crop", "res", "tokens", "fg_patches_median", "fg_patches_min", "run_id")})
p = runs("eval-prep")
if p:
    print(json.loads((p[-1] / "metrics.json").read_text()))
    display(Markdown("Example of a synthetic defective source (darkened cut-paste patch):"), Image(str(p[-1] / "synth_example.png"), width=300))
'''))
C.append(md('## 3. Baseline and predictors\nOne model at a time (parallel runs thrash an 8 GB GPU, see decision D007).'))
C.append(code('''
if RUN_KNN: sh(f"python src/eval_swap.py knn --feat {FEAT}")
if RUN_TRAIN:
    sh(f"python src/train_predictor.py --mode nosource --seed 0 --feat {FEAT}")
    for s in SEEDS:
        sh(f"python src/train_predictor.py --mode unrestricted --seed {s} --feat {FEAT}")
        sh(f"python src/train_predictor.py --mode prototype --seed {s} --tau 1.0 --feat {FEAT}")   # tau 0.1 collapses (D010)
rows = []
for kind in ["train-nosource", "train-unrestricted", "train-prototype"]:
    for d in runs(kind):
        c = json.loads((d / "run.json").read_text())["config"]; mt = json.loads((d / "metrics.json").read_text())
        rows.append(dict(run=d.name, mode=c["mode"], seed=c["seed"], tau=c["tau"] if c["mode"] == "prototype" else None, **mt))
display(pd.DataFrame(rows))
'''))
C.append(code('''
# training curves (validation = 6 held-out normal specimens)
import matplotlib.pyplot as plt
COL = {"unrestricted": "#2a78d6", "prototype": "#eb6834", "nosource": "#1baf7a"}
fig, ax = plt.subplots(figsize=(6.5, 3.2))
seen = set()
for kind in ["train-nosource", "train-unrestricted", "train-prototype"]:
    for d in runs(kind):
        c = json.loads((d / "run.json").read_text())["config"]
        h = pd.DataFrame(json.loads((d / "history.json").read_text()))
        collapsed = c["mode"] == "prototype" and c["tau"] == 0.1
        lab = c["mode"] + (" (tau 0.1, collapsed)" if collapsed else "")
        ax.plot(h.epoch, h.val_loss, color=COL[c["mode"]], lw=1.5, ls=":" if collapsed else "-", label=None if lab in seen else lab); seen.add(lab)
ax.set_xlabel("epoch"); ax.set_ylabel("validation loss (cosine distance)"); ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e1e0d9", lw=0.5); plt.show()
'''))
C.append(md('## 4. Swap scoring and paired analysis'))
C.append(code('''
if RUN_SCORE:
    for kind in ["train-nosource", "train-unrestricted", "train-prototype"]:
        for d in runs(kind):
            if json.loads((d / "metrics.json").read_text())["best_val_loss"] < 0.5:   # skip the collapsed run
                sh(f"python src/eval_swap.py score --feat {FEAT} --model runs/{d.name}")
score_runs = runs("eval-knn")[-1:] + runs("eval-score")
print("scoring runs for", FEAT, ":", [d.name for d in score_runs])
'''))
C.append(md('''
### 4.0 Validity gate (protocol V2.2)
Within each defective specimen: mean score of views that show a detectable defect minus mean score of defect-free views. **PASS** = 95% specimen-bootstrap interval above zero. Swap results of a method that fails are not evidence for or against contamination.
'''))
C.append(code('''
if RUN_GATE:
    sh("python src/validity_gate.py --runs " + " ".join(f"runs/{d.name}" for d in score_runs))
G = sorted(p for p in (ROOT / "results").glob("*_validity-gate_*") if (p / "validity_gate.csv").exists())
gate = None
for p in reversed(G):
    g = pd.read_csv(p / "validity_gate.csv")
    if (g.feat == FEAT).all():
        gate = g; print("showing: results/" + p.name); break
if gate is None:
    print("no gate result for", FEAT, "yet: set RUN_GATE = True")
else:
    display(gate.drop(columns=["run", "feat"]))
    passing = set(gate[gate.gate == "PASS"].model)
    print("methods that pass:", sorted(passing) or "none")
'''))
C.append(code('''
if RUN_ANALYZE:
    sh("python src/analyze.py --feat " + FEAT + " --runs " + " ".join(f"runs/{d.name}" for d in score_runs))
A = latest_result("analyze", "swap_summary.csv")
print("showing: results/" + A.name if A else f"no paired analysis for {FEAT} yet: set RUN_ANALYZE = True")
'''))
C.append(md('### 4.1 Standard metrics and source-condition controls'))
C.append(code('''
assert A is not None, "run the paired analysis first"
au = pd.read_csv(A / "image_auroc.csv")
display(au[au.seed == "avg"].pivot(index="source", columns="model", values="auroc"))
display(pd.read_csv(A / "pixel_metrics.csv").drop(columns="run"))
display(Image(str(A / "fig_auroc_by_source.png"), width=650))
'''))
C.append(md('''
### 4.2 Source-swap effects
`effect` = target score with defective source minus score with clean source, minus the same contrast on normal specimens (E1 to E3). Negative on a defective target = suppression; positive on a normal target = false-alarm shift. Intervals: 95% bootstrap over specimens. `seed = avg` rows use scores averaged over training seeds.
'''))
C.append(code('''
s = pd.read_csv(A / "swap_summary.csv")
cols = ["model", "exp", "tgt", "n_spec", "n_pairs", "effect", "ci_lo", "ci_hi", "wilcoxon_p", "ratio_median", "a_clean_min", "inmask_delta_raw"]
display(s[s.seed == "avg"][cols].sort_values(["exp", "tgt", "model"]).reset_index(drop=True))
display(Markdown("Noise proxies on normal specimens (not a re-capture noise floor):"), pd.read_csv(A / "noise_proxies.csv")[["model", "seed", "illum_swap_abs_mean", "xspec_swap_mean"]])
display(Image(str(A / "fig_swap_effects.png"), width=1000))
'''))
C.append(md('''
**Reading it.** E1 and E2 intervals include zero for both models. E3 looks large, but its reference stratum (`E3ref_cleanown`: own *clean* source) shows the same shift, so E3 measures a specimen-population difference, not the source defect. E4 (synthetic) is consistently positive but smaller than the illumination-swap noise proxy.

### 4.3 Per-specimen paired values
Every summary row can be regenerated from the per-pair files.
'''))
C.append(code('''
pairs = pd.read_csv(A / "pairs_unrestricted_seedavg.csv")
display(pairs.groupby(["exp", "tgt"]).agg(pairs=("delta", "size"), specimens=("specimen", "nunique"), mean_delta=("delta", "mean")))
display(pairs[pairs.exp == "E1_view"].groupby("specimen").delta.mean().describe().to_frame("E1 specimen-mean raw delta").T)
'''))
C.append(md('''
## 5. Protocol v1 diagnosis: why v1 predictors missed the defects (post hoc)
The predictors' image AUROC comes from defective *specimens* scoring higher in every view. Within a defective specimen, views that show the defect do not score higher, and most top-scoring patches are on the background. This is why the null swap result is weak evidence.
'''))
C.append(code('''
E = sorted(p for p in (ROOT / "results").glob("*_explore-sensitivity_*") if (p / "exploratory_foreground.csv").exists())
if E:
    print("showing: results/" + E[-1].name)
    for f in ["exploratory_image_level", "exploratory_patch_level", "exploratory_foreground"]:
        display(Markdown(f"**{f}**"), pd.read_csv(E[-1] / f"{f}.csv"))
# regenerate: python src/explore_sensitivity.py --runs runs/<knn run> runs/<score run> ...
'''))
C.append(md('## 6. Run ledger'))
C.append(code('''
sh("python src/ledger.py")
led = [l.split("|")[1:5] for l in (ROOT / "docs/LEDGER.md").read_text(encoding="utf-8").splitlines() if l.startswith("| `")]
display(pd.DataFrame(led, columns=["run id", "status", "seconds", "peak GPU MB"]))
'''))
nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, sys.argv[1])
print("written", len(C), "cells")
