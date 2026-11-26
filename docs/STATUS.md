# Status report

Last updated 2026-11-17 (09:20 UTC). Everything here is a **PILOT** (frozen DINOv2 ViT-B/14 and I-JEPA ViT-H/14; M2AD Tube; Real-IAD 5 categories).

## Headline (2026-11-16; D023, D024; item 5 added 2026-11-17, D039, D040)

1. **Real data, physical defects (R1, R1-IJ, R2):** across 5 Real-IAD categories (audiojack, wooden_beads, porcelain_doll, switch, mint), 2 resolutions (audiojack 256 and 512 px) and 2 encoders (audiojack), every method passes the validity gate in every seed, and **no defect-showing source camera measurably contaminates the target score**. All 28 seed-averaged effects lie within -1.1% to +3.7% of the target-defect effect, below every clean camera-swap noise proxy; only 1 of 5 intervals that exclude zero points toward suppression (wooden_beads unrestricted, -1.1%). Summary: `results/20261115T223822Z_riad-summary_fdc319/`.
2. **Synthetic stress test (S1, SYNTHETIC):** with a near-copy source carrying the same synthetic defect and predictors trained on such sources, the registered H1 is met (prototype suppression ratio lower than unrestricted, -0.28 percentage points [-0.37, -0.19]), **but the suppression removed is only 0.3% of the target-defect effect** (about 1/10 of the noise proxy). The stress condition did not create material contamination, so the method's resistance to strong leakage remains undemonstrated. `results/20261115T223709Z_s1-analyze_ab21d0/`.
3. **Standard metrics:** single-view kNN is best in every category (image AUROC 0.80 to 0.92). Cross-view predictors do not beat the no-source predictor; the prototype method costs 0.01 to 0.03 image AUROC against unrestricted. I-JEPA is weaker than DINOv2 on audiojack.
4. **What this means for the thesis question:** with frozen-encoder feature predictors on Real-IAD, source contamination is not a material failure mode, so the proposed defence has nothing material to fix. Not shown: behaviour of higher-capacity or end-to-end cross-view models, other datasets, a true same-specimen clean-to-defective swap (no public data), or a true re-capture noise floor.
5. **A predictor built to leak (B1 and its control B1.4, SYNTHETIC; D039, D040).** S1 (item 2) could not create a leak, so B1 gives the predictor a direct copy path from the aligned source token.
   - With the copy path, the unrestricted arm leaks: a synthetic defect present in both views loses **19.1% [18.2, 19.9]** of its signal (instrument check passed; registered threshold 10%).
   - The normal-prototype arm, which cannot have a copy path, leaks **1.06% [0.90, 1.23]**: -0.180 [-0.188, -0.172], 94% less (registered H1-B supported).
   - **Control B1.4: the leak comes from the copy path.** The same unrestricted predictor without it leaks **5.1% [4.8, 5.5]**, below the 10% threshold.
   - Registered consequence: instrument check FAIL; H1-B2 (does the prototype output itself stop a material leak?) not tested. The B1 result is limited to: a predictor restricted to normal prototypes, which cannot contain a copy path, leaks far less than an unrestricted predictor that has one.
   - Descriptive: the copy path accounts for 13.9 points [13.3, 14.6] of the 18.0-point gap. With matched source paths the prototype output still lowers the non-material leak from 5.1% to 1.1% (-4.1 points [-4.4, -3.8]).
   - Cost against the matched control: the prototype arm's synthetic defect signal is 14% smaller (0.0950 against 0.1103); image AUROC on physical defects with no source is 0.785 against 0.792. Exploratory: it also gives up about half of the useful source gain (0.0053 against 0.0101), about the same absolute amount as the leak it removes.
   - With real other-camera sources neither B1 arm leaks. Suppression stratum: +0.6% (unrestricted) and -2.3% (prototype) of the target-defect effect, both intervals include 0. The leak needs aligned overlap, which real camera pairs do not provide.
   - For the thesis question (my reading): no tested configuration, real or synthetic, shows a material leak that the prototype output stops and that a predictor without a copy path does not already avoid. The defence is not shown to be needed.
   - `results/20261117T071246Z_b1-analyze_bf1d00/`, `results/20261117T072238Z_b1-decision_c4e797/`, `results/20261117T083041Z_b1q-analyze_4323bb/`, `results/20261117T083109Z_b1q-decision_69932d/`; 313 ids, 2,519 targets, 3 seeds; figure 6.

| R2 category | Ids (defective / defect-free targets) | Gate (unrestricted / prototype) | Largest E1 effect, % of target-defect effect | kNN / unrestricted / prototype image AUROC |
|---|---|---|---|---|
| wooden_beads 256 | 141 / 185 | +0.033 / +0.035 PASS | -1.1% (unrestricted, suppression) | 0.923 / 0.802 / 0.793 |
| porcelain_doll 256 | 152 / 181 | +0.050 / +0.042 PASS | -0.28% | 0.874 / 0.839 / 0.825 |
| switch 256 | 168 / 103 | +0.082 / +0.068 PASS | +0.12% | 0.915 / 0.750 / 0.719 |
| mint 256 | 233 / 334 | +0.024 / +0.019 PASS | -0.67% | 0.799 / 0.749 / 0.727 |
| audiojack 512 | 107 / 135 | +0.045 / +0.034 PASS | +0.73% | 0.869 / 0.780 / 0.758 |

Per-category notebooks: `notebooks/realiad_<category>.ipynb` (Findings cell 10 in each); stress test `notebooks/stress.ipynb`; cross-category `notebooks/summary.ipynb`.

## J. JEPA track: can JEPA (or anything) beat frozen DINOv2? (2026-11-16 to 17; D025 to D035)

The advisor suggested a JEPA approach; the user asked for a JEPA or own method that beats DINOv2. Every step was registered in `docs/PROTOCOL.md` before its outputs. kNN image AUROC throughout; paired id-cluster bootstrap 95% CIs.

| Step | Question | Result | Where |
|---|---|---|---|
| J1 (registered, D028) | Does adapting DINOv2's last 4 blocks with a JEPA objective beat frozen DINOv2 (audiojack 0.868)? | **No.** Within-view JEPA 0.773 (-0.095 [-0.111, -0.080]); invariance control 0.678; cross-view JEPA **0.304 (below chance)** | `results/20261116T234801Z_j1-analysis_86a937/` |
| M1 (registered, D030) | Why does adaptation hurt? | Local defect contrast collapses: 4.97 frozen → 1.78 JEPA → 0.47 cross-view JEPA. The view-invariance explanation is not supported (untestable with R; R_xcam unchanged) | `results/20261116T180106Z_m1-mechanism_91fce2/` |
| Diagnosis (exploratory, D035) | Is the damage from VIC or from training length? | Removing VIC is worse (0.595, 0.629). Short JEPA is bad (0.683). **Short invariance (10% of steps) beats frozen: 0.891, +0.022 [+0.011, +0.033]**: 1 of 4 variants, development category, noticed after the fact | same as J1 |
| J2 (registered, D029) | Does frozen I-JEPA ViT-H beat frozen DINOv2-B (validation-selected layer, 5 categories)? | **No** (0 of 5 above, 3 below). Exploratory pattern: I-JEPA wins at 2/3 depth on black backgrounds | `results/20261116T175136Z_j2-analysis_949a8f/` |
| J2c (registered, D033) | Does that black-background pattern hold on 16 untouched categories, with DINOv2-L as a size control? | **No.** Black: -0.006 [-0.032, +0.023] vs DINOv2-B and -0.009 [-0.034, +0.018] vs DINOv2-L; 4 of 12 positive. At the last layer I-JEPA loses in 15 of 16 | `results/20261116T233759Z_j2c-analysis_e3e0ae/` |
| P1 (registered, D038) | Does a frozen-DINOv2 masked latent predictor (JEPA-style scorer, within-view WV and cross-view XV), alone or fused with kNN, beat DINOv2 kNN? Does XV show contamination? | **No.** Fusion kNN+WV vs kNN-b8: above 0 in 1 of 5 (mint), below in 1 (porcelain_doll); mean -0.002. WV alone: below in 4 of 5 (mean -0.086). Not better than the better DINOv2 layer in any category. **XV ignores its sources** (<= 0.0004 AUROC), and E1 contamination is <= 0.14% of the target-defect effect, below noise, in all 5 | `results/20261117T051336Z_p1-summary_4d9053/`; figure 5 in `results/20261117T051543Z_figures_e016f2/` |
| J3 (registered; **stopped early for futility**, D037) | Does the short-invariance gain replicate on the 16 J2c categories? | **No.** 6 categories: mean **-0.026 [-0.050, -0.008]**; 0 of 6 positive, 4 significantly negative (end_cap -0.081, fire_hood -0.034, eraser -0.021, mounts -0.009). After 5 the sign test could no longer reach p < 0.05, so the run was stopped | `results/20261117T023616Z_j3-analysis_cce383/`; figure 4 in `results/20261117T023835Z_figures_3e1f0e/` |

**Verified so far:**
- Frozen DINOv2 is not beaten by any JEPA variant, whether adapted DINOv2 (J1, J3) or frozen I-JEPA (J2, J2c), under registered rules. This includes 16 categories never used in development.
- The one exploratory win (short invariance adaptation on audiojack, +0.022) did not replicate on new categories (J3).
- A JEPA-style masked latent predictor on frozen DINOv2 features, alone or fused with kNN, does not beat DINOv2 kNN either (P1).
- In P1, as in R1, the cross-view predictor learns to ignore the other cameras. So there is no channel for a defective source to contaminate the target score. Contamination needs a model that uses its source, which is what B1 builds.
- The J2 to J2c sequence (an exploratory subgroup pattern that failed its registered confirmation) is a negative result worth reporting.
- The general risk of collapse when adapting pretrained features is known prior art (PANDA, CVPR 2021; Mean-Shifted Contrastive, AAAI 2023; LITERATURE_LOG). The predictive vs invariance comparison under the same budget, and the cross-view case, are not found in this screen.

Figures (reproducible from saved CSVs): `notebooks/figures.ipynb` writes `results/<UTC>_figures_<id>/`.

## Deleted caches (2026-11-26, D041)

To free disk space, ten regenerable feature caches were deleted: the seven J1 adapted audiojack caches, `Tube_dinov2_448`, `realiad_audiojack_512_dinov2_448crop` and `realiad_audiojack_256_ijepa_448crop`. No reported number changes, because results are read from saved predictions. Rerunning `j1_analysis.ipynb` or `mechanism.ipynb` now stops with an assertion until the adapted caches are regenerated (D041 lists how). Also deleted: training-resume and failed/smoke-run checkpoints in `runs/` (18.3 GB), the M2AD Tube crop cache, `Tube.zip` and the S1 caches; 72.1 GB freed in total. A second round (D042) deleted every remaining DINOv2 and P1 feature cache (101.5 GB). Only the `*_crops448` caches remain; any re-analysis must re-extract first (minutes per category, from `data/raw/realiad`). `best.pt` checkpoints are kept, because re-training 99 predictors would cost far more than the 13.4 GB.

## To-do (agreed with the user 2026-11-16)

GPU work order (nothing running):
1. ~~P1 seeds 1 and 2 (P1.4)~~ closed, not run (D042).

P1, J3, B1 and its control B1.4 are done (D037 to D040).

1. **B1, a predictor that can leak: DONE (D039; headline item 5).** Protocol B1 registered 2026-11-17; `notebooks/b1_leaky.ipynb`; design `docs/superpowers/specs/2026-11-16-leaky-predictor-design.md`, approved by the user on 2026-11-16 with the thresholds used (instrument check 10%; at least half of the leak removed). Control arm B1.4 done (D040): the leak came from the copy path.
2. **Real I-JEPA ViT-H fine-tuning (A-ijepa)**, if the memory probe shows it fits on 8 GB (otherwise on Apex). Register as a J1 addition before running. About 3 to 6 h, plus re-extracting the frozen audiojack DINOv2 baseline cache (D042).
3. ~~**J1 replication on wooden_beads and mint** (J1.3)~~ closed, not run (D042).
4. **Own same-part before/after capture (user, physical).** Photograph the same parts clean and then with a real defect, from fixed camera positions, plus repeated clean captures for a true re-capture noise floor. Claude writes the capture protocol; the user takes the photos.

## R. Real-IAD view swap, protocol R1 (D021)

Real-IAD audiojack, 256 px release, id-disjoint split (58 train ids that occur in test dropped), 5 simultaneous cameras per capture set, bootstrap unit = numeric id. Run from `notebooks/realiad.ipynb`. Gate `runs/20261114T202510Z_riad-gate_be28e0`; analysis `results/20261114T202516Z_riad-analyze_14f6c9/` (seed-0-only analysis `..._riad-analyze_363781` kept).

| Method | Gate: defect minus defect-free views in NG sets, seed 0 [95% CI] | Seeds 1, 2 | Image AUROC (own source; seeds 0/1/2) | Pixel AUROC | AUPRO 0.3 |
|---|---|---|---|---|---|
| kNN memory bank | **PASS** +0.090 [+0.081, +0.098] | n/a | 0.868 | 0.971 | 0.902 |
| No-source predictor | **PASS** +0.046 [+0.039, +0.052] | not trained | 0.790 | 0.950 | 0.824 |
| Unrestricted cross-view | **PASS** +0.050 [+0.042, +0.056] | PASS, PASS | 0.773 / 0.774 / 0.774 | 0.957 | 0.841 |
| Normal-prototype (proposed) | **PASS** +0.042 [+0.036, +0.049] | PASS, PASS | 0.755 / 0.758 / 0.764 | 0.940 | 0.802 |

E1 camera swap, per-target effect of a defect-showing vs clean source camera (same target, same capture set, camera-pair adjusted), averaged over seeds 0 to 2:

| Model | Defective target (negative = suppression; 107 ids, 504 targets) | Defect-free target in NG set (positive = false alarm; 135 ids, 1,221 targets) | Clean camera-swap noise proxy | Other-set minus own source |
|---|---|---|---|---|
| Unrestricted | +0.0001 [-0.0002, +0.0005] | -0.0000 [-0.0004, +0.0004] | 0.0033 | 0.0139 |
| Prototype | +0.0001 [-0.0002, +0.0004] | -0.0000 [-0.0002, +0.0002] | 0.0030 | 0.0071 |

1. **First valid test of the contamination question on physical defects: no measurable contamination.** Every per-seed effect is within +/-0.0005 (target-defect effect about 0.045; mean OK score about 0.56). Two seed-0 intervals that excluded zero did not replicate and pointed against contamination. Normalised ratios (median about 0.000; clean-score denominators >= 0.34) agree.
2. **The prototype method therefore has nothing to fix here**, and it is worse than unrestricted on standard metrics (image AUROC -0.01 to -0.02, AUPRO -0.04).
3. **Source identity matters, defect content does not.** Other-set sources shift scores 2 to 4 times the noise proxy, and the own capture set gives the lowest image AUROC (exploratory).
4. **Cross-view prediction does not beat no source** (0.790 vs 0.791 to 0.793 for unrestricted given no source) and kNN is best throughout.
5. E4 synthetic source (not physical): +0.0002 to +0.0003, about 1/10 of the noise proxy.

**I-JEPA replication (protocol R1-IJ, D022;** `notebooks/realiad_ijepa.ipynb`, gate `runs/20261115T090037Z_riad-gate_da81b2`, analysis `results/20261115T090044Z_riad-analyze_68ff27/`). All methods PASS the gate in all seeds, with lower within-set AUROC than DINOv2 (kNN 0.738, predictors 0.65 to 0.67). Seed-averaged E1: unrestricted +0.0005 [-0.0015, +0.0023] (defective target) and +0.0018 [-0.0000, +0.0035] (defect-free target); prototype +0.0020 [+0.0009, +0.0032] and -0.0004 [-0.0013, +0.0004]; noise proxies 0.016 / 0.012. No suppression; the one nonzero effect raises the defective target's score (about 1/6 of noise proxy); a possible small false-alarm shift for unrestricted only (exploratory). I-JEPA is weaker on every standard metric (image AUROC: kNN 0.835, predictors 0.65 to 0.68).

Limits: one category, one resolution, two encoders; ids are not proven physical identities, so no same-specimen re-capture noise floor; a camera swap changes viewpoint, so it is a quasi-experiment, not the proposal's exact swap.

## 0. Protocol v2 result (M2AD Tube; D018 to D020)

v2 = square object crop per (specimen, view), object-only loss and image score, validity gate before any swap analysis (`PROTOCOL.md` V2). Seed 0, run from `notebooks/experiment.ipynb`.

| Method | Gate: defect minus defect-free views within defective specimens [95% CI] | Within-specimen AUROC | Image AUROC [95% CI] | Pixel AUROC (object) | AUPRO 0.3 |
|---|---|---|---|---|---|
| kNN memory bank | **PASS** +0.055 [+0.036, +0.075] | 0.843 | 0.868 [0.820, 0.910] | 0.911 | 0.840 |
| No-source predictor | FAIL -0.012 [-0.042, +0.019] | 0.523 | 0.712 [0.651, 0.761] | 0.841 | 0.630 |
| Unrestricted cross-view (own -30 deg source) | FAIL -0.009 [-0.048, +0.030] | 0.531 | 0.730 [0.666, 0.784] | 0.833 | 0.597 |
| Normal-prototype (proposed) | FAIL -0.014 [-0.038, +0.009] | 0.484 | 0.702 [0.641, 0.754] | 0.845 | 0.638 |

Runs: gate `runs/20261114T172750Z_gate_a8ce4d`; analysis `results/20261114T173134Z_analyze_0c7cbf/` (supersedes `..._analyze_b0f82e`, whose pixel metrics wrongly counted background pixels, D020).

1. **No cross-view predictor is a valid instrument**, even with the object crop. Stopping rule V2.3 applied: no extra seeds, swap results flagged `valid_instrument = False`. **The thesis's contamination question remains untested on physical defects with a cross-view model.**
2. The predictors' image AUROC comes from a specimen-population shift (defect-free views of defective vs normal specimens: AUROC 0.76 to 0.78; kNN 0.69), not from per-view defects.
3. Exploratory: patch maps localise defects (object pixel AUROC 0.83 to 0.85), so the failure is at image-score aggregation and/or the population shift, not total blindness.
4. The models do use the source: other-specimen or unrelated sources lower unrestricted image AUROC 0.73 to 0.66 / 0.65.
5. Single-view kNN remains the best method on every metric.

Sections 1 to 5 below are the **protocol v1** pilot (full frame, 3 seeds), kept as history; its swap nulls were already flagged invalid in D016.

---

Protocol v1 report (2026-11-13). Everything here is a **PILOT**: one M2AD category (Tube), one encoder (DINOv2 ViT-B/14 at 448 px), 24 normal training specimens, training seeds 0 to 2 for the two cross-view predictors, seed 0 for the others. No performance claim should be made from it.

## 1. Bottom line

1. **The exact experiment in the proposal cannot be run on M2AD, and Real-IAD does not clearly support it either** (audited after access was granted: specimen ids are shared between clean and defective captures, but there is no evidence they are the same physical part). M2AD has no specimen captured both clean and defective and no repeated captures. What was run instead: three quasi-experimental physical swaps and one synthetic exact swap (definitions in `PROTOCOL.md` section 4).
2. **No source-contamination effect was detected in the physical swaps.** For both cross-view predictors, replacing a clean source with a defective one changed the fixed target's score by amounts whose 95% specimen-level intervals include zero, in the within-specimen designs E1 and E2.
3. **That null result is weak evidence, not evidence of robustness.** A post-hoc check shows the cross-view predictors' image scores do not respond to the target's own defect in this setup (section 4). There was little defect signal to suppress, so a suppression test on these models has low validity.
4. **The synthetic swap shows a small, consistent false-alarm shift** (about +0.002 on scores near 0.5 to 0.7), with intervals excluding zero, but it is about one quarter of the clean illumination-swap noise proxy (0.006 to 0.007). By the protocol's rule it is not a substantive effect.
5. **Cross-view prediction did not beat the single-view baseline.** kNN memory bank image AUROC 0.848; best cross-view predictor 0.757; proposed prototype predictor 0.645.
6. **The proposed prototype method cannot be assessed for leakage resistance yet**: with no measurable contamination in the unrestricted model, there is nothing for it to reduce. It also fit normal data worse than the no-source predictor.

## 2. What ran

| Step | Run | Output |
|---|---|---|
| Feature cache, 12,000 images | `20261113T062049Z_extract_45fbe0` | `data/features/Tube_dinov2_448/` |
| Masks, 3,350 synthetic sources, 8 unrelated sources | `20261113T062641Z_eval-prep_ea0ac1` | same folder |
| kNN memory bank (single view) | `20261113T063828Z_eval-knn_628aa0` | `predictions/scores.csv` |
| No-source predictor | train `…071950Z_train-nosource_7cd002`, score `…073423Z_eval-score_939eb9` | 8,400 evaluations |
| Unrestricted predictor | train `…063820Z_train-unrestricted_6ff73a`, score `…073605Z_eval-score_d33796` | 250,300 evaluations |
| Prototype predictor (temperature 1.0) | train `…073423Z_train-prototype_ef2633`, score `…080851Z_eval-score_23ab99` | 250,300 evaluations |
| Seeds 1 and 2, unrestricted and prototype | 4 training + 4 scoring runs, see `LEDGER.md` | 250,300 evaluations each |
| Paired analysis, seed 0 | `results/20261113T082317Z_analyze_9ee495/` | tables, per-pair CSVs, 2 figures |
| **Paired analysis, 3 seeds (current)** | `results/20261113T125549Z_analyze_e51630/` | tables, per-pair CSVs, 2 figures |
| Exploratory sensitivity check (all seeds) | `results/20261113T125740Z_explore-sensitivity_4aded7/` | 3 tables |

Failed or discarded runs (all kept, see `LEDGER.md`): three parallel training runs killed for thrashing (D007); prototype predictor at temperature 0.1 collapsed, validation loss 0.619 (D010); smoke tests.

## 3. Results

Scores are cosine distances; image score = mean of the top 1% of patch scores. Intervals are 95% percentile bootstraps over specimens. "Effect" = score with defective source minus score with clean source, minus the same contrast on normal specimens (E1 to E3).

### 3.1 Standard metrics (Tube test, 8,400 images, 70 specimens; seed 0)

| Method | Source | Image AUROC [95% CI] | Pixel AUROC | AUPRO (FPR 0.3) |
|---|---|---|---|---|
| kNN memory bank (PatchCore-style) | none | 0.848 [0.800, 0.891] | 0.864 | 0.797 |
| No-source predictor | none | 0.736 [0.650, 0.807] | 0.861 | 0.656 |
| Unrestricted cross-view | own neighbour view | 0.757 [0.668, 0.831] | 0.833 | 0.644 |
| Normal-prototype (proposed) | own neighbour view | 0.645 [0.573, 0.709] | 0.827 | 0.623 |

Validation loss on held-out normal specimens: unrestricted 0.113, no-source 0.147, prototype 0.196.

### 3.2 Source-swap effects (scores averaged over training seeds 0, 1, 2)

From `results/20261113T125549Z_analyze_e51630/swap_summary.csv`, rows `seed = avg`. Per-seed rows are in the same file; the last column gives the range of the per-seed effects.

| Design | Target | Model | Specimens | Effect [95% CI] | Wilcoxon p | Per-seed effect range |
|---|---|---|---|---|---|---|
| E1 view swap | defective | unrestricted | 27 | +0.0008 [-0.0136, +0.0150] | 0.75 | -0.0059 to +0.0063 |
| E1 view swap | defective | prototype | 27 | +0.0013 [-0.0039, +0.0074] | 0.92 | -0.0003 to +0.0037 |
| E1 view swap | normal | unrestricted | 23 | -0.0109 [-0.0246, +0.0024] | 0.22 | -0.0156 to -0.0024 |
| E1 view swap | normal | prototype | 23 | -0.0025 [-0.0091, +0.0040] | 0.78 | -0.0048 to -0.0013 |
| E2 illumination swap | defective | unrestricted | 36 | +0.0004 [-0.0020, +0.0025] | 0.25 | -0.0008 to +0.0017 |
| E2 illumination swap | defective | prototype | 36 | +0.0007 [-0.0003, +0.0017] | 0.44 | -0.0007 to +0.0014 |
| E2 illumination swap | normal | unrestricted | 22 | -0.0032 [-0.0085, +0.0007] | 0.29 | -0.0064 to -0.0014 |
| E2 illumination swap | normal | prototype | 22 | -0.0015 [-0.0040, +0.0006] | 0.48 | -0.0025 to -0.0007 |
| E4 synthetic swap | defective | unrestricted | 27 | +0.0009 [-0.0012, +0.0029] | 0.48 | +0.0006 to +0.0013 |
| E4 synthetic swap | defective | prototype | 27 | +0.0015 [+0.0005, +0.0025] | 0.005 | +0.0011 to +0.0017 |
| E4 synthetic swap | normal (normal specimens) | unrestricted | 20 | +0.0013 [+0.0009, +0.0020] | <0.0001 | +0.0011 to +0.0016 |
| E4 synthetic swap | normal (normal specimens) | prototype | 20 | +0.0013 [+0.0010, +0.0015] | <0.0001 | +0.0006 to +0.0018 |

- Suppression would be a **negative** effect on defective targets. None is seen; intervals exclude suppression larger than about 0.014 (E1) or 0.002 (E2) on scores near 0.68.
- The seed-0 interval that excluded zero for E1 / normal target / unrestricted (-0.016 [-0.031, -0.003]) does not hold with three seeds (-0.011 [-0.025, +0.002]). Inconclusive.
- Synthetic swap: a small **positive** shift for both models, on normal and (prototype) defective targets. Size about 0.001 to 0.002, below the clean illumination-swap noise proxy (0.004 to 0.008 depending on model and seed). Not substantive by the protocol's rule, and in the opposite direction to suppression.
- Median DSS and FAS ratios are all within +-0.002 of zero in E1, E2 and E4. Denominators were never near zero (minimum clean-source score 0.39).
- Region-restricted (in-mask) raw deltas for defective targets: E1 -0.005 / +0.001, E2 +0.001 / +0.001, E4 +0.001 / +0.000 (unrestricted / prototype). No control adjustment is possible in-mask because normal specimens have no mask.
- Image AUROC by seed (own neighbour source): unrestricted 0.757, 0.760, 0.754; prototype 0.645, 0.631, 0.644. Validation loss: unrestricted 0.113, 0.112 (seed 1); prototype 0.196, 0.168 (seed 1).

### 3.3 E3 cross-specimen swap is confounded (negative methodological finding)

| Own source | Target | Unrestricted effect [CI] | Prototype effect [CI] |
|---|---|---|---|
| defective | defective | +0.082 [+0.063, +0.101] | +0.039 [+0.027, +0.051] |
| defective | normal | +0.081 [+0.055, +0.107] | +0.039 [+0.022, +0.057] |
| **clean (reference, added post hoc)** | defective | +0.083 [+0.055, +0.110] | +0.038 [+0.019, +0.058] |
| **clean (reference, added post hoc)** | normal | +0.090 [+0.064, +0.118] | +0.038 [+0.022, +0.055] |

The shift is the same whether the own source is defective or clean. It reflects a difference between the defective-specimen and normal-specimen populations, not the source defect. A cross-specimen swap should not be used as a contamination test on this data.

### 3.4 Controls and noise proxies

| Source given to the model | Unrestricted image AUROC | Prototype image AUROC |
|---|---|---|
| own neighbour (-30 degrees) | 0.757 | 0.645 |
| clean view from another normal specimen | 0.622 | 0.575 |
| unrelated image (MVTec AD) | 0.596 | 0.557 |
| no source (null token) | 0.685 | 0.584 |

- The models do use specimen-specific source content: a clean source from another specimen raises a normal target's score by 0.21 (unrestricted) and 0.13 (prototype) on average.
- Noise proxies on normal specimens (**not** a re-capture noise floor; M2AD has no repeated captures): changing only the clean source's illumination moves the target score by a mean absolute 0.0073 (unrestricted) and 0.0064 (prototype).

## 4. Why the null result is weak (exploratory, post hoc)

`results/20261113T125740Z_explore-sensitivity_4aded7/` (seed-0 rows shown; seeds 1 and 2 agree to within 0.02):

| Method | AUROC, defect views vs defect-free views **within defective specimens** | AUROC, defect-free views of defective specimens vs normal specimens | Top-10 patches include the defect |
|---|---|---|---|
| kNN memory bank | 0.740 | 0.771 | 86% of defect images |
| No-source predictor | 0.423 | 0.873 | 29% |
| Unrestricted | 0.438 | 0.889 | 29% |
| Prototype | 0.427 | 0.765 | 24% |

- The predictors' image-level AUROC comes from defective **specimens** scoring higher in every view, including views labelled defect-free. Within a defective specimen, views that show the defect do not score higher than views that do not (AUROC below 0.5).
- The same population shift is visible, more mildly, in the kNN baseline. Possible causes not yet separated: label noise (defects visible but unlabelled), specimen placement or batch differences, or real whole-object differences. **This also means image AUROC on Tube overstates per-view defect detection for every method here.**
- Median defect area is 0.085% of the frame, about one patch at this resolution.
- **Where the predictors' scores come from:** 79 to 89% of their ten highest-scoring patches lie on the black background (kNN: 66%). Restricting the score to object patches does not help them: defect vs defect-free views within defective specimens stays at AUROC 0.47 to 0.50, against 0.82 for kNN with the same restriction. With object-only scores the kNN specimen shift drops from 0.77 to 0.58, so part of that shift appears to live in the background.

## 5. Answers to the research questions so far

| RQ | Answer from this pilot |
|---|---|
| RQ1 suppression of a defective target | Not detected in E1, E2 or E4. Low validity: the models barely register the target defect. |
| RQ2 induced false alarm on a normal target | Not detected in physical swaps. Synthetic swap: small positive shift, below the noise proxy. |
| RQ3 prototype restriction reduces harmful influence | Cannot be answered: no harmful influence measured in the unrestricted model. Both models show similar synthetic shifts. |
| RQ4 robustness to view and illumination | Not tested beyond E2. |
| RQ5 benefit over single-view and no-source | Negative in this pilot: kNN 0.848 > unrestricted 0.757, comparable to no-source 0.736 (intervals overlap); prototype 0.645. |

## 6. Blocked or not done

| Item | State | What is needed |
|---|---|---|
| Real-IAD | **Audited** (metadata for 30 categories, images for audiojack at 256 px); no experiments yet. Supports per-view visibility cases and view swaps with many more specimens than M2AD. Specimen ids are shared between clean and defective folders, but a retrieval test found no evidence they denote the same physical part (`DATA_AUDIT.md` 1.2) | ask the authors what the id denotes; run the E1-style view swap on one or two categories with an id-disjoint split |
| True clean-to-defective swap of the same specimen | **Not available** in M2AD | controlled capture dataset |
| True re-capture noise floor | **Not available** in M2AD | repeated captures in the controlled dataset |
| I-JEPA encoder | Not run | 2.5 GB model download (CC BY-NC 4.0), about 30 GB feature cache at 448 px or 8 GB at 224 px |
| Reference PatchCore and EfficientAD (anomalib) | Not run | an isolated environment (global environment left untouched) |
| Other 9 M2AD categories | Not run | 15 to 17.6 GB each plus about 19 GB of features; 83 GB free |
| Literature | Limited screen; several items verified from abstracts only; PAR, MANTA and few-shot support-set contamination not read | see `LITERATURE_LOG.md` section C |

## 7. Corrections to the proposal and review found during verification

- CrossJEPA author list is wrong in both documents ("Mohamed, A." should be "Afham, M."; full list in `LITERATURE_LOG.md`).
- PAD benchmark (arXiv:2310.07716) author list in the review is wrong, and the paper is NeurIPS 2023, not arXiv-only.
- GLAD carries an ACM MM '26 proceedings header and DOI; M2AD is stated by its authors as accepted at Pattern Recognition. Both are cited as arXiv-only in the proposal.
- M2AD released metadata: 998 specimens, 119,760 images (paper: 999, 119,880).
- GLAD's "leakage" is normal cues from intact views flowing in; the thesis's "source contamination" is the reverse case (defective source). The proposal's wording is compatible with this, but the distinction should be stated explicitly.

## 8. Suggested next steps (in order)

Items 1 and 3 of the v1 list (object-only score, object crop) were done in v2 and did not make the predictors pass. Updated list:

1. ~~Real-IAD view swap with an id-disjoint split~~ done (D021); ~~more categories and 512 px~~ done (R2, D023); ~~synthetic stress test~~ done (S1, D024). Next: advisor framing decision; literature novelty check (GLAD and close methods); optionally a higher-capacity cross-view predictor that can actually copy local detail, to test the defence under material leakage (new protocol needed).
2. A v3 predictor fix chosen on validation normals plus synthetic defects only (score aggregation, pooled training categories, or a different encoder such as I-JEPA), registered before the test gate.
3. Investigate the Tube specimen-population shift (view defect-free views of defective specimens with high scores).
4. Ask the Real-IAD authors what the specimen id denotes.
5. Controlled capture for the exact swap and the re-capture noise floor.

## 9. Rerun

See `README.md`. Exact commands for every run are in `runs/<run_id>/run.json`.
