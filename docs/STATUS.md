# Status report

Last updated 2026-11-13. Everything here is a **PILOT**: one M2AD category (Tube), one encoder (DINOv2 ViT-B/14 at 448 px), 24 normal training specimens, training seed 0 unless a row says otherwise. No performance claim should be made from it.

## 1. Bottom line

1. **The exact experiment in the proposal cannot be run on M2AD**, and Real-IAD could not be inspected. M2AD has no specimen captured both clean and defective and no repeated captures. What was run instead: three quasi-experimental physical swaps and one synthetic exact swap (definitions in `PROTOCOL.md` section 4).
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
| Paired analysis | `results/20261113T082317Z_analyze_9ee495/` | tables, per-pair CSVs, 2 figures |
| Exploratory sensitivity check | `results/20261113T083527Z_explore-sensitivity_1d08c2/` | 2 tables |

Failed or discarded runs (all kept, see `LEDGER.md`): three parallel training runs killed for thrashing (D007); prototype predictor at temperature 0.1 collapsed, validation loss 0.619 (D010); smoke tests.

## 3. Results (seed 0)

Scores are cosine distances; image score = mean of the top 1% of patch scores. Intervals are 95% percentile bootstraps over specimens. "Effect" = score with defective source minus score with clean source, minus the same contrast on normal specimens (E1 to E3).

### 3.1 Standard metrics (Tube test, 8,400 images, 70 specimens)

| Method | Source | Image AUROC [95% CI] | Pixel AUROC | AUPRO (FPR 0.3) |
|---|---|---|---|---|
| kNN memory bank (PatchCore-style) | none | 0.848 [0.800, 0.891] | 0.864 | 0.797 |
| No-source predictor | none | 0.736 [0.650, 0.807] | 0.861 | 0.656 |
| Unrestricted cross-view | own neighbour view | 0.757 [0.668, 0.831] | 0.833 | 0.644 |
| Normal-prototype (proposed) | own neighbour view | 0.645 [0.573, 0.709] | 0.827 | 0.623 |

Validation loss on held-out normal specimens: unrestricted 0.113, no-source 0.147, prototype 0.196.

### 3.2 Source-swap effects

| Design | Target | Model | Specimens | Effect [95% CI] | Wilcoxon p | Median ratio (DSS = -ratio for defective targets, FAS = ratio for normal) |
|---|---|---|---|---|---|---|
| E1 view swap | defective | unrestricted | 27 | +0.0020 [-0.0105, +0.0138] | 0.61 | +0.0014 |
| E1 view swap | defective | prototype | 27 | +0.0005 [-0.0078, +0.0082] | 0.64 | +0.0001 |
| E1 view swap | normal | unrestricted | 23 | -0.0156 [-0.0311, -0.0026] | 0.09 | -0.0024 |
| E1 view swap | normal | prototype | 23 | -0.0014 [-0.0103, +0.0071] | 0.87 | +0.0024 |
| E2 illumination swap | defective | unrestricted | 36 | +0.0003 [-0.0030, +0.0044] | 0.67 | +0.0002 |
| E2 illumination swap | defective | prototype | 36 | -0.0007 [-0.0033, +0.0015] | 0.64 | +0.0002 |
| E2 illumination swap | normal | unrestricted | 22 | -0.0017 [-0.0047, +0.0012] | 0.26 | -0.0003 |
| E2 illumination swap | normal | prototype | 22 | -0.0025 [-0.0079, +0.0018] | 0.42 | -0.0002 |
| E4 synthetic swap | defective | unrestricted | 27 | +0.0013 [-0.0004, +0.0029] | 0.11 | +0.0010 |
| E4 synthetic swap | defective | prototype | 27 | +0.0017 [-0.0001, +0.0036] | 0.11 | +0.0002 |
| E4 synthetic swap | normal (normal specimens) | unrestricted | 20 | +0.0016 [+0.0008, +0.0025] | 0.0003 | +0.0005 |
| E4 synthetic swap | normal (normal specimens) | prototype | 20 | +0.0018 [+0.0013, +0.0023] | <0.0001 | +0.0010 |

- Suppression would be a **negative** effect on defective targets. None is seen; intervals exclude suppression larger than about 0.01 (E1) or 0.003 (E2) on scores near 0.68.
- E1, normal target, unrestricted: the interval excludes zero in the direction **opposite** to a false alarm, the Wilcoxon test does not agree (p = 0.09), and no multiplicity correction was applied. Treated as inconclusive.
- Denominators for the ratios were never near zero (minimum clean-source score 0.39), so DSS and FAS are well defined here; they are simply near zero.
- Region-restricted (in-mask) raw deltas for defective targets: E1 -0.004 / -0.002, E2 +0.001 / +0.001, E4 +0.001 / +0.000 (unrestricted / prototype). No control adjustment is possible in-mask because normal specimens have no mask.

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

`results/20261113T083527Z_explore-sensitivity_1d08c2/`:

| Method | AUROC, defect views vs defect-free views **within defective specimens** | AUROC, defect-free views of defective specimens vs normal specimens | Top-10 patches include the defect |
|---|---|---|---|
| kNN memory bank | 0.740 | 0.771 | 86% of defect images |
| No-source predictor | 0.423 | 0.873 | 29% |
| Unrestricted | 0.438 | 0.889 | 29% |
| Prototype | 0.427 | 0.765 | 24% |

- The predictors' image-level AUROC comes from defective **specimens** scoring higher in every view, including views labelled defect-free. Within a defective specimen, views that show the defect do not score higher than views that do not (AUROC below 0.5).
- The same population shift is visible, more mildly, in the kNN baseline. Possible causes not yet separated: label noise (defects visible but unlabelled), specimen placement or batch differences, or real whole-object differences. **This also means image AUROC on Tube overstates per-view defect detection for every method here.**
- Median defect area is 0.085% of the frame, about one patch at this resolution.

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
| Real-IAD audit and experiments | **Blocked**: gated dataset, no Hugging Face token on this machine | accept terms on the dataset page, `hf auth login`, download one `realiad_1024` category (2 to 3.5 GB) |
| True clean-to-defective swap of the same specimen | **Not available** in M2AD | controlled capture dataset |
| True re-capture noise floor | **Not available** in M2AD | repeated captures in the controlled dataset |
| I-JEPA encoder | Not run | 2.5 GB model download (CC BY-NC 4.0), about 30 GB feature cache at 448 px or 8 GB at 224 px |
| Reference PatchCore and EfficientAD (anomalib) | Not run | an isolated environment (global environment left untouched) |
| Other 9 M2AD categories | Not run | 15 to 17.6 GB each; 109 GB free |
| Seeds 1 and 2 | Running at time of writing | see section 8 when complete |
| Literature | Limited screen; several items verified from abstracts only; PAR, MANTA and few-shot support-set contamination not read | see `LITERATURE_LOG.md` section C |

## 7. Corrections to the proposal and review found during verification

- CrossJEPA author list is wrong in both documents ("Mohamed, A." should be "Afham, M."; full list in `LITERATURE_LOG.md`).
- PAD benchmark (arXiv:2310.07716) author list in the review is wrong, and the paper is NeurIPS 2023, not arXiv-only.
- GLAD carries an ACM MM '26 proceedings header and DOI; M2AD is stated by its authors as accepted at Pattern Recognition. Both are cited as arXiv-only in the proposal.
- M2AD released metadata: 998 specimens, 119,760 images (paper: 999, 119,880).
- GLAD's "leakage" is normal cues from intact views flowing in; the thesis's "source contamination" is the reverse case (defective source). The proposal's wording is compatible with this, but the distinction should be stated explicitly.

## 8. Suggested next steps (in order)

1. Fix measurement validity before any more swap tests: score only object-foreground patches, or report the in-mask score as the primary quantity, and confirm the model responds to the target's defect within a specimen (within-specimen AUROC above 0.5) before testing suppression.
2. Investigate the normal-vs-defective specimen shift in Tube (view the highest-scoring patches on defect-free views of defective specimens).
3. Higher effective resolution (object crop before resizing) so defects cover more than one patch.
4. A second M2AD category and Real-IAD once access is granted.
5. Controlled capture for the exact swap and the re-capture noise floor.

## 9. Rerun

See `README.md`. Exact commands for every run are in `runs/<run_id>/run.json`.
