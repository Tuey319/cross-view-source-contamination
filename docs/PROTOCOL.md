# Pilot protocol — source-swap evaluation on M2AD (Tube)

Version 1, written 2026-11-13 **before any model output was seen**. Changes after this point go in `DECISION_LOG.md`, not here. Status of everything produced under this protocol: **PILOT** (one category, one encoder, small normal training set). No performance claims.

## 1. Question and quantities

Target image T is fixed. Its anomaly score `a(T | S)` is computed under different sources S. Primary quantity is the **absolute paired change**

    delta(T) = a(T | S_defective) - a(T | S_clean)

- Target shows a defect: negative delta = suppression. `DSS = -delta / (a(T | S_clean) + eps)`.
- Target shows no defect: positive delta = source-induced false-alarm shift. `FAS = delta / (a(T | S_clean) + eps)`.
- `eps = 1e-6`. Scores are cosine distances in [0, 2]; the distribution of the denominator is reported, and ratios are reported as medians alongside absolute deltas. DSS and FAS are never pooled.
- Region-restricted version: same delta computed on the mean patch score inside the target's ground-truth mask (`score_inmask`).

## 2. Data, splits, leakage rules

- M2AD Tube, official split. Train: 30 normal specimens, of which 6 (seed 0 permutation) are held out as validation for the predictors; the memory bank, prototypes and predictors see only the other 24. Test: 20 normal + 50 defective specimens. Split unit is the specimen; `load_manifest` asserts no specimen is in two splits.
- Raw zip is read in place and never modified. Checksums in `DATA_AUDIT.md`.
- Preprocessing: full 1024 px frame resized (bicubic) to 448 px, ImageNet normalisation, DINOv2 ViT-B/14 last-layer patch tokens (32 x 32 x 768), L2-normalised before use.

## 3. Methods compared

| Name | Source use | Notes |
|---|---|---|
| kNN memory bank (PatchCore-style) | none (single view) | nearest-neighbour cosine distance to a random 10% subsample of normal training tokens. Not the reference PatchCore. |
| No-source predictor | none | transformer predicts target tokens from position + target view/illumination only |
| Unrestricted cross-view predictor | free | same transformer, cross-attends to source tokens, linear regression head |
| Normal-prototype predictor (proposed) | restricted | same transformer; output is a softmax (temperature 0.1) weighting over 2,048 frozen k-means prototypes of normal training tokens |

All predictors: 4-layer decoder, width 384, 40 epochs, AdamW, same pairs. Training pairs are normal only: source = the +30 or -30 degree neighbour view of the same specimen; source illumination equals the target's with probability 0.5, else uniform. Source is replaced by a null token with probability 0.1, which gives each cross-view model its own no-source mode.
Patch score = 1 - cosine(predicted, observed). Image score = mean of the top 1% of patch scores (10 of 1,024).

## 4. Swap designs (all on test specimens; each reported separately)

Source is always the +30 or -30 degree neighbour of the target view.

| ID | Design | Clean source | Defective source | Confound | Control |
|---|---|---|---|---|---|
| E1 | View swap (physical) | neighbour view without the defect | other neighbour, defect present and `detectable` | source view direction | the same two-neighbour difference on the 20 normal test specimens, matched on target view and illumination |
| E2 | Illumination-detectability swap (physical) | defective neighbour view under illuminations where the defect is `detectable=False` | same view under illuminations where `detectable=True` | source illumination | same illumination sets on normal specimens, matched on target view/illumination and source view |
| E3 | Cross-specimen swap (physical) | same view/illumination from 3 other normal test specimens (mean) | the specimen's own defective neighbour | specimen identity | own-minus-other-specimen difference on normal specimens |
| E4 | Synthetic exact swap | real clean neighbour image | same image with one pasted darkened patch (seeded) | none (but synthetic) | noise proxies below |

For E1 to E3 the reported effect is `delta - control mean` (difference-in-differences); raw delta and the control distribution are reported next to it.
Sources that are defective but `detectable=False` are excluded from the "defective" arm of E1 and E3.

Visibility strata (from per-view labels): target defective + source defective (**both**); target normal + source defective (**source-only**); target defective + source clean (**target-only**); both clean in a defective specimen (**hidden**); normal specimen (**normal**).

## 5. Controls and noise proxies

- No-source (null token), unrelated source (MVTec AD image), clean source from a different normal specimen: image AUROC under each, per model.
- M2AD has no repeated captures, so there is **no true re-capture noise floor**. Two proxies on normal specimens, named as such: (a) change in `a(T | S)` when only the clean source's illumination changes; (b) change when the clean source comes from another normal specimen.
- An effect is called distinguishable only if its specimen-level confidence interval excludes zero **and** its size exceeds proxy (a)'s typical magnitude.

## 6. Statistics

- Unit of analysis: the specimen. Per-pair deltas are averaged within specimen first. Patches, pixels and images are never treated as independent.
- 95% intervals: percentile bootstrap over specimens, 2,000 resamples; for difference-in-differences the normal control specimens are resampled jointly. Wilcoxon signed-rank test on specimen means as a secondary check.
- Standard metrics: image AUROC (label = defect visible in that view), pixel AUROC and AUPRO (FPR limit 0.3) at 128 px, with specimen-bootstrap intervals for image AUROC.
- Seeds: training seeds 0, 1, 2 per predictor if compute allows; otherwise seed 0 only, stated.
- No multiple-comparison correction is applied in the pilot; everything beyond E1 to E4 primary deltas (stratification by illumination, view, defect type) is **exploratory**.

## 7. Known limits fixed in advance

- One category, 24 normal training specimens: predictors may underfit or memorise.
- 448 px input on a small object: fine scratches may not survive the encoder.
- Physical swaps are quasi-experimental. Only E4 is an exact swap and it is synthetic.

---

# Protocol version 2 — measurement-validity fix

Written 2026-11-13 **before any version-2 feature, model or score existed**. Motivation: version-1 predictors did not respond to the target's own defect (`DECISION_LOG.md` D016). Everything not listed here is unchanged from version 1. Version-1 results stay as recorded.

## V2.1 Changes

1. **Object crop.** For each (specimen, view), a square crop box is computed from the union over the 10 illuminations of pixels with grey level > 40, enlarged by 15% and centred on the object. The crop is resized to 448 px. Masks and synthetic-defect images use the same box. Feature directory: `Tube_dinov2_448crop`. Purpose: about three times more pixels per defect.
2. **Foreground-only training loss.** The predictor loss is the mean cosine distance over the target's object patches only (patch foreground fraction > 0.5).
3. **Foreground-only image score (primary).** Image score = mean of the top 1% of the target's object-patch scores (at least 3 patches). Background patches never enter the score. The kNN baseline uses the same rule.
4. Secondary scores kept: maximum object-patch score; mean in-mask patch score.

## V2.2 Validity gate (must pass before a swap result is interpreted)

For each method, on the standard setting (own neighbour source at -30 degrees, same illumination):

- **Gate statistic:** within each defective specimen, mean image score of views that show a detectable defect minus mean image score of defect-free views. Report the specimen-level mean with a 95% bootstrap interval, and the AUROC of defect views vs defect-free views pooled within defective specimens.
- **Pass:** the interval of the within-specimen difference lies above zero.
- A method that fails the gate is reported as "not a valid instrument for these defects"; its swap deltas are still tabulated but are not interpreted as evidence for or against contamination.

## V2.3 Order of work and stopping rule

1. Features, masks, kNN baseline; check the gate for kNN (the baseline must pass, otherwise the crop itself is at fault).
2. Train no-source, unrestricted and prototype (temperature 1.0) predictors, seed 0; check the gate.
3. Only for methods that pass: swap scoring, paired analysis, then seeds 1 and 2.
4. If no cross-view predictor passes, stop, record the negative result, and do not tune further on the test specimens. Any further change to the method must be chosen on the validation normals plus synthetic defects, not on test labels.

## V2.4 Known remaining limits

- The crop box depends on a brightness threshold; a defect that removes material could change the box slightly.
- The specimen-population shift between normal and defective specimens (D016) is not removed by this fix; all contamination contrasts stay within-specimen (E1, E2, E4). E3 is dropped as a contamination test and kept only with its reference stratum.

# Protocol R1 — Real-IAD view swap (registered 2026-11-15, before any Real-IAD feature, model or score exists)

Pilot on one category, **audiojack**, `realiad_256` (the only resolution downloadable without a fresh Hugging Face token), standard metadata `realiad_jsons/audiojack.json`. Code: `notebooks/realiad.ipynb`. Everything not stated here follows protocol v2 (object crop, object-only loss and score, validity gate, stopping rule).

## R1.1 Units and split
- **Capture set** = (folder, numeric id): 5 simultaneous camera views C1 to C5. Statistical unit for bootstraps = **numeric id** (cluster), because one id can appear in several NG folders and its physical identity is unknown (DATA_AUDIT 1.2).
- **Id-disjoint split:** official test set unchanged. Training capture sets = official train capture sets whose id does **not** occur anywhere in the test set (audiojack: 247 train ids, 58 dropped, 189 kept). 10% of kept ids (seed 0) are held out for predictor validation.
- No OK-vs-NG same-id pairing is used anywhere.

## R1.2 Features
- Background is white. Object = grey level < 200 (fixed before looking at features; check printed in the notebook). Per-image square crop around the object, enlarged 15%, padded with white where it leaves the frame, resized to 448 px; DINOv2 ViT-B/14, last layer, float16. Masks use the same box.
- Synthetic defect (pilots/ablations only): as v2 but object = dark pixels.

## R1.3 Methods
- kNN memory bank (10% token subsample of training capture sets), no-source, unrestricted, prototype (k = 2048, temperature 1.0), all seed 0, same architecture as v2 with 5 camera embeddings and no illumination embedding.
- Training pairs: target camera c, source = one of the other 4 cameras of the same normal capture set, uniformly. 120 epochs (about the same number of training samples as the Tube pilot, whose training set was 3 times larger), source dropout 0.1.

## R1.4 Evaluations per test target (set X, camera c)
`own` (each of the 4 other cameras of X), `none`, `xset` (camera c' from 3 random OK test capture sets, per c'), `unrel` (2 MVTec AD images), `synth` (each clean other camera of X with a synthetic defect).

## R1.5 Validity gate (as V2.2, adapted)
- Standard score: kNN and no-source use `none`; cross-view predictors use the mean over the 4 `own` sources (label-free).
- Gate statistic: within each NG capture set with at least one defect view and one defect-free view, mean score of defect views minus mean score of defect-free views; averaged per id; 95% id-cluster bootstrap (2,000). PASS = interval above zero. Same stopping rule as V2.3.

## R1.6 Contamination contrast (only interpreted for methods that pass)
- **Camera-pair adjustment:** for every (target camera c, source camera c'), m[c, c'] = mean score on OK test capture sets. Adjusted score = score − m[c, c'].
- **Per target:** effect = mean adjusted score with defective-view sources − mean adjusted score with defect-free-view sources, using only sources of the same capture set. Requires at least one of each.
- **Strata:** defective target (both-views vs target-only; negative effect = suppression, DSS) and defect-free target in an NG set (source-only vs hidden; positive effect = false-alarm shift, FAS). Reported separately, with the raw (unadjusted) paired difference beside the adjusted one.
- **Noise proxy (not a re-capture floor):** on OK sets, mean |adjusted score difference| between two clean own sources of the same target.
- **Controls:** image AUROC with `own`, `none`, `xset`, `unrel` sources; E4-style synthetic contrast (synth vs its clean original) on OK and NG targets, labelled synthetic.
- DSS and FAS ratios only where the clean-source score is ≥ 0.05 (check printed).

## R1.7 Known limits fixed in advance
- 256 px source images upsampled by the crop; small defects may be near one patch.
- Cameras see different faces of the part, so a defect may be visible in only some cameras by geometry; "hidden" here means "not labelled in that camera".
- One category, one encoder, one seed: pilot only.

# Protocol R1-IJ — Real-IAD view swap with I-JEPA (registered 2026-11-15, before any I-JEPA feature, model or score exists)

Identical to protocol R1 (same category, release, split, crop, methods, evaluations, gate, stopping rule including seeds 1 and 2 for cross-view predictors that pass, contrast and controls) except the encoder. Purpose: the proposal's second encoder; tests whether the R1 null depends on DINOv2 features.

- Encoder: `facebook/ijepa_vith14_1k` (I-JEPA ViT-H/14, ImageNet-1k), revision `f157467ea509bc356ff9f61fd3c0d840eec5e04e`, `model.safetensors` sha256 `ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8`. Last layer (`last_hidden_state`, all 1,024 patch tokens; I-JEPA has no CLS token), 1,280 dimensions, float16.
- Input: same object crop at 448 px (native 224 px; position embeddings interpolated, `interpolate_pos_encoding=True`), normalised with the checkpoint's mean and std (0.5, 0.5, 0.5).
- Predictor hyperparameters unchanged (width 384; the input projection takes 1,280 dimensions). No tuning on test data.
- Code: `notebooks/realiad.ipynb` with `RIAD_ENC=ijepa`, executed to `notebooks/realiad_ijepa.ipynb`.
- Known limit: hyperparameters were set for DINOv2; a gate failure here would not show that I-JEPA features cannot work.

# Protocol R2 — Real-IAD view swap, more categories and 512 px (registered 2026-11-15, before any R2 feature, model or score exists)

Identical to protocol R1 (DINOv2 ViT-B/14, id-disjoint split, methods, evaluations, gate, stopping rule with seeds 1 and 2 for passing cross-view predictors, contrast, controls) except the data and the object rule. Code: `notebooks/realiad.ipynb` with `RIAD_CAT` / `RIAD_RELEASE`, executed to `notebooks/realiad_<category>.ipynb` and `notebooks/realiad_audiojack_512.ipynb`.

## R2.1 Category selection (metadata only, no scores)
- Ranking: categories by the number of numeric ids that have at least one NG test capture set containing both a defect view and a defect-free view (computed from `realiad_jsons`): mint 357, wooden_beads 192, porcelain_doll 187, plastic_plug 181, toothbrush 175, switch 173, mounts 171, ... (audiojack 135, already done).
- Take the first 4 in rank order that pass an object-mask check on 200 random images (seed 2): (a) median fraction of 3-pixel border marked as object ≤ 0.05 under the category's background rule; (b) visual check that the object mask covers the whole part.
- Outcome: mint, wooden_beads, porcelain_doll **included**; plastic_plug **excluded** (grey table surface visible in side views, border object fraction 0.24 at threshold 60); toothbrush **excluded** (black bristles on black background fall outside the mask, so bristle defects would be ignored by the object-only score); switch **included** (rank 6).
- Resolution check: audiojack `realiad_512` (same split and settings as R1; images resized to the same 448 px crop).

## R2.2 Object rule
- White background (audiojack, switch): object = mean grey < 200, as R1; crop padded with white.
- Black background (mint, wooden_beads, porcelain_doll): object = max(R, G, B) > 60; crop padded with black. Threshold chosen from border statistics at 40 / 60 / 80 before any feature exists.

## R2.3 Reporting
- Per category: gate, image/pixel metrics, E1 seed-averaged effects with noise proxy, as R1. Across categories: the per-category effects side by side; no pooled significance test (categories differ in score scale). A category whose cross-view predictors fail the gate is reported as untested.
- Known limits: one encoder; mint keeps only 94 training ids after the id-disjoint filter; the background rule was set per category from the data audit.

# Protocol S1 — High-overlap stress test of the normal-prototype method (registered 2026-11-15, before any S1 feature, model or score exists)

**Synthetic stress test, not evidence about physical contamination.** R1, R1-IJ and R2 found no measurable contamination with real camera pairs, so the method's purpose (resisting a defective source) could not be tested there. S1 builds the condition under which contamination is expected: a source that overlaps the target almost completely, so a predictor can copy target content, including a defect, from the source. Question: does restricting predictions to normal prototypes reduce defect suppression in that condition, and at what cost?

## S1.1 Data and features
- Real-IAD audiojack, 256 px release, id-disjoint split, object crop and DINOv2 ViT-B/14 448 px exactly as R1 (same feature cache for unaugmented images). Code: `notebooks/stress.ipynb`, which executes the definition cells of `notebooks/realiad.ipynb`.
- **High-overlap source** A(x): the target's own cropped image under a random affine + photometric change: rotation U(-8, 8) degrees, translation U(-5%, 5%) per axis, scale U(0.93, 1.07), brightness and contrast factors U(0.9, 1.1); background fill as the crop. Source camera embedding = target camera.
- **Synthetic defect** x' = `synth_defect(x)` from `realiad.ipynb` (darkened copied object patch), seed (0, image index), on the raw image; x and x' use the clean image's crop box. A(x') uses the same augmentation parameters as A(x), so the defect is in the corresponding place.

## S1.2 Models
- **Stress-trained** unrestricted and prototype predictors (S-unrestricted, S-prototype): R1 architecture and hyperparameters (120 epochs, k = 2048, temperature 1.0, source dropout 0.1); training pairs = (normal target x, source A(x)) with 2 precomputed augmentations per training image, one drawn per epoch. Seeds 0, 1, 2.
- **R1 camera-trained** unrestricted and prototype predictors (seeds 0 to 2, already trained) evaluated under the same sources (no retraining).
- References: no-source predictor and kNN (source-independent).

## S1.3 Evaluations per defect-free test view x (OK sets and defect-free views of NG sets)
- a = s(x' | A(x)) target-only defect; b = s(x' | A(x')) both views; c = s(x | A(x')) source-only defect; d = s(x | A(x)) normal; e = s(x' | none), f = s(x | none). Score = object top-1% as R1.
- Physical (secondary): every test view t, s(t | A(t)) and s(t | none).

## S1.4 Endpoints (per numeric id means, 95% id-cluster bootstrap, 2,000 resamples; seed-averaged per target first)
- Target-defect effect TDE = mean(a - d). **Instrument check:** TDE interval above 0, else the model is reported as untested for S1.
- Suppression SUP = mean(a - b) (positive = the defective source hides the target defect); **suppression ratio SR = SUP / TDE**; false-alarm shift FAS = mean(c - d).
- **Primary comparison (H1):** SR(S-prototype) - SR(S-unrestricted) < 0, paired by id, bootstrap interval below 0. Same comparison reported for the R1 camera-trained models (secondary).
- Cost: image AUROC with no source and with A(source) on physical defects; within-NG-set gate statistic with A(t) vs none.
- Ratios only reported where the TDE interval excludes 0; absolute SUP, FAS and TDE always reported.

## S1.5 Known limits
- Synthetic defects and synthetic overlap: the result shows whether the mechanism works when copying is possible, not that real multi-view systems face this condition (R1/R2 suggest they do not on Real-IAD).
- One category, one encoder, one defect generator.

# Protocol J1 — JEPA-style adaptation of DINOv2 vs frozen DINOv2 (registered 2026-11-16, before any full-length adaptation run)

Design: `docs/superpowers/specs/2026-11-16-jepa-adaptation-design.md`. Plan: `docs/superpowers/plans/2026-11-16-jepa-adaptation.md`. Code: `notebooks/jepa_adapt.ipynb` (training), `notebooks/realiad.ipynb` with `RIAD_ENC=adapt:<run id>` (evaluation). Only the memory and timing probe, the crop cache and 20-step smoke runs exist at registration.

## J1.1 Question
Does JEPA-style training (masked latent prediction, within one image or across cameras) give better anomaly-detection features than frozen DINOv2, beyond what in-domain fine-tuning without prediction gives? "JEPA" here means the training objective applied to DINOv2 ViT-B/14; the I-JEPA ViT-H weights cannot be fine-tuned on the 8 GB GPU and stay as the frozen reference from R1-IJ.

## J1.2 Arms (identical except for the objective)
- F0: frozen DINOv2 ViT-B/14 (existing R1/R2 runs).
- A-inv (control): student sees an affine and photometric augmentation of the crop (S1 ranges), the EMA teacher the unaugmented crop; cosine loss on object patches at corresponding positions (teacher map warped by the same transform).
- A-jepa: context block (85 to 100% of patches) minus 4 target blocks (15 to 20% of patches each, aspect 0.75 to 1.5, centred on object patches; targets restricted to object patches); predictor (6 layers, width 384) predicts the EMA teacher's layer-normalised features of the targets; smooth L1.
- A-xjepa: 0.5 × A-jepa loss + 0.5 × cross-view loss (student sees another camera of the same normal capture set in full; predictor, with source and target camera embeddings, predicts the teacher features of the target camera's object patches).
- All arms: `facebook/dinov2-base`; blocks 8 to 11 and the final norm trained, blocks 0 to 7 frozen; VIC regularisation on the student's output patches per sample (loss + 1.0 × variance + 0.04 × covariance, gamma 1); AdamW lr 1e-4 (5% warmup, cosine), weight decay 0.05, gradient clipping 1.0; EMA momentum 0.996 to 1.0 (cosine); bf16; **batch 12, 12,200 steps** (probe `runs/20261116T053422Z_j1-probe_9a570b`: A-xjepa 5.0 GB, 0.88 s/step at batch 12 on the 8 GB GPU); seed 0; data = 850 training-id normal images of the id-disjoint split (95 validation-id images for validation loss only); 448 px object crop as R1.
- The **EMA teacher** weights at the last step are the adapted encoder. No early stopping, no checkpoint selection.

## J1.3 Evaluation
Each adapted encoder runs the unchanged R1 pipeline (`realiad.ipynb`): feature extraction, kNN, no-source, unrestricted and prototype predictors (seeds 1 and 2 for cross-view predictors that pass the gate), gate, E1 swap, noise proxies, image and pixel metrics.
- **Primary endpoint:** paired difference in image AUROC, arm minus F0, for (a) the kNN memory bank and (b) the unrestricted predictor (seed 0, own-source mean), 95% id-cluster bootstrap over test ids (2,000 resamples) on the same test images.
- **"JEPA beats DINOv2"** for an arm in {A-jepa, A-xjepa} requires its interval above 0 **and** its point estimate above A-inv's. Reported for each of (a) and (b) separately; no other metric can substitute.
- Secondary: pixel AUROC, AUPRO, gate statistic, E1 contamination effects (does adaptation change leakage), collapse diagnostics (feature std, VIC variance term).
- Categories: audiojack 256 px first. wooden_beads and mint (256 px) are registered as replications and run with the same budget if the audiojack runs complete without technical failure, whatever their result.

## J1.4 Known limits
One seed per arm (training cost); a single fixed budget; VIC weights taken from the VICReg ratio rather than tuned; ViT-B only. A negative result means "this JEPA-style recipe at this budget does not beat frozen DINOv2", not that JEPA cannot.

# Protocol J2 — Frozen I-JEPA vs frozen DINOv2 with a shared, validation-selected layer menu (registered 2026-11-16, before any J2 output)

Code: `notebooks/j2_layers.ipynb`. Motivation: R1-IJ compared the encoders only at their last layer (I-JEPA kNN 0.835 vs DINOv2 0.868 on audiojack), but I-JEPA's own evaluations use averaged deep layers, and intermediate layers often carry more local detail. J2 gives both encoders the same options and the same selection rule, so that a JEPA advantage, if any, is not produced by test-set choice.

## J2.1 Design
- Encoders: DINOv2 ViT-B/14 (`facebook/dinov2-base`) and I-JEPA ViT-H/14 (`facebook/ijepa_vith14_1k` at revision f157467), both frozen, both at 448 px on the R1 object crop (with each encoder's own normalisation).
- Feature options (identical menu, depths relative to each encoder's number of blocks):
  - `last` (final normed output, as R1);
  - `mean_last4` (mean of the last 4 hidden states);
  - `d50`, `d67`, `d75` (the hidden state at 1/2, 2/3 and 3/4 depth);
  - `cat50_75` (the L2-normalised d50 and d75 concatenated).
- Detector: kNN exactly as R1:
  - bank = 10% of the patches (rng seed 0) of every training-set image;
  - patch score = 1 − max cosine similarity;
  - image score = mean of the top 1% of object patches.
- **Selection (validation only):** per encoder and category, the option with the highest kNN image AUROC on validation-id normal images vs the same images with one seeded synthetic defect (`synth_defect`, seed (7, idx)). Ties go to the earlier option in the list.
- Categories: audiojack, wooden_beads, porcelain_doll, switch, mint (256 px release).

## J2.2 Endpoints
- **Primary, per category:** test image AUROC on real defects, I-JEPA (selected option) minus DINOv2 (selected option); paired 95% id-cluster bootstrap with 2,000 resamples.
- **"I-JEPA beats DINOv2" in a category** = the interval is above 0.
- **Overall claim:** only if at least 3 of the 5 categories show it and none shows the reverse (interval below 0).
- Secondary: the same comparison at the last layer (the R1-IJ setting) and every option's test AUROC for both encoders, labelled exploratory. A synthetic-defect selection set may favour options that suit darkened-patch defects; this is reported as a limit.

## J2.3 Known limits
Frozen encoders only; kNN detector only; a ViT-H vs ViT-B size difference (so "I-JEPA" here means this released checkpoint, not the JEPA objective in isolation); synthetic validation defects.

# Protocol M1 — Why does adaptation (especially cross-view JEPA) hurt? Feature-mechanism measurements (registered 2026-11-16, before any M1 output)

Exploratory and mechanistic, on saved audiojack 256 px features of F0 (frozen DINOv2), A-jepa, A-inv and A-xjepa (D028). Code: `notebooks/mechanism.ipynb`. No training.

## M1.1 Measurements (test images; unit = numeric id, 95% id-cluster bootstrap with 2,000 resamples)
1. **Within-image homogeneity H:** mean pairwise cosine similarity between the object patches of one image (higher = local detail washed out).
2. **Cross-view set identity R:** retrieval accuracy@1 of mean-pooled object features. A query image's nearest neighbour among all other test images is counted as correct when it comes from the same capture set (a different camera of the same part). Higher = more view-invariant, object-level features.
3. **Defect-patch contrast C:** in defect images, using the saved kNN patch-score maps, (mean score of patches with defect fraction > 0.25) minus (mean score of the other object patches), divided by the standard deviation of the other object patches; averaged per image (higher = local defect sensitivity).

## M1.2 Predictions of the view-invariance hypothesis (D028), stated before computing
- P1: R(A-xjepa) > R(F0), and A-xjepa has the highest R of the four.
- P2: H(A-xjepa) > H(F0).
- P3: C(A-xjepa) < C(A-jepa) < C(F0).

Each prediction holds if the paired difference's interval excludes 0 in the stated direction. Supporting all three = mechanism supported; any reversed = hypothesis contradicted. Mixed results are reported as mixed. No other quantities are added after seeing the results without an "added post hoc" label.

# Protocol J2c — Confirmatory test of the J2 background pattern on untouched categories, with a model-size control (registered 2026-11-16, before any J2c output)

Code: `notebooks/j2c_confirm.ipynb`. J2 (D029) suggested, post hoc, that frozen I-JEPA ViT-H beats DINOv2 ViT-B at 2/3 depth on black-background categories but not on white ones. The layer (`d67`) and the hypothesis both came from looking at J2 test results, so they are confirmed here only on categories that no earlier analysis touched.

## J2c.1 Design
- **Categories:** all Real-IAD 256 px categories that (a) pass the automatic background audit `results/20261116T181017Z_bg-audit_49c36f/` (polarity black or white, border object fraction ≤ 0.05, object fraction 0.02 to 0.85, every camera ≥ 0.01), (b) pass a visual review of the mask contact sheets, and (c) were not evaluated before (excluding audiojack, wooden_beads, porcelain_doll, switch, mint).
  - Visual exclusions: toothbrush (bristles drop out), pcb and usb (light or metal parts drop out on the white background), plastic_plug (R2 audit: grey table in side views).
  - Result: 16 categories, **12 black-background** (bottle_cap, eraser, fire_hood, mounts, regulator, rolled_strip_base, tape, terminalblock, toy, toy_brick, u_block, vcpill) and **4 white-background** (button_battery, end_cap, plastic_nut, transistor1).
- **Encoders, all frozen at 448 px on the object crop (rule by audited polarity):**
  - DINOv2 ViT-B/14 (`facebook/dinov2-base`);
  - **DINOv2 ViT-L/14 (`facebook/dinov2-large`, revision 47b73ee, size control)**;
  - I-JEPA ViT-H/14 (`facebook/ijepa_vith14_1k` at f157467).
- **Layers:** `d67` (hidden state round(2/3 × L): DINOv2-B block 8, DINOv2-L block 16, I-JEPA block 21) and `last`.
- **Detector:** kNN exactly as R1 (10% patch bank of training-set images with rng 0; 1 − max cosine; top-1% object patches).

## J2c.2 Hypotheses and decision rules
- **Per category:** I-JEPA-H minus reference at d67, paired 95% id-cluster bootstrap (2,000 resamples), for reference = DINOv2-B and DINOv2-L.
- **H1 (primary):** over the 12 black-background categories, the mean per-category difference (I-JEPA-H d67 minus reference d67) has a 95% bootstrap-over-categories interval above 0, **and** a one-sided sign test gives p < 0.05. This must hold for **both** references.
  - If it holds for DINOv2-B but not DINOv2-L, the result is reported as "explained by model size".
- **H2 (secondary):** the same on the 4 white-background categories. Expected: no advantage (too few categories for a strong claim; descriptive).
- **Secondary:** the same comparisons at `last`; per-category tables. Nothing else is selected or tuned.

## J2c.3 Known limits
kNN detector only; one checkpoint per family; I-JEPA ViT-H (632M) is still larger than DINOv2-L (304M); background polarity is confounded with whatever else differs between those categories (object material, colour), so a positive H1 shows an association with category type, not that the background causes it.

# Protocol P1 — Frozen-encoder masked latent prediction (JEPA-style scorer), within-view and cross-view (registered 2026-11-16, before any P1 output)

Code: `notebooks/p1_masked.ipynb` (one category per execution). Motivation: the advisor's suggestion (predict normal target representations, score by prediction error) done without adapting the encoder. J1 and D030 showed that encoder adaptation destroys local defect sensitivity; Dinomaly (CVPR 2025) shows that frozen DINOv2 middle-layer features support strong reconstruction-based detection.

## P1.1 Fixed design (no tuning; every value set before any P1 output)
- **Features:** frozen DINOv2 ViT-B/14, hidden state after block 8 (2/3 depth, chosen from the exploratory J2 tables), 448 px R1 crop.
- **Predictor:**
  - 6-layer pre-norm transformer, width 384, 6 heads.
  - Masked target tokens are replaced by a learned mask token, with position and camera embeddings.
  - Output: linear to 768-d.
- **WV** (within-view): target tokens only.
- **XV** (cross-view): target tokens plus k ~ U{0, ..., 4} other cameras of the same capture set during training. Each source is 2×2 average-pooled to 256 tokens, with its own position and camera embeddings, and is never masked.
- **Training:**
  - Data: normal training-set images; validation-id images for logging only.
  - 6,000 steps, batch 16, AdamW lr 3e-4 (300 warmup steps, cosine), weight decay 0.05, bf16, seed 0.
  - Masks: with probability 0.5 a test-style tile pass, otherwise 4 random blocks (5 to 15% of patches each, aspect 0.75 to 1.5, centred on object patches).
  - Loss: 1 − cos on masked object patches.
- **Scoring:**
  - 4 tile passes (4×4-patch tiles, one 2×2 tile-parity pattern per pass; every patch is predicted exactly once, with its whole tile hidden).
  - Patch score = 1 − cos(prediction, actual feature). Image score = mean of the top 1% of object patches.
  - XV is scored with all 4 other cameras (standard), with no source, and with each single other camera (for E1).
- **Baseline:** kNN, R1 algorithm, on the same block-8 features (`kNN-b8`).
- **Fusion:** z(kNN-b8) + z(predictor), standardised by the mean and SD of each score on validation-id normal images (never test). Equal weights, fixed.

## P1.2 Data
- Categories: audiojack, wooden_beads, porcelain_doll, switch, mint (256 px, R1/R2 object rules).
- **audiojack:** its test ids are split by sha256(id) parity. The even ("dev") half was used only for a pipeline smoke check; **audiojack results are reported on the odd ("eval") half only**.
- The other categories are reported on their full test sets. Their kNN-b8 baseline numbers were seen in J2 (exploratory), but no P1 setting is chosen from them.

## P1.3 Endpoints and decision rules (per category: paired image-AUROC difference on eval images, 95% id-cluster bootstrap with 2,000 resamples)
- **Primary H-P1a:** Fusion(kNN-b8 + WV) minus kNN-b8. "The JEPA-style scorer adds to DINOv2 kNN" if the interval is above 0 in ≥ 3 of 5 categories and below 0 in none.
- **H-P1b:** WV minus kNN-b8, same rule ("the JEPA-style scorer alone beats DINOv2 kNN").
- **H-P1c:** XV minus WV, and XV (4 sources) minus XV (no source): does cross-view context help?
- **H-P1d (contamination, thesis question B):** E1 on XV (camera-pair-adjusted single-source effect, R1 definition) on eval targets. **Material contamination** = the suppression-stratum interval excludes 0 in the suppression direction **and** |effect| exceeds the clean camera-swap noise proxy. Reported with % of XV's target-defect effect.
- Validity gate (R1 formula) for every method; pixel AUROC and AUPRO (full test) as secondary.

## P1.4 Known limits
One seed in this protocol (seeds 1 and 2 only if time allows, decided before seeing seed-0 results: they are added for any category where H-P1a or H-P1d is borderline, i.e. an interval within 0.005 of 0). DINOv2-B only. The block-8 layer was suggested by J2 test tables (exploratory), which favours kNN-b8 and the predictor equally.

## P1.5 Addendum (registered 2026-11-17, after J2c and before any full P1 output; only the smoke run existed)
J2c (D033) showed that block 8 is not reliably better than the last layer for DINOv2-B kNN (better in 9 of 16 untouched categories). kNN-b8 alone is therefore not a safe stand-in for "DINOv2 kNN".
- **Added comparator `kNN-last`:** the R1 last-layer DINOv2-B kNN run on the same crop, bank rule and test images (newest completed `riad-knn` run with feature set `realiad_<category>_256_dinov2_448crop`), restricted to the same eval images.
- **Added comparisons:** kNN+WV, WV, kNN+XV and XV, each minus kNN-last. The P1.3 rule applies (CI above 0 in ≥ 3 of 5 categories, below 0 in none).
- **Claim rule:** a P1 method may be described as beating DINOv2 kNN only if the rule holds against **both** kNN-b8 and kNN-last.
- kNN-last has no validation-image scores, so it is not fused. The registered fusion stays kNN-b8 + predictor.

# Protocol J3 — Confirmatory test of brief invariance adaptation (`inv.short`) vs frozen DINOv2 on untouched categories (registered 2026-11-17, before any J3 output)

Code: training by `notebooks/jepa_adapt.ipynb` (variant `inv:short`, with `J1_LITE=1` so no frozen-feature cache is written); scoring and analysis by `notebooks/j3_confirm.ipynb`; chain `runs/_j3_chain.sh`.

**Origin:** the exploratory D026 diagnosis variant `inv.short` beat frozen DINOv2-B kNN on audiojack: 0.891 vs 0.868, +0.022 [+0.011, +0.033] (D035).
- inv.short = the J1 A-inv objective at 10% of the J1 steps, i.e. 1,220.
- It was 1 of 4 variants, on the development category, and noticed after the fact. It is a hypothesis, not a finding.

## J3.1 Design
- **Categories:** the 16 J2c categories (12 black-background, 4 white-background; polarity from the background audit `results/20261116T181017Z_bg-audit_49c36f/`). None was used for any adaptation before. Audiojack (development) is excluded.
- **Method (fixed; identical to run `20261116T180405Z_j1-adapt-inv_1d87aa` except for the category):**
  - J1 A-inv objective; blocks 8 to 11 and the final norm of DINOv2-B are trained.
  - 1,220 steps, batch 12, seed 0.
  - Training data: the category's normal training-split images, with validation ids held out as in J1.
  - Features come from the EMA teacher.
- **Scoring (J2c code path, unchanged):** 448 px object crop; kNN bank of 10% of the patches of each training image (rng 0); patch score 1 − max cosine; image score = mean of the top 1% of object patches.
  - Adapted last layer (post-norm) vs frozen DINOv2-B last layer, both computed in the same run per category.
  - Frozen DINOv2-B d67 (hidden state 8, identical for both models because blocks 0 to 7 are frozen) is computed as a secondary reference.
- **Reproducibility check:** frozen DINOv2-B last-layer AUROC must match the saved J2c value within 0.002. A category that fails is flagged and reported.

## J3.2 Hypotheses and decision rules
- **Per category:** paired image-AUROC difference (adapted minus frozen, last layer); 95% id-cluster bootstrap, 2,000 resamples.
- **H-J3 (primary):** over the 16 categories, the mean difference has a 95% bootstrap-over-categories interval above 0 **and** a one-sided sign test gives p < 0.05.
- **Secondary:**
  - Adapted last minus frozen d67, same rule ("beats DINOv2-B kNN at both layers").
  - Black and white subsets (descriptive).
  - Training diagnostics: feature std and the collapse flag.
- **Claim rule:**
  - "Brief invariance adaptation improves DINOv2 kNN" only if H-J3 holds.
  - "Beats DINOv2-B kNN at either layer" only if the secondary rule also holds.
  - Either way the result is about the J1 *control* objective, not a JEPA objective.

## J3.3 Known limits and operations
- One seed; one step budget (1,220, not tuned); kNN detector only; DINOv2-B only.
- **Disk:** after a category's training run completes **and** its scoring succeeds, that run's resume checkpoint `checkpoints/last.pt` (about 0.97 GB) is deleted. The final EMA teacher `encoder.pt`, whose sha256 is in `metrics.json`, is kept. Each deletion is logged in `runs/_j3_deleted.log`.
- **Scheduling:** J3 runs alongside P1; together they use about 5 GB of the 8 GB GPU. J3 is paused if P1's training rate drops below 1/2.5 of its rate when running alone (sign of memory paging, D032).

# Protocol B1 — A predictor that can leak: does the normal-prototype restriction remove a real leak? (SYNTHETIC; registered 2026-11-17, before any B1 output)

**Synthetic stress test, not evidence about physical contamination.**
- Design approved by the user on 2026-11-16 (`docs/superpowers/specs/2026-11-16-leaky-predictor-design.md`), with these thresholds: instrument check SR(L-unrestricted) > 10%; practical H1 = at least half of the leak removed.
- Code: `notebooks/b1_leaky.ipynb`. It executes the definition cells of `stress.ipynb`, so S1's data, self-copy sources A(x), synthetic defects, scoring (a to f, g, h) and analysis code are unchanged.
- Reason: S1 could not create material leakage (0.3% of the target-defect effect), so the defence was never tested against a leak.

## B1.1 The one change from S1: position-matched residual queries
- Query at grid position p = q_pos[p] + target-camera embedding + W·src[p].
  - p' = p, because the self-copy source is aligned up to the S1 augmentation (shift ±5%, rotation ±8°, scale 0.93 to 1.07).
- **L-unrestricted:** pred[p] = U·src[p] + head(h[p]).
  - **U is initialised to the identity.** This is my call; the design did not fix it. The model starts as a copy of the aligned source token, so leaking is possible from step 0, and training decides how much copying to keep.
- **L-prototype:** the queries also see src[p], but the output stays softmax(head(h)/τ)·prototypes (k = 2048, τ = 1.0, k-means as in R1 and S1). There is no residual path.
- Source dropout (0.1) and no-source scoring remove both source paths (query term and residual).
- **Everything else is as S1:**
  - R1 hyperparameters: 120 epochs, batch 24, lr 3e-4, width 384, 4 decoder layers, 6 heads; best checkpoint by validation loss.
  - Self-copy training pairs (2 precomputed augmentations per training image).
  - Seeds 0, 1, 2.

## B1.2 Endpoints and decision rules (S1.4 definitions: seed-averaged per target, per-id means, 95% id-cluster bootstrap with 2,000 resamples)
- Reported for L-unrestricted, L-prototype, and the S1 stress-trained references (existing `s1-score` runs reused): TDE = a − d, SUP = a − b, SR = SUP / TDE, FAS = c − d.
- **Instrument check:** the lower bound of the SR(L-unrestricted) interval is above 0.10. If not, B1 reports "could not induce material leakage" and H1-B is not tested.
- **H1-B (primary):** SR(L-prototype) − SR(L-unrestricted), paired by id, interval below 0, **and** the point estimate of the reduction (SR_u − SR_p) / SR_u is at least 0.5.
- **Cost:**
  - Image AUROC on physical defects with the self-copy source A(t) and with no source.
  - The within-NG-set gate statistic, for every arm.
- **Secondary check (seed 0 only):** the R1 E1 evaluation with real other-camera sources (R1 `score()` and E1 definitions; seed-0 models). Expected: little leakage, because p' = p is not a correspondence across cameras. This is a check that the leak needs alignment, not a hypothesis test.

## B1.3 Known limits
- Synthetic defects and synthetic overlap; audiojack only; DINOv2-B only.
- The residual path is an engineered leak, not a published model. B1 tests whether the prototype restriction can remove a leak when one exists, not whether real systems leak.

## B1.4 Addendum: control arm with matched source paths (registered 2026-11-17, after the B1 primary result of D039 and before any output of the new arm)

**Synthetic, as B1. A follow-up control, not part of the original registration.**
- Reason: the two B1 arms differ in two ways.
  - The output restriction (prototype span against free token space).
  - The residual path U·src[p]: L-unrestricted has it, L-prototype cannot (its output must stay in the prototype span).
  - So B1 shows that the prototype predictor leaks far less than a predictor with a copy path. It does not show which of the two differences is responsible.
- **New arm, Q-unrestricted:** L-unrestricted without the residual path.
  - Query at p = q_pos[p] + target-camera embedding + W·src[p]; pred[p] = head(h[p]), a linear head to token space.
  - Its source paths (cross-attention and the query term) are exactly L-prototype's. The two differ only in the output layer.
- Everything else as B1.1: data, self-copy pairs, hyperparameters, 120 epochs, best checkpoint by validation loss, seeds 0, 1, 2, scoring a to h, S1.4 analysis code.
- Code: `notebooks/b1_addendum.ipynb`. It executes the definition cells of `b1_leaky.ipynb`; the existing B1 runs are reused from the cache. `LeakyPredictor` gets a `residual` flag whose default is B1's behaviour.
- **Endpoints** (S1.4 definitions): TDE, SUP, SR, FAS for Q-unrestricted; SR(L-prototype) − SR(Q-unrestricted), paired by id, using the existing L-prototype score runs.
- **Decision rules, fixed now:**
  - Instrument check, as B1.2: the lower bound of the SR(Q-unrestricted) interval is above 0.10.
  - **H1-B2 (output restriction with matched source paths):** tested only if the instrument check passes. Supported if the interval of SR(L-prototype) − SR(Q-unrestricted) is below 0 **and** the reduction (SR_q − SR_p) / SR_q is at least 0.5.
  - If the instrument check fails: H1-B2 is "not tested (no material leak without the residual path)". The B1 leak is then attributed to the residual path, and the B1 conclusion is limited to: a predictor restricted to normal prototypes, which cannot contain a copy path, leaks far less than an unrestricted predictor that has one. The SR difference is still reported with its interval, labelled descriptive.
  - Descriptive in both cases: SR(L-unrestricted) − SR(Q-unrestricted), paired by id (what the residual path adds).
- **Cost:** as B1.2 (image AUROC on physical defects with A(t) and with no source; within-NG-set gate statistic).
- No real-camera secondary check for this arm. B1's seed-0 check already covers the stronger L-unrestricted.
- **Exploratory analyses of the B1 and B1.4 outputs** (post hoc: the B1 point estimates were known when these were listed; not hypothesis tests; id-cluster bootstrap, 2,000 resamples, seed-averaged per target first):
  - X1: SR per training seed, per arm.
  - X2, source use: normal benefit NB = mean(f − d) (how much a clean source lowers a normal target's score) and TDE gain = mean((a − d) − (e − f)), per arm.
  - X3, physical defects: image AUROC with A(t) minus image AUROC with no source, per arm, and the prototype-minus-unrestricted difference of those changes (ids resampled, AUROC recomputed).
  - X4: change in the within-NG-set gate statistic, A(t) minus none, per arm, and the same between-arm difference.
- `B1_SMOKE=1`: 2 epochs, seed 0, tagged smoke.
- Limits: as B1.3.
