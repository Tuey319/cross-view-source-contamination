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
