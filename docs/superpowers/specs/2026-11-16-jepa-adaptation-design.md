# Design: JEPA-style encoder adaptation vs DINOv2 (protocol J1)

Date 2026-11-16. Status: draft for approval.

## Intent

The user wants JEPA to beat DINOv2, following the advisor's suggestion: predict the normal target representation in latent space, score anomalies by prediction error, and make it robust with prototypes. The thesis needs this as a **fair test**: JEPA may lose, and that is reported. A win counts only if JEPA beats DINOv2 under the same data, the same training budget, settings fixed before test outputs exist, and paired id-level statistics.

## What we know going in

- A frozen I-JEPA ViT-H/14 encoder is weaker than frozen DINOv2 ViT-B/14 on Real-IAD audiojack (D022): kNN image AUROC 0.835 vs 0.868, predictors 0.65 to 0.68 vs about 0.77.
- EPAR (arXiv:2611.09521, WACV 2027) adapts a DINO encoder with I-JEPA-style masked embedding prediction and patch-level VIC regularisation, and gains over frozen encoders on MVTec 3D-AD. It works within one image, not across views.
- Hardware: RTX 5070 laptop, 8 GB VRAM, 32 GB RAM. Fine-tuning I-JEPA ViT-H (632M parameters) does not fit. Meta released no ViT-B I-JEPA. So **"JEPA" here means JEPA-style training of a ViT-B/14 initialised from DINOv2**, not the original I-JEPA weights. Frozen I-JEPA ViT-H stays as the existing reference (R1-IJ).

## Goals

1. Test whether JEPA-style adaptation gives better anomaly-detection features than frozen DINOv2 on Real-IAD.
2. Test a cross-view JEPA objective (predict another camera's latent features), the advisor's idea and the thesis's novelty angle relative to EPAR.
3. Separate "JEPA helps" from "any in-domain fine-tuning helps" with a matched non-predictive control.
4. Feed the adapted encoders into the existing pipeline unchanged, so gate, E1 source swap (contamination) and S1 results come out for every arm.

## Non-goals

- Beating published Real-IAD state of the art.
- Fine-tuning ViT-H, or any encoder other than DINOv2 ViT-B/14.
- Retuning the downstream predictors per arm.

## Anti-goals (a "win" under these would not count)

- Choosing any setting, checkpoint or arm by looking at test results.
- Giving the JEPA arms more steps, data, unfrozen layers or tuning than the control.
- Reporting only the category or metric where JEPA wins.

## Arms (all start from `facebook/dinov2-base`, same trainable layers, steps, data, optimiser, seed)

| Arm | Objective | Role |
|---|---|---|
| F0 frozen | none (existing R1/R2 features) | baseline |
| A-inv control | invariance: student sees an augmented crop, EMA teacher sees another; match patch features of the same object locations (cosine), plus patch-level VIC | "in-domain fine-tuning without prediction" |
| A-jepa | within-image JEPA (EPAR-style): context encoder sees the image with 4 foreground blocks masked; ViT predictor predicts the EMA target encoder's features of the masked blocks; smooth-L1 plus patch-level VIC | JEPA, within view |
| A-xjepa | A-jepa loss + cross-view loss: predictor sees the source camera's context features and predicts the EMA target encoder's features of the target camera's object patches (both cameras from the same normal capture set) | JEPA, across views (novel) |

Shared training settings, fixed before any run (EPAR and I-JEPA defaults, adjusted only for 8 GB):
- Trainable: last 4 of 12 transformer blocks plus the final norm. Earlier blocks frozen. EMA momentum 0.996 to 1.0 cosine. AdamW, lr 1e-4 (cosine, 5% warmup), weight decay 0.05. bf16 autocast, gradient checkpointing.
- Input: the same 448 px object crop as R1/R2. Batch about 8 to fit memory, set by a memory probe before the protocol is registered, and the same for all arms.
- Budget: the same number of optimiser steps for every arm. Target about 3 h per arm on audiojack; the exact count is fixed after a timing probe and before registration.
- Data: training ids of the id-disjoint split only, normal images only. Validation ids are held out.
- Checkpoint: the last step. No early stopping on anything test-derived. Validation loss is logged; a collapse check (feature standard deviation and the VIC variance term) is logged too.

## Evaluation

- Each arm's encoder is plugged into `realiad.ipynb` as a new `ENCS` entry (base model plus the saved state dict and its sha256). Features are extracted with the same crop and resolution, then the unchanged pipeline runs: kNN, no-source, unrestricted and prototype predictors (seeds 0 to 2 for those that pass the gate), gate, E1 swap, noise proxies.
- **Primary endpoint:** paired difference in kNN image AUROC, arm minus F0, with a 95% id-cluster bootstrap. "JEPA beats DINOv2" = A-jepa or A-xjepa interval above 0 **and** above A-inv's point estimate. The same comparison for the unrestricted predictor is co-primary, because the thesis method is predictor-based.
- **Secondary:** pixel AUROC, AUPRO, the validity gate statistic, E1 contamination effects (does adaptation make the predictors leak more, which is the B question), S1 rerun on the adapted features if time allows.
- **Categories:** pilot on audiojack 256. Replication on wooden_beads and mint (one white-background and two black-background categories) is registered now and runs only if the pilot finishes without technical failure, whatever its result.

## Compute estimate

Per category: 3 arms × (about 3 h training + 0.3 h extraction + about 2.5 h pipeline) ≈ 17 h. Pilot plus 2 replications ≈ 2 days of overnight GPU time. About 4 GB of features per arm per category on disk (209 GB free).

## How it gets built

- A new notebook `notebooks/jepa_adapt.ipynb` holds the adaptation code (dataset of crops, masking, predictor, the three losses, EMA, training loop with the existing `Run` / `find_run` provenance, resumable checkpoints). It reuses the config, data and crop cells of `realiad.ipynb`, as `stress.ipynb` does.
- `realiad.ipynb` gains an encoder-loading branch for adapted checkpoints (`RIAD_ENC=adapt:<run_id>`). The feature directory name includes the arm and run id.
- A summary across arms extends `summary.ipynb` (one more grouping column).
- Protocol J1 is appended to `docs/PROTOCOL.md` and committed **after** the memory and timing probes and **before** any adapted encoder is trained for real.

## Risks

- Collapse (EPAR reports it without VIC). Mitigated by VIC and the logged collapse check; a collapsed arm is reported as failed, not retuned on test data.
- 8 GB memory at 448 px with an EMA copy and a predictor. Fallbacks, fixed before registration if the probe needs them: fewer trainable blocks, or batch 4 with gradient accumulation.
- A-xjepa's cross-view target may be ill-posed, because cameras see different surfaces. That is why it keeps the within-image loss too.
- JEPA may not beat DINOv2. That is a valid, reportable result.

## Calls made in the self-review (builder check)

- A-inv augmentation = the S1 affine and photometric augmentation (`stress.ipynb`), so no new augmentation is designed.
- A-xjepa pairs: target = one camera of a normal training capture set; source = one of the other 4 cameras, uniform (as `Pairs` in R1). Predictor input = source context tokens plus target-position mask tokens with target and source camera embeddings; targets = the EMA encoder's object patches of the target camera.
- Pixels: training crops are decoded once into a uint8 448 px memmap under the arm-independent cache, so all arms read identical inputs and the zip is not a bottleneck.
- Loss weights: A-xjepa = 0.5 × within-image + 0.5 × cross-view, so its total prediction weight equals A-jepa's.

## Left to the builder

Predictor depth and width (default: 6 layers, width 384, as the I-JEPA small predictor), block-sampling scales (I-JEPA defaults), the VIC weights (EPAR defaults), and the exact batch and step count from the probes. Each is recorded in the protocol before registration.

## Approaches considered

1. **JEPA-adapt then cross-view JEPA (chosen by the user, 2026-11-16).** Best odds, and it plugs into the existing pipeline.
2. Cross-view JEPA end-to-end only. Higher risk, and without the within-image arm a loss can't be attributed.
3. Tuning frozen I-JEPA layers and resolution. Low odds, and only one encoder would get tuned, which is unfair.
