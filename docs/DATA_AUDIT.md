# Data audit

Audit date 2026-11-13. Everything below was read from the named source on that date; anything not inspected is marked **not inspected**.

## 1. Real-IAD — BLOCKED

| Item | Finding | Source |
|---|---|---|
| Host | Hugging Face `Real-IAD/Real-IAD`, revision `6713deac…`, last modified 2025-10-24 | Hugging Face API |
| License | CC BY-NC-SA 4.0 | Hugging Face API (`cardData.license`) |
| Access | `gated: auto` (must be logged in and accept terms) | Hugging Face API |
| Size | 125 files, 622 GB total. `realiad_raw/<category>.zip` 5.9 to 39.9 GB each; `realiad_1024/<category>.zip` about 1.8 to 3.5 GB each | Hugging Face API file list |
| Views | 5 cameras per specimen (C1 top, C2 to C5 oblique) | third-party docs (anomalib), **not verified on the data** |
| Specimen / view pairing, per-view labels, lighting metadata | **not inspected** | — |
| Same specimen captured clean and defective | **not inspected**. By design each physical part is either OK or NG, so pre/post-defect pairs are not expected, but this was not checked on the data. | — |

**Blocker:** no Hugging Face token on this machine (`LocalTokenNotFoundError`). Nothing was downloaded.
**To continue:** accept the terms at `https://huggingface.co/datasets/Real-IAD/Real-IAD` with a Hugging Face account, run `hf auth login`, then download one `realiad_1024/<category>.zip` (2 to 3.5 GB) and its JSON metadata and repeat the audit in section 2 on it.

## 2. M2AD — audited (metadata for all 10 categories; images for Tube only)

| Item | Finding | Source |
|---|---|---|
| Host | Hugging Face `ChengYuQi99/M2AD` (the repository linked from the official project page), revision `05abc5d03167354a7ef98541236b5c0bd00abadf`, last modified 2025-06-03 | project page, Hugging Face API |
| License | Apache-2.0 | Hugging Face API + dataset card front matter |
| Access | not gated | Hugging Face API |
| Size | 164.4 GB; 10 category zips of 15.0 to 17.6 GB; `jsons.zip` 1.1 MB | Hugging Face API |
| Downloaded | `jsons.zip` sha256 `bbeaa75c231c981e443c818859a701fcc0daf1769065abd91631f7e676725980`; `Tube.zip` 16,709,077,850 bytes sha256 `2cee61f6f72e24c9968995a657a76f0c2de525f854a7a48fb089c517513a1c9b` | local |
| Integrity | Tube: all 12,000 manifest image paths and all mask paths exist in the zip; no image in the zip is absent from the manifest | checked locally |
| Image format | 1024 x 1024 RGB PNG; object occupies roughly the central third on a black background (2 images viewed) | local |

### 2.1 Structure (from `meta_unsupervised.json`, all categories)

- Fields per image: `img_path`, `view` (000 to 330 in 30 degree steps, 12 values), `illumination` (01 to 10), `object_name`, `object_anomaly`, `image_anomaly`, `mask_path`, `seg_path`, `detectable`.
- Path pattern: `<Category>/<Good|NG>/<object_name>/A<view>_I<illum>.png`; masks `<Category>/GT/<object_name>/A<view>_mask.png`.
- Every specimen has exactly 120 images (12 views x 10 illuminations). The physical meaning of the 10 illumination IDs is **not documented in the metadata** (not inspected in the paper).
- Split: train = 30 normal specimens per category (29 for Dice); test = 20 normal + 50 defective (49 for Holder). No specimen ID appears in both splits (checked).
- Totals: **998 specimens, 119,760 images.** The paper and project page state 999 specimens and 119,880 images. Discrepancy of one specimen is unresolved.
- Defect type and count are encoded in the NG `object_name` (for example `damage_1_hole_1_scratch_1_048`).

### 2.2 What M2AD does and does not support for source-swap tests

| Requirement | Supported? | Evidence |
|---|---|---|
| Multiple views of the same specimen, synchronised set | Yes | 12 views per specimen |
| Per-view defect visibility labels | Yes | `image_anomaly` and mask are per (specimen, view). Within one view the label never changes with illumination (0 of about 600 NG view-groups per category are mixed). |
| Per-illumination visibility | Partly | `detectable` is per image. Tube: 774 of 5,050 anomalous-view images are `detectable=False`. Criterion used by the authors for this flag is **not verified**. |
| Visibility cases (target-only, both, source-only) from physical data | Yes in 9 of 10 categories | Number of defective specimens whose defect is visible in fewer than 12 views: Bird 29, Car 23, Cube 8, Dice 31, Doll 26, Holder 26, Motor 0, Ring 11, Teapot 30, Tube 30 (of 50, Holder of 49). |
| Hidden-defect case (defective specimen, defect in neither selected view) | Yes | same specimens: pairs of defect-free views |
| **Same specimen captured clean and then defective** | **No** | Good and NG folders hold different physical objects; no pre/post-defect capture exists. |
| **Repeated capture of the same (specimen, view, illumination)** | **No** | exactly one image per configuration. No true re-capture noise floor. |
| Mask per illumination | No | one mask per view |

**Consequence:** on M2AD the proposal's swap can only be approximated (view swap, illumination-detectability swap, cross-specimen swap) or simulated (synthetic defect on the same source image). See `DECISION_LOG.md` D004 and `PROTOCOL.md`.

### 2.3 Tube category (pilot)

- 12,000 images: train 30 normal specimens (3,600 images); test 20 normal specimens (2,400 images) and 50 defective specimens (6,000 images, of which 5,050 show the defect and 950 do not).
- Mask statistics are written by `eval_swap.py prep` into its run directory.

## 3. Local MVTec AD copy (used only as "unrelated source" images)

- Path `C:/Users/tueyc/Hackathon/Evidently/data/mvtec_ad_cache`, 5.0 GB, pre-existing on this machine, license file CC BY-NC-SA 4.0. Read-only use; provenance of this copy was not verified.

## 4. Controlled capture dataset

- Does not exist yet. It is the only route to (a) a true same-specimen clean-to-defective source swap and (b) a true re-capture noise floor. Nothing in this repository substitutes for it.
