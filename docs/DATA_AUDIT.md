# Data audit

Audit date 2026-11-13. Everything below was read from the named source on that date; anything not inspected is marked **not inspected**.

## 1. Real-IAD — metadata audited for all 30 categories; images inspected for one (audiojack, 256 px)

Access was granted on 2026-11-13 after the account accepted the dataset terms.

| Item | Finding | Source |
|---|---|---|
| Host | Hugging Face `Real-IAD/Real-IAD`, revision `6713deac4c5fb286c2139b2d674258a25af5ddde`, last modified 2025-10-24 | Hugging Face API |
| License | CC BY-NC-SA 4.0; copyright Rongcheer Industrial Technology (Suzhou); research use only | `ReadMe.txt`, dataset card |
| Access | gated, auto-approved | dataset card |
| Size | 622 GB total. Per category: `realiad_256` 91 to 240 MB, `realiad_512` 290 to 906 MB, `realiad_1024` 1.0 to 3.5 GB, `realiad_raw` 5.9 to 39.9 GB | Hugging Face API |
| Downloaded | `realiad_jsons.zip` sha256 `7299bfee9d8c90e4caf72f49dd1340ce425cdcd2a5f32c70339ddc2123a2c27f`; `realiad_256/audiojack.zip` 91,488,387 bytes sha256 `de5fcc152fa175495620f2f4a40baca9126660a01312515f74536cc7ace2ebe1` | local |
| Metadata variants | `realiad_jsons/` (standard), `realiad_jsons_sv/` (single view), `realiad_jsons_fuiad_{0.0,0.1,0.2,0.4}/` (noisy training sets); 30 categories each. Only the standard set was audited. | zip listing |

### 1.1 Structure (standard metadata, all 30 categories)

- Path pattern: `<OK | NG/<defect code>>/S<id>/<category>_<id>_<OK | NG_<code>>_C<1-5>_<timestamp>.jpg`. Fields: `category`, `anomaly_class`, `image_path`, `mask_path`. All 151,050 paths parse.
- A **capture set** = one (folder, id) = 5 simultaneous images (cameras C1 to C5, one shared timestamp). No lighting or illumination field exists.
- Labels are per view: inside an NG capture set, views that do not show the defect have `anomaly_class = OK` and no mask. Mask presence matches the label in every row (0 mismatches).
- Totals: 151,050 images; 51,329 anomalous views and 26,881 defect-free views inside NG capture sets.
- Split: train = OK only (about 167 to 252 ids per category); test = OK ids (same count) plus all NG capture sets. No (folder, id) is in both splits.
- Visibility: in most NG capture sets some of the 5 views show the defect and some do not, so target-only, both-views, source-only and hidden cases can all be built from physical data, with far more specimens than M2AD (roughly 130 to 380 NG ids per category).

### 1.2 The specimen-ID question (unresolved, and it matters)

- **Observation:** the same numeric id appears in several folders. Typical audiojack id: one OK capture set (2023-10-21, in the *training* split), then one capture set in each defect folder two days later (`NG/HS`, `NG/QS`, `NG/ZW`, `NG/BX`, in time order, all in the *test* split). In audiojack 122 of 504 ids follow this exact pattern; about 109 to 169 ids per category appear in both OK and NG folders.
- **If an id is one physical part**, Real-IAD would contain clean-then-defective captures of the same specimen (what the proposal needs), and the official split would place the same physical part in train (clean) and test (defective).
- **Evidence checked:**
  1. Paper (arXiv:2403.12580, section 3.1, read): says defects were created manually and "these normal and anomaly objects are sent to the prototype machine". It does **not** say whether a part was imaged before and after its defect, nor what the id denotes.
  2. Evaluation tool pattern in the dataset card treats `<category>_<id>_<class>` as the sample key, i.e. id plus defect class. Not decisive.
  3. Images (audiojack ids 0004 and 0007, all five sessions viewed): same part type and similar placement; a stain visible in the `ZW` session is not visible in the later `BX` session, so defects are either not cumulative or the parts differ.
  4. Instance-retrieval test (script `src/realiad_identity_check.py`, now Appendix A of `notebooks/experiment.ipynb`; run `20261113T134620Z_realiad-identity_033161`): querying each defect-free view from an NG session against the same camera's OK-session images of all 493 ids, the same-id image is top-1 in 0.7% of 1,226 queries (chance 0.2%), top-5 in 1.7%, median rank 337 of 493. **No evidence that a shared id is the same physical part.**
- **Limits of that test:** 256 px images of mass-produced parts, placement differs between sessions, and there is no positive control with known identity, so the test could miss true identity. The result is "not supported", not "refuted".
- **Decision:** treat ids as **not** establishing physical identity. Do not use OK-vs-NG same-id pairs as a clean/defective swap. Because identity cannot be excluded either, any Real-IAD split used in this thesis should be disjoint by numeric id across train and test. The question should be put to the authors (realiad4ad@outlook.com).

### 1.3 What Real-IAD supports for source-swap tests

Used in protocol R1 (D021): audiojack 256 px, id-disjoint split (247 train ids, 58 dropped because they occur in test). 406 NG capture sets contain both defect and defect-free views, enough for a within-set camera-swap quasi-experiment. Images have a white background (object = grey < 200).

| Requirement | Supported? | Evidence |
|---|---|---|
| Multiple simultaneous views per specimen | Yes | 5 cameras, shared timestamp |
| Per-view defect visibility labels and masks | Yes | per-row `anomaly_class`, masks |
| Visibility cases from physical data | Yes | 26,881 defect-free views inside NG capture sets |
| View-swap quasi-experiment (as E1 on M2AD) | Yes | within a capture set |
| Same specimen captured clean and then defective | **Not established** | section 1.2 |
| Repeated capture of the same state (re-capture noise floor) | **Not established** | same question; even if ids were identity, the NG sessions image the part in a different defect state |
| Lighting metadata / illumination variation | No | no field; single ring light per paper |
| Pose stability between sessions | No | placement visibly shifts between sessions |

### 1.4 Backgrounds and object masks (R2 audit, 2026-11-15)

Downloaded with the user's Hugging Face login, revision `6713deac4c5fb286c2139b2d674258a25af5ddde` (sha256):
`realiad_256/mint.zip` b4d0244a158e4dbd38f6c695f8fc2c9cb745581156fbac183b349f574f31e360; `wooden_beads.zip` dd6ef1cfc70dba25ed6b636e37a62d0fd0760116891fb4c1ded74ae844e336c4; `porcelain_doll.zip` 278e9e132b702857211e864fa6dc7dc5b88874023d395d492521474e5fa040b5; `plastic_plug.zip` 34f88eca6d3a9e23a894a9c83bf15812a915709b036ae41f22bdb198aeb334c8; `toothbrush.zip` dafb79bac0b16f2386cf7d62748d800131154dbbbb14b6cb11a74758c571dff3; `switch.zip` 4d19b1ba2e2f5efe72e36218af31693c3b4bc56c13cc3f6490c7a0e06e7d8e96; `mounts.zip` 219472e066b4e5e4ee505a746fa93f5c6e56fa8afc54660366d7c5c8f5c45dcc; `realiad_512/audiojack.zip` 1b82e7fdf859e238e93f36c908e75685c0bdc77104d75e640f357362b702b1e3.

- Backgrounds differ by category: audiojack and switch are white; mint, wooden_beads, porcelain_doll, plastic_plug, toothbrush and mounts are black (border median grey 0 to 22). The R1 rule (grey < 200) marks almost the whole frame as object on black backgrounds, so R1 does not transfer unchanged.
- On black: max(R, G, B) > 60 isolates the part for mint, wooden_beads, porcelain_doll and mounts (border object fraction median 0.000). It fails for plastic_plug (grey table in side views) and toothbrush (black bristles drop out of the mask).
- All categories: 256 x 256 (or 512 x 512) images, about 5,000 per category, 5 cameras.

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

### 1.5 Full background audit of all 30 Real-IAD 256 px categories (2026-11-16)
- The remaining 22 categories were downloaded at the pinned revision (sha256 per file in `runs/_download_realiad_rest.jsonl`). DINOv2-large is saved under `data/models/dinov2-large` (revision 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c; the HF cache symlink failed on Windows, so a local directory is used).
- Automatic audit (`notebooks/bg_audit.py`, `results/20261116T181017Z_bg-audit_49c36f/bg_audit.json`, contact sheets per category): 40 training images per category.
  - Black background: bottle_cap, eraser, fire_hood, mint, mounts, plastic_plug, porcelain_doll, regulator, rolled_strip_base, tape, terminalblock, toothbrush, toy, toy_brick, u_block, vcpill, wooden_beads, zipper.
  - White background: audiojack, button_battery, end_cap, pcb, plastic_nut, switch, transistor1, usb.
  - Fail automatically: phone_battery (grey, the part fills the frame), sim_card_set and usb_adaptor (border marked object), woodstick (grey), zipper (border object 0.068).
- Visual review excluded: toothbrush (bristles drop out), pcb and usb (light or metal parts drop out on white), plastic_plug (R2 audit). Kept with a note: button_battery (part of the shiny rim lost in side views), transistor1 (thin pins partly lost).
