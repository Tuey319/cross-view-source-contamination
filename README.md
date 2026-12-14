# When the Helper Camera Is Broken: Source Contamination in Cross-View Industrial Anomaly Detection

Honors Undergraduate Research Thesis (URD-401), CMKL University.
Author: Chirayu Sukhum. Advisor: Dr. Etienne Mueller.

**Start here:** the final report is [`docs/report/final/Final_Report.pdf`](docs/report/final/Final_Report.pdf) (Word version alongside).

## Question

In a multi-camera inspection system, a model may use one camera (the *source*) to predict what another camera (the *target*) should normally look like. If the source itself shows a defect, can it hide a real defect in the target (suppression) or flag a clean target (false alarm)? And does restricting the predictor to mixtures of *normal* feature prototypes prevent that?

## Main findings

- **Real defects (Real-IAD, 5 categories, 2 resolutions, 2 encoders):** all 28 measured contamination effects lie between -1.1% and +3.7% of the target-defect signal, and all are smaller than the clean camera-swap noise proxy. For DINOv2, the 95% intervals rule out suppression above about 2.2% and false alarms above about 1.9%.
- **Validity gate:** on M2AD Tube the cross-view predictors failed the gate (they barely respond to the target's own defects), so their small effects are not evidence of robustness. All Real-IAD detectors passed.
- **Standard metrics:** single-view kNN on frozen DINOv2 features is best in every category (image AUROC 0.80 to 0.92). Cross-view predictors do not beat the no-source predictor.
- **SYNTHETIC stress test (B1, B1.4):** contamination appears when a copy path is built into the predictor (19.1% leak). The normal-prototype predictor leaks 1.06%, but the same unrestricted predictor without the copy path leaks only 5.1%, and the prototype output costs 14% of the defect signal. The defence is not shown to be needed.
- **JEPA track:** no JEPA variant (adapted DINOv2, frozen I-JEPA, masked latent predictor) beat frozen DINOv2 with kNN; an early exploratory gain (+0.022) did not replicate (-0.026 on new categories).
- 416 runs are recorded in [`docs/LEDGER.md`](docs/LEDGER.md), including failed, killed and smoke runs.

Details, intervals and run ids: [`docs/STATUS.md`](docs/STATUS.md).

## Repository map

| Path | Contents |
|---|---|
| `docs/report/final/` | Final report (PDF, DOCX), its Markdown sources in `src/`, and the scripts that build the figures and document |
| `docs/Thesis Proposal.pdf`, `docs/Formal Literature Review.pdf` | Proposal and literature review from earlier in the course |
| `docs/STATUS.md` | Results summary with intervals and pointers to result folders |
| `docs/PROTOCOL.md` | Every protocol, registered before its outputs were seen |
| `docs/DECISION_LOG.md` | Chronological decisions and deviations (D001 to D042) |
| `docs/DATA_AUDIT.md` | What M2AD and Real-IAD can and cannot support; dataset checksums |
| `docs/LITERATURE_LOG.md` | Verified sources, citation corrections, search log |
| `docs/LEDGER.md` | One row per run |
| `docs/poster/` | Poster charts and their scripts |
| `docs/superpowers/` | Design specs and plans for the JEPA and copy-path experiments |
| `docs/cleanup/` | Record of caches and checkpoints deleted to free disk space |
| `notebooks/` | All experiment code; one notebook per protocol (see Rerun) |
| `runs/<run_id>/` | Per-run config, git state, environment, status and predictions; `runs/_*.sh` chain scripts and their logs |
| `results/<run_id>/` | Analysis tables, per-pair deltas and figures |
| `scripts/apex_setup.sh` | Setup for a remote Linux GPU machine |
| `requirements.txt` | Python package versions |

Not included (too large or licence-restricted): the datasets (`data/`, about 11 GB), feature caches and model checkpoints. Real-IAD images are CC BY-NC-SA 4.0; M2AD is Apache-2.0.

## Rerun

Some feature caches were deleted to free disk space on 2026-11-26. They rebuild automatically when their notebook runs, except the J1 adapted caches and the full-frame Tube cache; see D041 in `docs/DECISION_LOG.md`.

Environment used: Python 3.11.9, torch 2.11.0+cu128, transformers 5.6.2, numpy 2.4.6, scipy 1.17.1, pandas 3.0.2, matplotlib 3.10.8, nbconvert (exact versions are in every `runs/*/run.json`). One 8 GB GPU, 32 GB RAM, about 40 GB disk.

1. Data (Apache-2.0, 16.7 GB + 1 MB), pinned revision:
   ```bash
   REV=05abc5d03167354a7ef98541236b5c0bd00abadf
   mkdir -p data/raw/m2ad && cd data/raw/m2ad
   curl -L -O https://huggingface.co/datasets/ChengYuQi99/M2AD/resolve/$REV/jsons.zip
   curl -L -C - -O https://huggingface.co/datasets/ChengYuQi99/M2AD/resolve/$REV/Tube.zip
   sha256sum Tube.zip   # 2cee61f6f72e24c9968995a657a76f0c2de525f854a7a48fb089c517513a1c9b
   ```
   The "unrelated source" control needs a local MVTec AD copy; its path is `MVTEC` in the first code cell.
2. Open `notebooks/experiment.ipynb` and *Restart & Run All*, or headless:
   ```bash
   cd notebooks && python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 experiment.ipynb
   ```
   Every stage is cached by configuration: a finished stage is loaded from `runs/` instead of recomputed, and an interrupted training run resumes from its last checkpoint. A cold run takes about 2 to 3 hours.

3. Real-IAD (CC BY-NC-SA 4.0; gated: accept the terms on Hugging Face, then `hf auth login`). Put `realiad_jsons.zip` in `data/raw/realiad/` and `realiad_256/audiojack.zip` in `data/raw/realiad/realiad_256/` (sha256 in `docs/DATA_AUDIT.md` section 1), then:
   ```bash
   cd notebooks && python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 realiad.ipynb
   ```
   Cold run about 2 hours on one 8 GB GPU (7 trainings of about 18 min, scoring, analysis).

   Other categories, resolution and encoder (protocols R2, R1-IJ): put the category zip in the matching release folder, then e.g.
   ```bash
   cd notebooks && RIAD_CAT=mint RIAD_RELEASE=realiad_256 python -m nbconvert --to notebook --execute --output realiad_mint.ipynb --ExecutePreprocessor.timeout=-1 realiad.ipynb
   ```
   (`RIAD_CAT` in audiojack, wooden_beads, porcelain_doll, switch, mint; `RIAD_RELEASE=realiad_512` for 512 px; `RIAD_ENC=ijepa` for I-JEPA). `runs/_r2_chain.sh` runs the R2 set in sequence. Then re-run `summary.ipynb`.

4. Synthetic stress test (protocol S1; needs the audiojack 256 px R1 run cached): `cd notebooks && python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 stress.ipynb` (about 2 hours).

5. Later protocols (registered in `docs/PROTOCOL.md`; results and run ids in `docs/DECISION_LOG.md` D025 to D040). Each chain script runs its notebooks sequentially, writes executed copies next to the source notebook, logs to `runs/_<name>*.log` and done markers to `runs/_<name>_chain.done`:

   | Protocol | Command (from the repository root) | Needs first |
   |---|---|---|
   | J1 JEPA adaptation of DINOv2 | `bash runs/_j1_chain.sh`, then execute `notebooks/j1_analysis.ipynb` | R1 audiojack |
   | M1 mechanism | execute `notebooks/mechanism.ipynb` | J1 |
   | J2 frozen I-JEPA layers / J2c confirmation | execute `notebooks/j2_layers.ipynb` / `notebooks/j2c_confirm.ipynb` | I-JEPA ViT-H weights; Real-IAD categories |
   | J3 brief invariance on untouched categories | `bash runs/_j3_chain.sh` | J2c analysis |
   | P1 masked latent predictor | `bash runs/_p1_chain.sh` | R1/R2 feature caches |
   | B1 predictor with a copy path | `bash runs/_b1_chain.sh` (smoke, then full; about 2 h) | S1 runs cached |
   | B1.4 control arm | `bash runs/_b1q_chain.sh` (smoke, then full; about 1 h) | B1 runs cached |

   Execute a notebook headless with `cd notebooks && python -m nbconvert --to notebook --execute --output <name>_run.ipynb --ExecutePreprocessor.timeout=-1 <name>.ipynb`.

6. Figures and records (no training): `cd notebooks && python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 figures.ipynb` writes `results/<UTC>_figures_<id>/` from the newest completed analyses. The ledger cell of `notebooks/realiad.ipynb` regenerates `docs/LEDGER.md`. `python runs/_hash_models.py` appends sha256 of new checkpoints to `runs/_model_sha256.jsonl`.

Seeds fix the validation split (always seed 0), prototype k-means, pair sampling, synthetic defects and control sampling. GPU nondeterminism is not disabled, so retrained models differ slightly.
