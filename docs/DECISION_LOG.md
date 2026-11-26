# Decision log

Chronological. Newest at bottom. Times are local (ICT) on the workstation clock.

## 2026-11-13

### D001 — Repository state at start
- Directory contained only `CLAUDE.MD`, `docs/Thesis Proposal.pdf`, `docs/Formal Literature Review.pdf`. No code, no data.
- Both PDFs were text-extracted (PyMuPDF) and read in full (proposal 11 pages, review 13 pages).
- **Finding:** the enclosing git repository root is `C:/Users/tueyc` (the whole home directory, remote `Tuey319/-AIC-503---Transformer-Networks`). Nothing in the thesis directory is tracked by it.
- **Decision:** do not commit thesis work into the home-directory repository. Create a nested, local-only git repository inside the thesis directory so every run can record a code revision. No remote, no push.
- **Consequence:** the parent repository will see the thesis folder as an untracked nested repository; nothing in the parent is modified.

### D002 — Environment and hardware
- Windows 11, i9-14900HX, 31.6 GB RAM, RTX 5070 Laptop GPU with 8 GB VRAM, 122 GB free on C:.
- Python 3.11.9 (global), torch 2.11.0+cu128, torchvision 0.26.0, transformers 5.6.2, scikit-learn 1.8.0, scipy 1.17.1, numpy 2.4.6. CUDA available.
- **Decision:** use the existing global Python environment unchanged (no installs so far). Exact versions are captured per run in `runs/<run_id>/env.json`.
- **Consequence:** `anomalib` is not installed, so the reference PatchCore and EfficientAD implementations are not available without modifying the global environment. See D006.

### D003 — Dataset access audit (details in `DATA_AUDIT.md`)
- **Real-IAD**: Hugging Face `Real-IAD/Real-IAD`, license CC BY-NC-SA 4.0, **gated** (access request with account). No Hugging Face token on this machine. **Blocked**: cannot download or inspect. Smallest variant is tens of GB (`realiad_1024` about 1.8 to 3.5 GB per category; `realiad_raw` 622 GB total).
- **M2AD**: Hugging Face `ChengYuQi99/M2AD` (linked from the official project page), license Apache-2.0, not gated, 164.4 GB total, 15 to 17.6 GB per category zip, plus `jsons.zip` (1.1 MB metadata).
- Downloaded only `jsons.zip` (1.1 MB, sha256 `bbeaa75c…5980`) and audited `meta_unsupervised.json`.
- **Finding (M2AD):** no specimen is captured both clean and defective. Good and NG specimens are disjoint physical objects. So the proposal's exact same-specimen clean-to-defective source swap is **not available** in M2AD from physical data.
- **Finding (M2AD):** each specimen has exactly 12 views (0 to 330 degrees in 30 degree steps) x 10 illuminations, captured as a set. Defect labels (`image_anomaly`, mask) are per view; a `detectable` flag is per image (view x illumination). In 9 of 10 categories many defective specimens have both defect-visible and defect-free views.
- **Finding:** metadata lists 119,760 images / 998 specimens (299 train, 699 test); the paper states 119,880 / 999. One specimen (Dice train has 29, Holder test has 69) is missing from the metadata relative to the paper's round numbers. Not resolved.

### D004 — What "source swap" means on M2AD (deviation from proposal)
Because same-specimen pre/post-defect captures do not exist in M2AD, four swap designs are used, each labelled separately and never pooled:
1. **View swap (physical, quasi-experimental):** fixed target; source is the neighbouring view at -30 degrees or +30 degrees of the same specimen, where exactly one neighbour shows the defect. Confound: source view angle changes. Control: the identical neighbour swap on normal specimens.
2. **Illumination-detectability swap (physical, quasi-experimental):** fixed target; source view fixed and physically defective; source illumination switched between one where the defect is annotated `detectable=False` and one where it is `detectable=True`. Confound: source illumination changes. Control: same illumination pair on normal specimens.
3. **Cross-specimen swap (physical):** clean source taken from a different normal specimen at the same view and illumination; defective source is the target specimen's own view. Confound: specimen identity.
4. **Synthetic exact swap (synthetic, pilot only):** the same source image with and without a pasted synthetic defect. No confound, but not physical evidence.
- **Consequence:** physical M2AD results are quasi-experimental and must be read against their control distributions. The causal same-specimen swap still requires the controlled capture dataset.

### D005 — No true re-capture noise floor in M2AD
- M2AD has one capture per (specimen, view, illumination). A true re-capture noise floor cannot be measured.
- **Decision:** report two proxies, clearly named: (a) clean-source illumination swap on normal specimens, (b) clean cross-specimen source swap on normal specimens. Neither is called "re-capture noise".

### D006 — Pilot scope
- **Decision:** pilot on one M2AD category, **Tube**, chosen from metadata only (before any model output): it has the most `detectable=False` defective images (774) and 30 of 50 defective specimens with mixed visible/non-visible views. 16.7 GB download, about 1 hour at the measured 4.8 MB/s. Disk after download: about 105 GB free.
- The zip is kept immutable under `data/raw/m2ad/` and read in place (no extraction); only derived features are written.
- Encoder for the pilot: DINOv2 ViT-B/14 (already in the local Hugging Face cache). I-JEPA ViT-H/14 (`facebook/ijepa_vith14_1k`, CC BY-NC 4.0, 2.5 GB) is deferred until the DINOv2 pilot runs end to end.
- Single-view baseline for the pilot: PatchCore-style nearest-neighbour memory bank on the same frozen encoder features. This is **not** the reference PatchCore (WideResNet-50 backbone, coreset subsampling) and will be named "kNN memory bank (PatchCore-style)". Reference PatchCore and EfficientAD via `anomalib` are not run in the pilot (requires an isolated environment; recorded as open work).
- All pilot results are labelled PILOT. No performance claims.

### D007 — Killed parallel training runs (failed attempt, kept in ledger)
- Runs `20261113T062635Z_train-{nosource,prototype,unrestricted}_*` were launched in parallel. Three processes filled the 8 GB VRAM (7.4 GB used) and competed for random reads of the 18.9 GB token file; after 10 minutes the best had finished 3 of 40 epochs.
- **Decision:** killed all three (status `killed` in `runs/ledger.jsonl`, directories kept). Training tokens for the 30 normal training specimens are now loaded into RAM (5.6 GB) and models train one at a time. Measured: about 20 s per epoch alone.
- Two earlier `train-unrestricted` runs (`…c7b188`, `…fbc0cf`) are 30- and 60-step smoke tests (`--max_steps`), not results.

### D008 — Single-view baseline result recorded before predictors finished
- `eval-knn_628aa0`: kNN memory bank, image AUROC 0.848 (95% specimen-bootstrap CI 0.800 to 0.891) on Tube test, all 8,400 images. Pilot sanity check only; it is in the range the M2AD leaderboard reports for Tube (78 to 97 image AUROC across five methods at their settings), which is not a like-for-like comparison.
- Mask audit from `eval-prep_ea0ac1`: 505 defect masks, none empty, median defect area 0.085% of the frame (about one 14 px patch at 448 px). Small-defect visibility through the encoder is a live risk, as the proposal anticipated.

### D009 — Timestamps
- Run IDs use the UTC clock (`…T06xxZ`). The workstation's local clock reports +09:00. Both are recorded; no correction applied.

### D010 — Prototype predictor collapsed at temperature 0.1 (failed run, kept)
- Run `20261113T065946Z_train-prototype_154449` (protocol setting: softmax temperature 0.1 over 2,048 prototypes): training loss froze at 0.6257 from epoch 4 and validation loss at 0.6290, worse than the no-source predictor (0.147). The sharpened softmax saturated to a fixed selection and gradients vanished. Run is recorded as completed-but-degenerate; it is **not** scored.
- **Deviation from PROTOCOL.md section 3:** temperature changed to 1.0 (plain softmax; the network can still learn sharp weights through its logits). The change was made from training/validation loss on normal specimens only, before any test-set score of any cross-view model had been looked at.
- Reference losses (validation, cosine distance, normal specimens): unrestricted 0.113 (`…6ff73a`), no-source 0.147 (`…7cd002`).

### D011 — E3 (cross-specimen swap) is confounded; reference stratum added after seeing results
- First analysis (`results/20261113T080035Z_analyze_419b02`, unrestricted only) showed a large control-adjusted E3 "effect" (+0.08). Before interpreting it, a reference stratum `E3ref_cleanown` was added to `analyze.py`: the same own-minus-other-specimen contrast, in defective specimens, where the own source is **clean**.
- Result (`results/20261113T082317Z_analyze_9ee495`): the reference shows the same shift (unrestricted +0.083 / +0.090, prototype +0.038 / +0.038) as the defective-source arm (+0.082 / +0.081, +0.039 / +0.039). The E3 shift is therefore a difference between the defective-specimen and normal-specimen populations (or their targets), **not** an effect of the source defect.
- **Consequence:** E3 is reported only as a pair with its reference stratum. This stratum was added post hoc and is labelled as such.

### D012 — Ledger corruption from concurrent appends
- `runs/ledger.jsonl` contained one fragment line (`ed"}`) caused by three processes appending at once (D007). Original kept as `runs/ledger.corrupt_20261113.jsonl.bak`; the fragment was removed. One "started" event was lost; no run directory was lost.
- `docs/LEDGER.md` is now generated by `src/ledger.py` from the per-run `run.json` / `end.json` / `metrics.json`, which are the source of truth. Runs are no longer launched in parallel.

### D013 — Seeds
- Seeds 1 and 2 for the unrestricted and prototype predictors (temperature 1.0) launched sequentially with scoring after seed-0 results were seen. Seed-0 numbers were recorded in `results/20261113T082317Z_analyze_9ee495` before these runs finished.

### D014 — Hugging Face token supplied; Real-IAD still blocked
- A user token was supplied in chat and used only through the `HF_TOKEN` environment variable (never written to disk or committed). The token authenticates (`whoami` ok, fine-grained role).
- Real-IAD file list is visible (adds `realiad_256` 91 to 240 MB per category, `realiad_512` 290 to 906 MB, `realiad_jsons.zip` 3.2 MB), but every file download returns: "Access to dataset Real-IAD/Real-IAD is restricted and you are not in the authorized list."
- **Cause:** the account has not accepted the dataset's terms. Accepting licence terms and sharing contact details is the account owner's decision, so it was not done programmatically.
- **To unblock:** while logged in, open `https://huggingface.co/datasets/Real-IAD/Real-IAD` and click the access/agree button (the card says approval is automatic). Then `realiad_jsons.zip` can be audited in minutes.
- The three error-text files saved by the failed download were deleted; `data/raw/realiad/README.md` (public dataset card) is kept.

### D015 — Failed analysis run
- `20261113T125332Z_analyze_9e935d` failed: run paths passed from a shell loop carried a trailing carriage return (`OSError: Invalid argument`). Rerun as `20261113T125549Z_analyze_e51630` with clean paths. No results were affected.

### D016 — Exploratory: why the predictors miss the defects (post hoc)
- `src/explore_sensitivity.py`, run `20261113T125740Z_explore-sensitivity_4aded7` (all seeds), using a cached object-foreground mask (`fg_patch.npy`: grey level > 40).
- 79 to 89% of the predictors' ten highest-scoring patches lie on the black background (kNN: 66%). The protocol's image score (top 1% of all patches) is therefore mostly background prediction error for the predictors.
- Restricting to object patches does **not** restore defect sensitivity for the predictors: defect views vs defect-free views within defective specimens, AUROC 0.47 to 0.50 (kNN 0.82).
- With object-only scores the normal-vs-defective specimen shift shrinks for kNN (0.77 to 0.58), which suggests part of that shift lives in the background (capture-session differences between the Good and NG sets). Not yet confirmed by looking at images.
- **Consequence:** the pilot's null swap results cannot be read as "no contamination". The cross-view predictors, as built, are not valid instruments for these defects. The protocol's image score is kept for the registered analysis; a foreground or in-mask score should be the primary quantity in the next protocol version.

### D017 — Real-IAD access granted and audited
- After the account accepted the terms, `realiad_jsons.zip` (3.2 MB) and `realiad_256/audiojack.zip` (91 MB) were downloaded (checksums in `DATA_AUDIT.md`). The blocker in D014 is closed.
- Finding: numeric specimen ids recur across the OK folder (train split) and the NG defect folders (test split), captured in successive sessions. This looked like clean-then-defective pairing of the same part.
- Checked before relying on it: the paper does not define the id; an instance-retrieval test (`realiad-identity_033161`) puts the same-id clean image at top-1 in 0.7% of 1,226 queries (chance 0.2%), median rank 337 of 493.
- **Decision:** ids are treated as not establishing physical identity; no same-id clean/defective swap is run. Any Real-IAD split must be id-disjoint across train and test as a precaution. The question should be sent to the dataset authors by the thesis author.
- Real-IAD experiments (E1-style view swap) are feasible and not yet run.

### D018 — Protocol v2 implemented; kNN baseline passes the validity gate
- Code: `extract_features.py --crop` (per specimen-view square object crop, union over illuminations, 15% margin; also writes `fg_patch.npy`), `eval_swap.py` (masks and synthetic sources in crop coordinates; object-only image score when the feature set is cropped), `train_predictor.py` (object-only loss on cropped features), `validity_gate.py` (PROTOCOL V2.2).
- Unit check: v2 `aggregate` ignores a background patch with the highest score (assert in the patch script).
- Reference: the gate applied to the v1 runs reproduces D016 (kNN PASS; no-source, unrestricted, prototype FAIL), `results/*validity-gate*` first run.
- Extraction `20261113T140544Z_extract_286fb1`: crop side median 612 px (414 to 906) of 1024; object patches per image median 312 (v1 about 105); median defect area 0.235% of the crop (v1 0.085% of the frame).
- kNN on cropped features (`20261114T152543Z_eval-knn_0bba44`): gate **PASS**, within-specimen difference +0.055 [0.036, 0.075], 26 of 30 specimens positive, within-specimen AUROC 0.843 (v1 0.740). The normal-vs-defective specimen shift on defect-free views fell from 0.771 to 0.693 but is not gone.
- Session interruption: the extraction finished during a Claude Code restart; its end record is complete (`completed`, 565.8 s). No rerun needed.
- Next per V2.3: seed-0 predictors (no-source, unrestricted, prototype with temperature 1.0), then the gate.

### D019 — Experiment moved into a single notebook; command-line scripts removed (user request)
- Request (2026-11-14): run the experiment in a notebook and remove the script pipeline, for a cleaner layout.
- `notebooks/experiment.ipynb` now holds all code: manifest, object-crop features, derived inputs, kNN baseline, the three predictors, swap scoring, validity gate, extra seeds, paired analysis, figures, Real-IAD identity check (Appendix A), ledger generation (Appendix B). Each stage still writes a tracked `runs/<id>/` (config, git commit and dirty-diff hash, environment, status, timing, peak GPU) and appends to `runs/ledger.jsonl`. Stages are cached by exact configuration; interrupted training resumes from `last.pt`.
- Removed from the working tree: `src/` (all scripts), `notebooks/build_notebook.py`, `notebooks/pilot_pipeline.ipynb`. They remain in git history; last commit containing them `96cd3c0`. Earlier run records (`run.json` commands such as `src/train_predictor.py ...`) refer to that history.
- Logic carried over unchanged except: v1 code paths dropped (notebook is protocol v2 only); the unused `topk` prototype ablation dropped; `MASKS` loaded once instead of per access.
- The script-based v2 seed-0 chain was stopped 5 minutes into the first predictor (`20261114T152904Z_train-nosource_d214d7`, marked `killed`) so that all v2 predictor artifacts come from the notebook. The cropped features, masks and synthetic/unrelated sources from script runs (`extract_286fb1`, `eval-prep_9858ea`) are data and are reused.
- Execution: headless `nbconvert --execute --inplace`, launched detached (`runs/_run_notebook.cmd`, log `runs/_notebook_exec.log`). A first attempt was stopped during kNN to relaunch detached (`20261114T154037Z_knn_a32e45`, marked `killed`).
- **Incident:** the command used to stop that first attempt matched every `ipykernel_launcher` process on the machine and killed 6 kernels, possibly including unrelated notebooks the user had open. Reported to the user. Process stops now target a recorded PID only.

### D020 — Protocol v2 result: all three cross-view predictors fail the validity gate; stopping rule applied
- Notebook run (2026-11-14, `nbconvert --execute`, exit 0): kNN `knn_53d301`; predictors `train-nosource_12235f`, `train-unrestricted_5f0fa8`, `train-prototype_ba1531`; scoring `score_5bff75`, `score_045783`, `score_304fb5`; gate `gate_a8ce4d`.
- Gate (30 defective specimens): kNN PASS +0.055 [+0.036, +0.075]; no-source FAIL -0.012 [-0.042, +0.019]; unrestricted FAIL -0.009 [-0.048, +0.030]; prototype FAIL -0.014 [-0.038, +0.009]. Within-specimen AUROC 0.52 / 0.53 / 0.48 (kNN 0.84).
- Per V2.3: no seeds 1 and 2 trained; swap tables are written with `valid_instrument = False` and are not read as contamination evidence. No test-set tuning followed.
- Correction found when reading the output: `pixel_metrics` used all crop pixels as negatives, while v2 predictors are trained and scored on object patches only, giving predictor pixel AUROC 0.29 (background error). Changed to object-pixel negatives (consistent with the v2 object-only definition; the gate does not use pixel metrics). Re-executed the notebook; all other stages loaded from cache. New analysis `analyze_0c7cbf`: pixel AUROC kNN 0.911, no-source 0.841, unrestricted 0.833, prototype 0.845. Image AUROC and swap tables identical to the superseded `analyze_b0f82e`, which is kept.
- Interpretation (exploratory): predictors localise defects at patch level but the top-1% object score is driven by a specimen-level shift (defect-free views of defective specimens vs normal specimens, AUROC 0.76 to 0.78). Any v3 change (aggregation, training data, encoder) must be chosen on validation normals and synthetic defects, and registered before touching the test gate.
- Real-IAD identity check re-run in the notebook (`realiad-identity_ff68c5`): same numbers as `033161` (top-1 0.7%, median rank 337 of 493).

### D021 — Protocol R1 result (Real-IAD audiojack): all methods valid, no measurable source contamination
- Notebook `notebooks/realiad.ipynb`, 2026-11-14. Seed 0: kNN `riad-knn_201536`; scoring `riad-score_6b5747` (no-source), `_b730ea` (unrestricted), `_d2aba5` (prototype); gate `riad-gate_30351a`; analysis `riad-analyze_363781`.
- Gate seed 0, 135 ids / 406 NG sets: kNN +0.090 [+0.081, +0.098]; no-source +0.046 [+0.039, +0.052]; unrestricted +0.050 [+0.042, +0.056]; prototype +0.042 [+0.036, +0.049]. All PASS.
- Deviation: R1.3 said seed 0 for all methods; the inherited V2.3 rule (seeds 1 and 2 for cross-view predictors that pass) was applied. Seeds 1, 2 trained for unrestricted and prototype only (`riad-train-*_950fbc`, `_973b60`, `_c72cea`, `_9845eb`; scoring `_be31c5`, `_867de4`, `_957d56`, `_b424de`); re-gate `riad-gate_be28e0` (all PASS, +0.040 to +0.049); seed-averaged analysis `riad-analyze_14f6c9`. No-source not retrained (not a cross-view model).
- E1 seed-averaged: unrestricted +0.0001 [-0.0002, +0.0005] (defective target), -0.0000 [-0.0004, +0.0004] (defect-free target in NG set); prototype +0.0001 [-0.0002, +0.0004], -0.0000 [-0.0002, +0.0002]. Clean camera-swap noise proxy 0.003. Seed-0 nonzero intervals (unrestricted false-alarm -0.0004; prototype suppression +0.0005) did not replicate.
- (see D022 for the I-JEPA replication)
- Conclusion for this pilot: contamination by a defect-showing source camera is not detectable (< about 1% of the target-defect effect), so the prototype method cannot show a benefit; it costs 0.01 to 0.02 image AUROC and 0.04 AUPRO against unrestricted. kNN remains best.

### D022 — Protocol R1-IJ result (I-JEPA on Real-IAD audiojack); Real-IAD access; email to the authors
- Encoder switch added to `realiad.ipynb` (`RIAD_ENC`); protocol R1-IJ registered (commit `b4434d4`) before outputs. Executed to `notebooks/realiad_ijepa.ipynb` (exit 0). Runs: extract `riad-extract_5ae7b4`, kNN `_e7d842`, train `_9462fd`, `_485d96`, `_e89a6b` (seed 0), `_09763c`, `_8eb1d9`, `_2b20c0`, `_7663af` (seeds 1, 2), gate `riad-gate_f5c5d2` (seed 0) and `_da81b2` (all), analysis `riad-analyze_68ff27`.
- Gate: all PASS in all seeds; within-set AUROC 0.65 to 0.74 (DINOv2 0.71 to 0.83).
- E1 seed-averaged: prototype defective-target effect +0.0020 [+0.0009, +0.0032], positive in all seeds (opposite to suppression, about 1/6 of the 0.012 noise proxy); unrestricted defect-free-target effect +0.0018 [-0.0000, +0.0035] (false-alarm direction, about 1/9 of the 0.016 noise proxy, exploratory); others null.
- Conclusion: the R1 null does not depend on the encoder. No suppression with either encoder. I-JEPA is weaker on every standard metric.
- The user logged in to Hugging Face on 2026-11-15 (token stored by the `hf` CLI, never by this project). Real-IAD gated files are now downloadable.
- The user emailed the Real-IAD authors on 2026-11-15 about what the numeric id denotes (text: `docs/drafts/realiad_authors_email.md`). Awaiting reply.

### D023 — Protocol R2 result (four more Real-IAD categories and audiojack 512 px)
- Executed via `runs/_r2_chain.sh` (done markers `runs/_r2_chain.done`, logs `runs/_r2_<notebook>.log`) to `notebooks/realiad_{wooden_beads,porcelain_doll,switch,mint,audiojack_512}.ipynb`. Category selection and the background rule were registered before outputs (commit `4943971`); plastic_plug and toothbrush were excluded at the data-audit stage (grey table in side views; bristles lost from the object mask), before any features.
- Failure: the first mint execution died with a host-RAM MemoryError during prototype training (`runs/20261115T092716Z_riad-train-prototype_2de134`, kept, log `runs/_r2_realiad_mint.log`). Retried in a fresh kernel after the chain (cached stages resumed; log `runs/_r2_realiad_mint_retry.log`), exit 0. The failed notebook output was overwritten by the retry; the run directory is kept.
- Gates (all seeds): `riad-gate_5d1e0b` (wooden_beads), `_f2e6f3` (porcelain_doll), `_f01d01` (switch), `_1d1ac0` (audiojack 512), `_253e6e` (mint). Every method PASSES in every seed in every category (target-defect effect: kNN +0.044 to +0.130; cross-view predictors +0.017 to +0.082).
- Analyses: `riad-analyze_470cb7`, `_772933`, `_a53af4`, `_b01247`, `_0fd4cd`. Cross-category summary `results/20261115T223822Z_riad-summary_fdc319/` (7 feature sets incl. R1 and R1-IJ; supersedes `_c6e285`).
- E1 seed-averaged: all 28 model x stratum effects lie within -1.1% to +3.7% of the target-defect effect; clean camera-swap noise proxies are 0.7% to 26% of it. 5 of 28 intervals exclude 0: wooden_beads unrestricted suppression -1.1% (the only one in the suppression direction); switch unrestricted +0.12% and prototype +0.05%, audiojack 512 unrestricted +0.73%, I-JEPA prototype +3.7% (all positive on defective targets, i.e. opposite to suppression). Each is below its noise proxy.
- Image AUROC: kNN best in every category (0.80 to 0.92); cross-view predictors with their own source do not beat the no-source predictor (differences within about 0.01); prototype below unrestricted by 0.01 to 0.03.
- Conclusion: the R1 null generalises across 5 categories, both background polarities, 2 resolutions and 2 encoders. On Real-IAD, a defect-showing source camera does not measurably contaminate the target score.
- Findings cells in the five R2 notebooks were replaced (they had inherited the R1 audiojack text from the template) with category-specific text generated from the summary run.

### D024 — Protocol S1 result (synthetic high-overlap stress test)
- Executed `notebooks/stress.ipynb` (exit 0; log `runs/_s1_exec.log`). Runs: features `s1-features_a6694f`; stress-trained unrestricted `s1-train-unrestricted_be8c85`, `_e766d7`, `_fdc56b` and prototype `s1-train-prototype_68007d`, `_33ff84`, `_f39299` (seeds 0 to 2); 14 scoring runs `s1-score_*`; analysis `results/20261115T223709Z_s1-analyze_ab21d0/`.
- Instrument check passed for all models (TDE 0.088 to 0.107).
- Stress-trained: unrestricted SUP +0.0003 [+0.0002, +0.0004], SR +0.30% [+0.21, +0.40]; prototype SUP +0.0000, SR +0.02% [-0.03, +0.08]. FAS +0.0001 to +0.0002 for both.
- **H1 registered criterion met:** SR(prototype) - SR(unrestricted) = -0.0028 [-0.0037, -0.0019]. Camera-trained R1 models (secondary): +0.0007 [-0.0002, +0.0016], not met.
- **Magnitude is negligible:** the suppression the prototype removes is 0.3% of the target-defect effect (absolute 0.0003, about 1/10 of the R1 clean camera-swap noise proxy). The stress condition did not produce material contamination, so S1 does not demonstrate resistance to strong leakage; it shows strong leakage did not occur with this predictor even when copying was possible. No materiality threshold was registered for H1, so both facts are reported.
- Cost: the self-copy source lowers physical-defect image AUROC vs no source (unrestricted 0.774 vs 0.791; prototype 0.767 vs 0.783).
- All S1 numbers are SYNTHETIC and are not evidence about physical contamination.

### D025 — Protocol J1 registered (JEPA-style adaptation); user away, decisions taken autonomously
- The user chose order C (JEPA) then B (leaky predictor) then A (measurement-study write-up), asked for JEPA to "actually beat DINOv2", approved the design (2026-11-16), and then handed control for about 10 hours ("make decisions for me").
- Literature: EPAR (arXiv:2611.09521, WACV 2027) already does within-image JEPA-style adaptation for IAD, so the design includes it as an arm (A-jepa) and adds the cross-view version (A-xjepa) as the novel part, plus a non-predictive fine-tuning control (A-inv) so that "JEPA helps" is separated from "fine-tuning helps".
- Apex Glider (university cluster) was set up as an option, but the task stayed pending: all 4 GPU nodes were busy. The laptop probe showed J1 fits on 8 GB, so J1 runs locally; Apex is reserved for a possible I-JEPA ViT-H fine-tune.
- Calls made while implementing (also in J1.2): EMA teacher used for features; targets layer-normalised (I-JEPA); smooth L1 (EPAR); VIC weights 1.0 / 0.04 (VICReg 25:25:1 rescaled); GPU augmentation with the S1 ranges; per-batch trimming of mask sizes (I-JEPA).
- Checks passed before registration: crop cache identical to `preprocess` (5 images); targets on object patches and disjoint from context; identity warp; adapted-weight save/load mapping exact (CPU test, max difference 0) and the loaded weights change the output; smoke runs for all arms finite, and resumed runs reproduce uninterrupted ones (max relative loss deviation 1e-4, 4e-4, 3e-3). Smoke and probe runs kept in the ledger.
- Observation at smoke scale: the covariance term dominates the first steps (loss 9 to 10 at step 0, below 1 by step 20). This is shared by all arms; recorded as a possible reason if every adapted arm falls below F0.
- Run order: each arm is evaluated right after it is trained (A-jepa, A-inv, A-xjepa), so the first comparison is available early.

### D026 — J1 interim: A-jepa is far below frozen DINOv2 (audiojack); diagnosis plan fixed before A-inv results
- A-jepa (run `j1-adapt-jepa_844f6a`, 12,200 steps, 62 min, no collapse: feature std 1.01; validation prediction loss 0.193 to 0.086), evaluated by `notebooks/realiad_j1_audiojack_jepa.ipynb`; analysis `results/20261116T091615Z_j1-analysis_55cca0/`.
- Primary endpoint, arm minus F0, paired id-cluster bootstrap (315 ids, 3,815 images): kNN image AUROC 0.773 vs 0.868, **-0.095 [-0.111, -0.080]**; unrestricted -0.133 [-0.153, -0.111]. Pixel AUROC (kNN) 0.884 vs 0.971; AUPRO 0.658 vs 0.902. Gate still PASSES for all methods, but the target-defect effect shrank about tenfold (kNN +0.008 vs +0.084).
- E1 on A-jepa: unrestricted defective-target effect -0.00026 [-0.00043, -0.00010] (suppression direction, about 2% of its much smaller target-defect effect, below its 0.001 noise proxy); others null.
- **Diagnosis plan, written before the A-inv result is known.** All exploratory, outside the J1 registration, labelled as such, and selected only on validation-free criteria (no test peeking beyond reporting).
  1. If A-inv also loses about as much: the shared ingredients (VIC regularisation on backbone features, fine-tuning 4 blocks for about 170 epochs on 850 images) are the suspects, not prediction. Then run A-jepa and A-inv **without VIC** and **with 10% of the steps**, as a 2 × 2 at reduced cost.
  2. If A-inv loses clearly less: the predictive objective itself degrades defect sensitivity. Report that as the finding; one exploratory A-jepa variant with the teacher frozen (no EMA drift) tests whether the drift of the target space is the mechanism.
  3. A-xjepa runs as registered regardless.

### D027 — J1 interim: the A-inv control loses even more; D026 branch 1 triggered; I-JEPA ViT-H feasibility probe queued
- A-inv (run `j1-adapt-inv_206718`, 79 min, no collapse: feature std 1.01; invariance loss 0.008 to 0.003), evaluated by `notebooks/realiad_j1_audiojack_inv.ipynb`; analysis `results/20261116T130120Z_j1-analysis_b06b9e/`.
- Primary endpoint vs F0: kNN **-0.190 [-0.213, -0.169]** (0.678 vs 0.868); unrestricted -0.215 [-0.236, -0.193]. Pixel AUROC (kNN) 0.900 vs 0.971; AUPRO 0.675 vs 0.902. The gate still PASSES, but the target-defect effect collapsed (kNN +0.002 vs +0.084); score ranges are tiny (E1 noise proxy 0.00003).
- So A-jepa (-0.095) is **better than the control** (-0.190) but both are far below F0. Under the registered rule A-jepa does not beat DINOv2 on audiojack. The common ingredients (fine-tuning blocks 8 to 11 for about 170 epochs on 850 images, VIC on backbone features) are the prime suspects.
- **D026 branch 1 executed:** exploratory variants `jepa:novic`, `inv:novic`, `jepa:short`, `inv:short`, evaluated with features + kNN only (`realiad.ipynb` cells 0 to 11 via `runs/_j1_diag.sh`; the primary endpoint (a) needs only kNN). Runs after the registered A-xjepa evaluation.
- The user asked whether "JEPA" here fine-tunes I-JEPA. It does not: J1 applies the JEPA objective to DINOv2. Earlier I said I-JEPA ViT-H cannot be fine-tuned on 8 GB. That holds for full fine-tuning, but partial fine-tuning (last 4 of 32 blocks) was never tested. A feasibility probe (`notebooks/ijepa_probe.py`, random input, two memory layouts) is queued before the diagnosis variants. If it fits, an A-ijepa arm (same objective and budget, compared with frozen I-JEPA and frozen DINOv2) will be registered as a J1 addition **before** it runs. Rationale: I-JEPA was pretrained with this objective, so adapting it may not disturb its features the way it disturbs DINOv2's (objective-mismatch hypothesis).

### D028 — J1 registered result on audiojack: no arm beats frozen DINOv2; cross-view JEPA destroys defect sensitivity
- A-xjepa (run `j1-adapt-xjepa_9402f8`, 134 min, no collapse: feature std 1.01; validation prediction loss 0.192 to 0.073), evaluated by `notebooks/realiad_j1_audiojack_xjepa.ipynb`; final J1 analysis `results/20261116T170024Z_j1-analysis_2a3ff3/`.
- Primary endpoint vs F0 (kNN image AUROC 0.868; unrestricted 0.773), paired id-cluster bootstrap over 315 ids:

| Arm | kNN AUROC | kNN diff [95% CI] | Unrestricted diff [95% CI] |
|---|---|---|---|
| A-jepa | 0.773 | -0.095 [-0.111, -0.080] | -0.133 [-0.153, -0.111] |
| A-inv (control) | 0.678 | -0.190 [-0.213, -0.169] | -0.215 [-0.236, -0.193] |
| A-xjepa | **0.304** | **-0.564 [-0.590, -0.537]** | -0.405 [-0.431, -0.380] |

- **J1 verdict (registered rule): no JEPA arm beats frozen DINOv2 on audiojack.**
  - A-jepa beats the control (point estimate), but not F0.
  - A-xjepa is below chance for kNN: defect images score lower than normal ones. Its kNN and prototype gates FAIL (kNN within-set difference -0.0011 [-0.0022, 0.0000]); no-source and unrestricted pass with small effects (about 0.003).
- Interpretation (hypothesis, not tested): predicting another camera's features rewards view-invariant, object-level content and penalises view-specific local detail, which is exactly where defects live. An inverted AUROC also suggests the features now track something correlated with set membership (OK vs NG capture sets) rather than the defect. Pixel AUROC 0.63, AUPRO 0.17.
- Replication on wooden_beads and mint (J1.3) was registered "if the audiojack runs complete without technical failure". They did complete, but the result is unambiguous and large in the negative direction. **Decision (autonomous; the user asked for findings where JEPA wins):** postpone the J1 replication, which would cost about 27 h of GPU to confirm a large negative, and spend the GPU first on J2 (frozen I-JEPA vs DINOv2 with validation-selected layers, the most promising honest route to a JEPA advantage) and on the D026 diagnosis variants (could light adaptation help?). The replication stays on the to-do list. This is a deviation from J1.3 and is recorded here.

### D029 — J2 result: frozen I-JEPA does not beat DINOv2 under the registered rule; an exploratory background pattern; I-JEPA ViT-H adaptation fits on 8 GB
- J2 full run (`notebooks/j2_layers_run.ipynb`, 5 `j2-layers` runs, analysis `results/20261116T175136Z_j2-analysis_949a8f/`).
- **Registered primary (validation-selected option per encoder):**
  - I-JEPA minus DINOv2: audiojack -0.033 [-0.043, -0.023]; wooden_beads -0.004 [-0.014, +0.006]; porcelain_doll +0.006 [-0.003, +0.016]; switch -0.015 [-0.024, -0.006]; mint -0.051 [-0.065, -0.035].
  - **0 of 5 categories above 0, 3 below: I-JEPA does not beat DINOv2.**
- **Selection-set limitation found:** the synthetic validation defects were too easy. Validation AUROC is ≥ 0.99 for most options in 4 of 5 categories (1.000 ties in wooden_beads, switch and mint), so the selection often fell back to `last` by the tie rule. The selection rule did not discriminate. Recorded as a limit of J2.
- **Exploratory, same-option comparison** (`exploratory_same_option.csv`; 30 comparisons, no multiplicity correction): at relative depth 2/3, I-JEPA beats DINOv2 in wooden_beads +0.017 [+0.006, +0.028], porcelain_doll +0.022 [+0.012, +0.033] and mint +0.037 [+0.024, +0.052], and loses in audiojack -0.033 and switch -0.020. **The three wins are exactly the black-background categories and the two losses are exactly the white-background ones** (DATA_AUDIT 1.4). This is a post hoc hypothesis, not a finding. Confirming it needs new categories with a fixed option (d67 vs d67) registered in advance.
- Exploratory: intermediate layers help DINOv2's kNN too (audiojack 0.868 last → 0.909 d67 / 0.911 cat50_75; switch 0.915 → 0.942 d67; porcelain_doll 0.874 → 0.914 d50), so the R1/R2 kNN baseline at the last layer is not DINOv2's best.
- I-JEPA ViT-H partial-adaptation probe (`runs/_j1_ijepa_probe.log`): with the frozen trunk shared in bf16 and a teacher copy of the trained blocks only, batch 12 peaks at 4.24 GB, 1.45 s/step (about 4.9 h for 12,200 steps). It fits. Given D028 (every DINOv2 adaptation hurt), A-ijepa is deprioritised behind the mechanism test and the diagnosis variants.
- The user asked to queue the mechanism test (M1, registered below).

### D030 — M1 result: adaptation erases local defect contrast (cross-view JEPA most); view-invariance part untestable with the registered measure
- `notebooks/mechanism_run.ipynb`; first run `results/20261116T175802Z_m1-mechanism_701319/` (registered measures only); second run `results/20261116T180106Z_m1-mechanism_91fce2/` adds two measures labelled post hoc. The registered values are identical in both runs.
- Per-id means (audiojack test):
  - **Defect-patch contrast C:** F0 4.97, A-inv 3.51, A-jepa 1.78, A-xjepa 0.47.
  - **Within-image homogeneity H:** F0 0.37, A-jepa 0.60, A-xjepa 0.69, A-inv 0.92.
- Registered predictions:
  - P2 (H: A-xjepa > F0) supported, +0.316 [+0.308, +0.325].
  - P3a (C: A-xjepa < A-jepa) supported, -1.32 [-1.40, -1.23].
  - P3b (C: A-jepa < F0) supported, -3.19 [-3.38, -3.00].
  - **P1 (cross-view set retrieval R) untestable:** R = 0 for every encoder. The added post-hoc diagnostic shows the nearest neighbour is from the same camera for 100% of queries, so image-level features are dominated by viewpoint for all encoders. The post-hoc R_xcam (retrieval among other cameras) is about 1% for all arms; A-xjepa minus F0 = -0.002 [-0.008, +0.004].
- Reading: all adaptation arms reduce local defect contrast, and cross-view JEPA reduces it most (about 10× below F0), which matches its below-chance AUROC. The proposed *mechanism* (view invariance) is not supported by the measurements: it is untestable with R, and R_xcam shows no change. Homogeneity is highest for the non-predictive control, so homogeneity alone does not explain the ordering (A-inv has the highest H but the second-highest C, while its image AUROC is below A-jepa's).

### D031 — Overnight plan while the user sleeps ("make the decisions for me"): confirm the JEPA pattern properly, then a frozen-encoder JEPA-style scorer
- The user asked for research towards a novel result where JEPA beats DINOv2, then went to sleep and delegated decisions.
- Literature (2026-11-16):
  - Dinomaly (CVPR 2025) reconstructs frozen DINOv2 middle-layer features (Real-IAD I-AUROC 89.3).
  - INP-Former (CVPR 2025) builds normal prototypes from the test image itself.
  - "The JEPA Predictor" (arXiv:2607.16274) completes masked features with a frozen JEPA predictor (not anomaly detection).
  - No paper found on masked *cross-view* latent prediction for multi-view anomaly detection.
  - Lesson combined with J1/D030: keep the encoder frozen and use middle layers.
- Early diagnosis result: `jepa:short` (10% of the steps) kNN 0.683 is **worse** than the full A-jepa (0.773). The damage happens early, consistent with the covariance term dominating the first steps. The no-VIC variants (queued) test this.
- Plan:
  1. J2c (registered above): confirmatory, 16 untouched categories, with DINOv2-L as a size control. The J2 pattern can then count as evidence or be dropped.
  2. The no-VIC diagnosis variants (running).
  3. Protocol P1 (to be registered before running): a frozen-feature masked latent predictor (JEPA-style scorer), within-view and cross-view, fused with kNN; dev/eval split by id; contamination test on the cross-view version.
- Data: all 30 categories now downloaded and audited (DATA_AUDIT 1.5).

### D032 — P1 smoke passed; GPU memory paging found; P1 queued to run alone
- P1 smoke on audiojack (40 training steps; tagged `smoke`): `notebooks/p1_smoke.ipynb`, analysis `results/20261116T185217Z_p1-analyze_73ae0a/`. Every stage ran (block-8 extraction, kNN-b8, WV and XV training, tile-pass scoring with all source configurations, gate, fusion, E1, pixel metrics). The 40-step predictors are untrained (validation loss 1.00 to 0.87, AUROC about 0.48); their numbers carry no information.
- kNN on block-8 features, audiojack eval half: image AUROC **0.905** (last-layer kNN was 0.868 on the full test). The P1 baseline is the stronger block-8 kNN.
- With three GPU jobs running, total VRAM reached 7.5 of 8 GB and XV training slowed to about 6.8 s/step, consistent with Windows WDDM paging GPU memory into system RAM. **Decision: the full P1 chain (`runs/_p1_chain.sh`, 5 categories) starts only after both J2c and the J1 diagnosis variants have finished.**

### D033 — J2c result: H1 not supported; the J2 background pattern does not replicate, and I-JEPA does not beat DINOv2 on 16 untouched categories
- Runs: 16 `j2c` runs (`runs/20261116T184601Z_j2c_0ec456` to `runs/20261116T231642Z_j2c_422eae`); analysis `results/20261116T233759Z_j2c-analysis_e3e0ae/` (`per_category.csv`, `category_level.csv`); executed notebook `notebooks/j2c_run.ipynb`; log `runs/_j2c_full.log`. All 16 categories completed (exit 0, 23:38 UTC).
- **H1 (registered, 12 black-background categories, I-JEPA-H d67 minus reference d67):**
  - vs DINOv2-B: mean -0.006 [-0.032, +0.023]; 4 of 12 positive; sign p = 0.93.
  - vs DINOv2-L: mean -0.009 [-0.034, +0.018]; 4 of 12 positive; sign p = 0.93.
  - **NOT SUPPORTED.** The exploratory J2 pattern (I-JEPA wins on black backgrounds) is dropped as a chance pattern of 5 categories.
- **H2 (4 white-background categories, descriptive):** vs DINOv2-B -0.009 [-0.030, +0.011]; vs DINOv2-L -0.015 [-0.034, +0.005]; 2 of 4 positive.
- **Per category at d67:** the I-JEPA-minus-DINOv2-B interval is above 0 in 4 categories and below 0 in 9; it is the same for DINOv2-L.
  - Wins: bottle_cap +0.040, eraser +0.013, fire_hood +0.019, toy_brick +0.114.
  - Largest losses: regulator -0.082, vcpill -0.065, toy -0.041.
- **Secondary, last layer:** I-JEPA is below both DINOv2 models in 15 of 16 categories (interval below 0) and above in none. Mean AUROC: DINOv2-B 0.897, DINOv2-L 0.888, I-JEPA 0.829.
- **Descriptive (not registered):**
  - I-JEPA's d67 layer beats its own last layer in **16 of 16** categories (mean +0.057). Its final-layer patch features suit kNN poorly.
  - For DINOv2-B, d67 vs last is mixed: d67 better in 9 of 16, mean -0.005. The J2 observation that middle layers help DINOv2 kNN does not generalise.
  - Size control: DINOv2-L is not better than DINOv2-B (d67 +0.0035, better in 11 of 16; last -0.010, better in 1 of 16).
  - With the better of the two layers per encoder (chosen on test, optimistic for every encoder), mean AUROC is DINOv2-B 0.906, DINOv2-L 0.903, I-JEPA 0.885. I-JEPA's best is above DINOv2-B's best in 5 of 16 categories.
- **Decision:** the thesis reports frozen I-JEPA as **not better** than frozen DINOv2 for patch-kNN anomaly detection on Real-IAD. Evidence:
  - J2: 5 categories, registered rule.
  - J2c: 16 untouched categories, registered rule.
  - Two references, including the larger DINOv2-L.
  - The J2-to-J2c sequence (exploratory pattern, then registered confirmation that fails) is itself reportable as a guard against post hoc subgroup claims.

### D034 — P1 addendum P1.5 registered before any full P1 output: kNN-last added as a second DINOv2 baseline
- Reason: D033 shows block 8 is not reliably better than the last layer for DINOv2-B kNN, so beating kNN-b8 alone would not show that P1 beats DINOv2 kNN.
- Change (PROTOCOL P1.5):
  - `notebooks/p1_masked.ipynb` also loads the R1 last-layer kNN scores of the same category (`kNN-last`) and reports kNN+WV, WV, kNN+XV and XV minus kNN-last with the same paired bootstrap.
  - `image_scores.csv` now also stores label, id and the eval flag, so every comparison can be recomputed from saved data.
  - `notebooks/p1_summary.ipynb` applies the P1.3 rule to the new comparisons and states "beats DINOv2 kNN" only if the rule holds against both baselines.
- The kNN-last lookup was checked for all 5 categories before the chain started (runs `..._riad-knn_201536`, `_de1ceb`, `_c365fe`, `_d49692`, `_5007b1`; test indices identical to P1's).
- Nothing was trained or scored in making this change. Only the 40-step smoke output existed.

### D035 — Diagnosis variants (exploratory): removing VIC makes adaptation worse; a short invariance run beats frozen DINOv2 on audiojack; protocol J3 registered to confirm it
- Runs (audiojack; kNN-only evaluation as D026; analysis `results/20261116T234801Z_j1-analysis_86a937/`):

| Variant (exploratory) | Training run | Steps | Feature std at end | kNN image AUROC | Minus frozen DINOv2 (0.868) [95% CI] |
|---|---|---|---|---|---|
| jepa.short | `j1-adapt-jepa_2b0ce8` | 1,220 | 1.02 | 0.683 | -0.185 [-0.204, -0.166] |
| **inv.short** | `j1-adapt-inv_1d87aa` | 1,220 | 1.01 | **0.891** | **+0.022 [+0.011, +0.033]** |
| jepa.novic | `j1-adapt-jepa_500be3` | 12,200 | 0.18 | 0.595 | -0.273 [-0.290, -0.256] |
| inv.novic | `j1-adapt-inv_7f392a` | 12,200 | 0.77 | 0.629 | -0.239 [-0.259, -0.219] |

- Readings:
  - **VIC is not what damages the features.** Without it, both objectives end lower: jepa.novic 0.595 vs A-jepa 0.773, and inv.novic 0.629 vs A-inv 0.678. Without VIC, feature spread shrinks (std 0.18 and 0.77, against about 1.0 with VIC), although neither run crossed the collapse flag. The D026 hypothesis (VIC dominates the early steps and causes the damage) is not supported.
  - **The predictive (JEPA) objective damages defect sensitivity fast:** at 10% of the steps it is already at 0.683. The invariance objective at 10% of the steps *improves* kNN (+0.022), and at full length it hurts (-0.190).
  - This short-helps, long-hurts pattern matches the feature-adaptation literature (PANDA and Mean-Shifted Contrastive; added to LITERATURE_LOG after checking the primary papers). Brief adaptation of pretrained features to normal data can help, and longer adaptation erodes them. This makes the observation plausible, not new.
- **Status:** one category (the development category), 1 of 4 variants, noticed after the fact. A hypothesis, not a finding. It is also the J1 control objective, not a JEPA objective.
- **Decision (autonomous):** register Protocol J3 (PROTOCOL.md, before any J3 output). It tests inv.short, unchanged, against frozen DINOv2-B on the 16 untouched J2c categories, scored with the J2c code path (no feature caches, so disk stays within limits).
  - Engineering needed: `J1_LITE=1` computes crop boxes and object masks directly instead of reading the frozen-feature cache.
  - The polarity rule in `realiad.ipynb` for categories outside the original 5 now comes from the background audit (the J2c rule). The original 5 are unchanged.
- **Scheduling:** J3 runs alongside P1. J3 training peaked at 1.7 GB and P1 at 2.9 GB, against the 7.5 GB at which paging appeared (D032). P1's step rate is monitored, and J3 is paused if P1 slows beyond 2.5×.

### D036 — B1 (approved leaky predictor) registered, built and queued after P1 and J3; J3 launched alongside P1
- **J3 launched** at 2026-11-16 23:59 UTC (`runs/_j3_chain.sh`, background), alongside P1.
  - Combined GPU memory is 5.5 GB, with no paging.
  - Each job runs at roughly half its solo speed (fair sharing): P1 cross-view training about 0.68 s/step; J3 inv.short training about 0.94 s/step vs 0.41 solo.
  - This is within the 2.5× pause threshold registered in J3.3.
- **B1 registered** (PROTOCOL.md, before any B1 output) from the design the user approved on 2026-11-16.
  - **My call (not fixed by the design):** the unrestricted residual map U is initialised to the identity. The model then starts as a copy of the aligned source token, which gives the instrument check (SR > 10%) its best chance. Training decides how much copying to keep.
  - Built as `notebooks/b1_leaky.ipynb`. It reuses S1's training, scoring and analysis code through checked string substitutions (stage names `b1-*`, `LeakyPredictor`), plus a `load_model` override for B1 runs.
  - Unit checks run inside the notebook: the identity residual copies the source; a dropped source equals the no-source path; prototype outputs stay in the prototype span.
  - The derived code was checked to parse, with no S1 stage names left, before queueing.
- **Queued:** a background waiter starts `runs/_b1_chain.sh` (smoke first, then the full run only if the smoke passes) once both P1 and J3 have written `ALL`.
  - Reason: B1's secondary check loads about 6 GB of test tokens into RAM, and 8.4 of 31.6 GB was free with P1 and J3 running.
  - The smoke was not run now because of GPU memory (about 3 GB more on top of 5.5 GB risks paging, D032).
- `runs/*/model.pt` (P1 predictor weights, 48 MB each) is now gitignored. Hashes go in `runs/_model_sha256.jsonl` (`runs/_hash_models.py`). The two smoke-run weights committed earlier stay in history.

### D037 — J3 stopped early for futility (H-J3 can no longer be supported); P1 audiojack result; P1 seed rule; J3 cleanup was a no-op (2026-11-17, 02:25 UTC)
- **J3 interim, 5 of 16 categories** (J2c list order, alphabetical). Each value is adapted inv.short minus frozen DINOv2-B last-layer kNN, image AUROC, with a paired id-cluster bootstrap 95% CI:

  | Category | Difference [95% CI] |
  |---|---|
  | bottle_cap | -0.00002 [-0.005, +0.005] |
  | button_battery | -0.009 [-0.019, +0.002] |
  | end_cap | -0.081 [-0.094, -0.067] |
  | eraser | -0.021 [-0.029, -0.013] |
  | fire_hood | -0.034 [-0.044, -0.024] |

  - Mean -0.029. Per-category outputs: `results/20261117T0*_j3-analysis_*/`.
  - All 5 J2c reproducibility checks pass (within 0.002; bottle_cap matches exactly). No collapse: feature std 1.008 to 1.016.
  - bottle_cap's near-zero difference is not a loading bug:
    - the adapted weights load and change the scores (max |score difference| 0.40, correlation 0.94);
    - the largest weight change is 0.041 over 74 tensors, against 0.042 for the audiojack inv.short run.
- **Futility.** H-J3 needs a one-sided sign test with p < 0.05 over 16 categories, which means at least 12 positive differences (P(X >= 12) = 0.038; P(X >= 11) = 0.105).
  - All 5 completed differences are non-positive under the registered count (difference > 0), so at most 11 of 16 can be positive.
  - **H-J3 therefore cannot be supported, whatever the other categories show.**
  - Even if bottle_cap's -0.00002 were counted in favour, all 11 remaining categories would have to be positive, while 3 of the 5 seen are significantly negative.
- **Decision (mine, under the user's delegation).** This is a deviation from J3.1, which lists 16 categories and has no stopping rule.
  - Stop J3 after the 6th category (mounts, which was mid-training). Score mounts, then run the registered analysis over the scored categories; it marks itself incomplete.
  - Reason: the remaining ~4.5 h of shared GPU would only refine an estimate whose decision is already fixed. J3 also halves P1's speed and delays B1.
  - Mechanics:
    - At 02:23 UTC I stopped only the chain loop process (PID 34520, `bash runs/_j3_chain.sh`, identified by its command line). The running mounts training (PID 71280) continued.
    - A replacement background job then scores mounts, runs the cleanup and runs the final analysis (`notebooks/j3_run.ipynb`). It writes `ALL ... stopped early` in `runs/_j3_chain.done`, which also releases the B1 waiter (B1 still waits for P1).
  - The 10 remaining categories can be run later with `J3_CATS="<categories>" bash runs/_j3_chain.sh`.
- **J3 conclusion: H-J3 NOT SUPPORTED.** Final analysis over the 6 scored categories: `results/20261117T023616Z_j3-analysis_cce383/` (marked incomplete).
  - mounts: -0.009 [-0.018, -0.002].
  - Over the 6 categories, adapted minus frozen last layer: mean **-0.026 [-0.050, -0.008]** (bootstrap over categories). 0 of 6 positive; 4 of 6 per-category intervals below 0; none above.
  - Against frozen d67 (secondary): mean -0.014 [-0.050, +0.016]; 2 of 6 positive (bottle_cap, button_battery); 3 of 6 below 0.
  - All 6 reproducibility checks pass. None collapsed.
  - The exploratory audiojack gain of inv.short (D035) did not replicate. Brief invariance adaptation lowers DINOv2 kNN AUROC on average.
  - Figure: `results/20261117T023835Z_figures_3e1f0e/fig4_j3_inv_short.png`. The figures notebook now draws figure 4 from the newest multi-category J3 analysis, and the title states the early stop.
- **The J3 cleanup was a no-op.** The 1,220-step runs write no resume checkpoint: their `checkpoints/` directories are empty, as was the exploratory audiojack run `1d87aa`.
  - `runs/_j3_deleted.log` therefore records `deleted: null` for every category.
  - Each category keeps only its 108 MB `encoder.pt` (gitignored; sha256 in `metrics.json`).
- **P1, audiojack** (1 of 5 categories; eval half, 2,215 images; `results/20261117T011120Z_p1-analyze_655d40/`).
  - Image AUROC: kNN-b8 0.905, kNN-last 0.862, WV 0.856, XV 0.856, kNN+WV 0.911, kNN+XV 0.911.
  - **H-P1a**, kNN+WV minus kNN-b8: +0.006 [-0.003, +0.015]. Not above 0.
  - **H-P1b**, WV minus kNN-b8: -0.049 [-0.066, -0.032]. Below 0.
  - **P1.5 comparisons against kNN-last:**
    - kNN+WV +0.048 [+0.034, +0.063];
    - kNN+XV +0.049 [+0.035, +0.064];
    - WV -0.006 [-0.026, +0.014].
  - **H-P1c:**
    - XV minus WV: +0.00003 [-0.003, +0.002];
    - XV with 4 sources minus XV with no source: +0.00008 [-0.0002, +0.0004].
    - The cross-view predictor makes no measurable use of the other cameras.
  - **H-P1d (E1 on XV):**
    - suppression stratum +0.00003 [-0.00002, +0.00008] (61 ids, 316 targets);
    - false-alarm stratum +0.00002 [-0.00002, +0.00007];
    - clean camera-swap noise proxy 0.00048;
    - 0.04% of XV's target-defect effect.
    - Not material contamination.
  - Every method passes the gate. Pixel AUROC: kNN-b8 0.973, WV 0.975, XV 0.975. AUPRO (FPR 30%): 0.906, 0.904, 0.906.
  - Exploratory reading (one category): XV ignores its sources, so there is nothing for a source to contaminate. This is the same picture as R1 and the reason B1 forces a leak.
- **P1 seeds (P1.4 rule).** Seeds 1 and 2 are due "if time allows" for audiojack: H-P1a's lower bound (-0.0027) is within 0.005 of 0.
  - The 0.005 threshold was written for AUROC differences, while H-P1d is in score units (about 1e-4). Read literally, every category will be borderline on H-P1d, which would mean about 7 h of extra GPU.
  - I do not reinterpret the rule. Seeds run after B1 (B1 is the thesis-central test): audiojack first, then the other categories as time permits.
  - Fixed now, before any seed-1/2 output: the P1.3 rules are evaluated on the predictor score averaged per image over seeds 0 to 2, then z-standardised and fused exactly as in P1.1. Per-seed results are reported alongside.
- **Chain logs.** `runs/_j3_train_bottle_cap.log` and `runs/_p1_audiojack.log` were committed while their runs were still writing (fdd84d5). The later changes only append to them; no run was overwritten.

### D038 — P1 result: no P1 method beats DINOv2 kNN; the cross-view predictor ignores its sources, so there is nothing to contaminate (2026-11-17, 05:20 UTC)
- P1 completed all 5 categories: chain 23:48 to 05:13 UTC; P1 ran alone after 02:36.
  - Summary: `results/20261117T051336Z_p1-summary_4d9053/`. Per category: `results/*_p1-analyze_*`.
  - Figure 5: `results/20261117T051543Z_figures_e016f2/fig5_p1.png`.
- **Image AUROC** (audiojack on its eval half; other categories on the full test set):

  | Category | kNN-b8 | kNN-last | WV | XV | kNN+WV |
  |---|---|---|---|---|---|
  | audiojack | 0.905 | 0.862 | 0.856 | 0.856 | 0.911 |
  | wooden_beads | 0.902 | 0.923 | 0.753 | 0.726 | 0.897 |
  | porcelain_doll | 0.900 | 0.874 | 0.729 | 0.711 | 0.872 |
  | switch | 0.942 | 0.915 | 0.887 | 0.889 | 0.944 |
  | mint | 0.769 | 0.799 | 0.760 | 0.760 | 0.783 |

- **H-P1a** (kNN+WV minus kNN-b8): **NOT SUPPORTED.** Mean -0.002.
  - Above 0 in 1 of 5: mint +0.015 [+0.009, +0.020].
  - Below 0 in 1: porcelain_doll -0.028 [-0.034, -0.022].
- **H-P1b** (WV minus kNN-b8): **NOT SUPPORTED.** Above 0 in 0 of 5, below in 4; mean -0.086.
- **P1.5 (against kNN-last):** kNN+WV is above 0 in 2 (audiojack, switch) and below in 2 (wooden_beads, mint); mean +0.007. **The composite "beats DINOv2 kNN (both layers)" is NOT SUPPORTED for kNN+WV, WV, kNN+XV and XV.**
- **Descriptive, post hoc** (the better layer is picked on test results): against the better of the two DINOv2 layers in each category, the fusion is never significantly better. It is significantly worse in 3 of 5: wooden_beads -0.026, porcelain_doll -0.028, mint -0.016.
- **H-P1c:**
  - XV minus WV: above 0 in 1 (switch +0.002), below in 2 (wooden_beads -0.027, porcelain_doll -0.018); mean -0.009.
  - XV with 4 sources minus XV with no source: |difference| <= 0.0004 in every category (mean -0.00002). Only switch's interval excludes 0 (-0.0002).
  - **The cross-view predictor makes no material use of the other cameras.**
- **H-P1d:** no material contamination in any category. Suppression effect |% of target-defect effect| <= 0.14%, below the clean camera-swap noise proxy (0.0004 to 0.0006). Every method passes the gate in every category.
- **kNN-last minus kNN-b8:** above 0 in 2 (wooden_beads +0.021, mint +0.030), below in 3. Which DINOv2 layer is better depends on the category, as in J2c.
- **Interpretation:**
  - The JEPA-style masked latent predictor on frozen DINOv2 features is a weaker anomaly scorer than kNN on the same features (-0.009 to -0.17). Fusing it with kNN does not reliably help.
  - The cross-view predictor learns to ignore the other cameras, so no source information reaches the target score, and a defective source cannot contaminate it. This repeats R1 (D021 to D024) with a different architecture.
  - Contamination needs a model that actually uses its source. B1 builds one on purpose.
- **Seeds (P1.4).**
  - Borderline on H-P1a: audiojack, wooden_beads and switch (an interval end within 0.005 of 0). Under the literal reading, every category is borderline on H-P1d.
  - For H-P1a to change, the seeds would have to lift porcelain_doll's fusion from -0.028 (upper bound -0.022) to non-negative **and** move two more categories above 0. I judge this very unlikely.
  - So the seeds stay "if time allows", behind B1 and the presentation work. If they are run, the D037 combination rule applies.

### D039 — B1 result: the engineered predictor leaks 19% of the synthetic defect signal and the prototype restriction removes 94% of that leak (H1-B SUPPORTED; SYNTHETIC); control arm B1.4 registered (2026-11-17, 07:35 UTC)
- B1 ran as registered: smoke 05:14 to 05:19 UTC (passed), full run 05:21 to 07:22 UTC, no errors. Executed copies: `notebooks/b1_smoke.ipynb`, `notebooks/b1_run.ipynb`.
  - Training (120 epochs each, seeds 0, 1, 2): L-unrestricted `e32acf`, `4f4c07`, `87de35` (best validation loss 0.0888 to 0.0891); L-prototype `dc6dd7`, `70b5ed`, `ed8209` (0.1269 to 0.1277).
  - Scoring: `b1-score_{b66e62, a7087e, 0e6200, e6eb36, 5f6322, 97ad46}`. Analysis: `results/20261117T071246Z_b1-analyze_bf1d00/`. Decision: `results/20261117T072238Z_b1-decision_c4e797/`.
  - The S1 reference rows reproduce the point values of the S1 analysis exactly (same code path, existing `s1-score` runs).
- **Synthetic defects and synthetic overlap (self-copy source). Not evidence about physical contamination.**
- **Registered endpoints** (313 ids, 2,519 targets; scores averaged over 3 seeds; 95% id-cluster bootstrap):

  | Arm | TDE | SUP | SR = SUP / TDE | FAS |
  |---|---|---|---|---|
  | L-unrestricted | 0.1114 [0.1072, 0.1160] | 0.0212 [0.0203, 0.0222] | **19.1% [18.2, 19.9]** | 0.0006 [0.0005, 0.0008] |
  | L-prototype | 0.0950 [0.0911, 0.0993] | 0.0010 [0.0009, 0.0012] | **1.06% [0.90, 1.23]** | 0.0002 [0.0001, 0.0004] |
  | S-unrestricted (S1 reference) | 0.1067 | 0.0003 | 0.30% [0.21, 0.40] | 0.0002 |
  | S-prototype (S1 reference) | 0.0885 | 0.00002 | 0.02% [-0.03, 0.08] | 0.0001 |

- **Instrument check: PASS.** The lower bound of SR(L-unrestricted) is 18.2%, above the registered 10%. The position-matched residual path creates the leak that S1 could not (0.3%).
- **H1-B: SUPPORTED.**
  - SR(L-prototype) - SR(L-unrestricted) = -0.180 [-0.188, -0.172], paired by id; the interval is below 0.
  - Reduction (SR_u - SR_p) / SR_u = 94.4%, above the registered 50%.
  - Absolute: SUP difference -0.0202 [-0.0212, -0.0193].
- Ratio check: both TDE intervals are far from 0 (lower bounds 0.107 and 0.091), so the ratios are well defined.
- **The restriction reduces the leak; it does not remove it.** SR(L-prototype) is 1.06% and its interval excludes 0.
- **The false-alarm shift is small in both arms:** 0.6% and 0.3% of the target-defect effect. In this design a defective source hides a target defect far more than it raises the score of a normal target.
- **Cost (registered):**
  - Synthetic defect signal: TDE is 15% smaller for the prototype arm (0.0950 against 0.1114). The S1 gap is about the same (0.0885 against 0.1067).
  - Image AUROC on physical defects, no source: L-prototype 0.785, L-unrestricted 0.790.
  - Image AUROC on physical defects with the self-copy source A(t): L-prototype 0.764, L-unrestricted 0.732 (S1 references: 0.767 and 0.774). A(t) of a defective view contains the same physical defect, so this is a both-views case. Intervals for these changes are exploratory analysis X3 of B1.4.
  - Within-NG-set gate statistic: every interval is above 0. With A(t) against no source: L-unrestricted 0.0376 against 0.0446; L-prototype 0.0447 against 0.0404.
- **Secondary check with real other-camera sources (seed 0; R1 E1 definitions): no material leakage in either arm.**
  - Defective target (suppression stratum, 107 ids): L-unrestricted +0.0003 [-0.0010, +0.0015], which is 0.6% of the within-set target-defect effect (0.0458); L-prototype -0.0009 [-0.0019, +0.00002].
  - Defect-free target in an NG set (false-alarm stratum, 135 ids): L-unrestricted -0.0011 [-0.0020, -0.0003]; L-prototype -0.0005 [-0.0013, +0.0003]. The L-unrestricted interval excludes 0, but the effect is a tenth of the clean camera-swap noise proxy (0.0108) and has the opposite sign of a false alarm.
  - Both arms pass the R1 validity gate: 0.0458 [0.0396, 0.0518] and 0.0407 [0.0345, 0.0470].
  - This is what B1.2 expected: p' = p is not a correspondence across cameras, so the copy path has nothing aligned to copy. Runs: `riad-score_401d75`, `riad-score_211dee`, `riad-gate_d2d589`, `riad-gate_eec1a4`.
- **What this supports:** when a predictor can copy an aligned source token, a defect present in both views is partly explained away (19% of its signal). Restricting the prediction to normal prototypes removes 94% of that effect, at a cost of 15% of the synthetic defect signal. This is the first registered positive result of the project.
- **What it does not support:**
  - That real multi-view systems leak. R1, R2, P1 and the secondary check above found no material leak with real camera pairs.
  - That the output restriction alone is responsible. The two arms also differ in the residual path (B1.4, next point).
  - Generality: one category (audiojack), one encoder (DINOv2-B), one defect generator, an engineered copy path.
- **Control arm B1.4 registered** (`docs/PROTOCOL.md` B1.4, saved 07:30:35 UTC; after the result above and before any output of the new arm, whose first smoke run started 07:33:19 UTC).
  - Q-unrestricted = L-unrestricted without the residual path: the same source paths as L-prototype, a free output layer.
  - Rules fixed in the protocol: the B1 instrument check (lower bound of SR(Q-unrestricted) above 10%), then H1-B2 (interval below 0 and at least half removed). If the instrument check fails, the B1 leak is attributed to the residual path and the conclusion is limited accordingly.
  - Exploratory analyses X1 to X4 are listed in the protocol: SR per seed, source use, physical-defect AUROC change, within-set change.
  - Code: `notebooks/b1_addendum.ipynb`. `LeakyPredictor` gets a `residual` flag with B1's behaviour as the default; the change to the registered notebook is confined to cell 3 (constructor flag, forward condition, `load_model`). Expected cost: about 55 min of GPU.
  - My call, under the user's delegation: the control is cheap, and without it the B1 claim cannot separate the restriction from the missing copy path.
  - Smoke (2 epochs, seed 0, tagged smoke; pipeline check, numbers carry no information): 07:31 to 07:36 UTC, passed. Runs `b1q-train-unrestricted_bc5a8c`, `b1-score_d399de`, `b1q-analyze_2a694d`, `b1q-decision_a3fe14`; executed copy `notebooks/b1q_smoke.ipynb`. The existing B1 smoke runs were cache hits (nothing retrained).
  - Checkpoint hashes: `runs/_hash_models.py` now also records `runs/*/checkpoints/best.pt` (the checkpoint that scoring loads) in `runs/_model_sha256.jsonl`. Until now only `model.pt` files were hashed, so the R1, S1 and B1 predictor checkpoints had no recorded hash. They are hashed as they exist today.

### D040 — B1.4 result: without the copy path the unrestricted predictor leaks 5.1%, below the 10% threshold. Instrument check FAIL, H1-B2 not tested; the B1 leak is attributed to the residual path and D039's conclusion is limited (SYNTHETIC) (2026-11-17, 09:20 UTC)
- B1.4 ran as registered: full run 07:38 to 08:31 UTC (`runs/_b1q_chain.done`, log `runs/_b1q.log`), no errors or warnings in the executed copy `notebooks/b1q_run.ipynb`. All B1 runs were cache hits (nothing retrained).
  - Training, Q-unrestricted (120 epochs; seeds 0, 1, 2): `b1q-train-unrestricted_61baa4`, `_5bf613`, `_9d6914`; 966 to 981 s each; peak GPU 2.48 GB. Best validation loss 0.0865 to 0.0871, slightly lower than L-unrestricted (0.0888 to 0.0891), so the copy path does not help fit normal data.
  - Scoring (family `queryonly`): `b1-score_ca2972`, `_27f6ab`, `_16cb16`. Analysis: `results/20261117T083041Z_b1q-analyze_4323bb/`. Decision and X1 to X4: `results/20261117T083109Z_b1q-decision_69932d/`.
  - Code state: commit `dcedceb` plus the uncommitted run outputs (dirty-diff hash in each `run.json`).
- **Synthetic defects and synthetic overlap (self-copy source), as B1. Not evidence about physical contamination.**
- **Registered endpoints** (313 ids, 2,519 targets; seed-averaged; 95% id-cluster bootstrap):

  | Arm | Source paths | TDE | SUP | SR = SUP / TDE | FAS |
  |---|---|---|---|---|---|
  | L-unrestricted (B1) | aligned query + copy path | 0.1114 [0.1072, 0.1160] | 0.0212 [0.0203, 0.0222] | 19.1% [18.2, 19.9] | 0.0006 [0.0005, 0.0008] |
  | **Q-unrestricted (B1.4)** | aligned query | 0.1103 [0.1059, 0.1149] | 0.0057 [0.0053, 0.0060] | **5.14% [4.81, 5.51]** | 0.0006 [0.0004, 0.0008] |
  | L-prototype (B1) | aligned query | 0.0950 [0.0911, 0.0993] | 0.0010 [0.0009, 0.0012] | 1.06% [0.90, 1.23] | 0.0002 [0.0001, 0.0004] |

- **Instrument check: FAIL.** The lower bound of SR(Q-unrestricted), 4.81%, is below the registered 10%. The notebook also requires the TDE interval above 0 (the S1.4 ratio rule); it is (0.106 to 0.115).
- **H1-B2: not tested (no material leak without the residual path).**
- **Registered consequence, applied:** the B1 leak is attributed to the residual path. D039's conclusion is limited to: *a predictor restricted to normal prototypes, which cannot contain a copy path, leaks far less than an unrestricted predictor that has one.* D039's "the prototype restriction removes 94% of that leak" is to be read in this limited sense. It is not evidence that the output restriction itself stops a material leak.
- Descriptive, as registered:
  - What the copy path adds: SR(L-unrestricted) - SR(Q-unrestricted) = +0.139 [+0.133, +0.146], 77% of the B1 gap of 0.180.
  - Output restriction with matched source paths: SR(L-prototype) - SR(Q-unrestricted) = -0.041 [-0.044, -0.038] (79% less); SUP -0.0047 [-0.0050, -0.0044]. The leak reduced here is below the materiality threshold.
- **Cost** (registered, as B1.2): image AUROC on physical defects with no source, Q-unrestricted 0.792 and L-prototype 0.785; with A(t), 0.765 and 0.764. Within-NG-set gate statistic for Q-unrestricted: 0.0463 [0.0394, 0.0528] with A(t), 0.0441 [0.0374, 0.0506] with no source.
- **Exploratory X1 to X4** (listed in the protocol before any B1.4 output but after B1's were known; not hypothesis tests):
  - X1, SR per seed: Q-unrestricted 5.36%, 5.08%, 4.99%; L-unrestricted 19.05% to 19.10%; L-prototype 0.92% to 1.24%. The ordering holds in every seed.
  - X2, source use (score units). TDE gain, how much a clean source sharpens the defect signal over no source: L-unrestricted 0.0107 [0.0097, 0.0118], Q-unrestricted 0.0101 [0.0090, 0.0111], L-prototype 0.0053 [0.0046, 0.0061]. Normal benefit: 0.0133, 0.0098, 0.0077.
  - So, against Q-unrestricted, the prototype output gives up 0.0048 of TDE gain and removes 0.0047 of suppression. My reading: in this design it reduces useful and harmful source influence by about the same absolute amount. It does not selectively remove the harmful part.
  - X3, physical defects. A(t) of a defective view shows the same physical defect, so this is a both-views case. AUROC change, A(t) minus none: L-unrestricted -0.058 [-0.067, -0.050]; Q-unrestricted -0.027 [-0.033, -0.020]; L-prototype -0.022 [-0.028, -0.016].
  - L-prototype minus Q-unrestricted: with A(t) -0.002 [-0.006, +0.003]; with no source -0.007 [-0.010, -0.003]. So D039's physical-AUROC advantage of L-prototype with A(t) (0.764 against 0.732) also comes from the copy path.
  - X4, within-NG-set statistic, A(t) minus none: L-unrestricted -0.0069 [-0.0099, -0.0042]; Q-unrestricted +0.0022 [+0.0001, +0.0044]; L-prototype +0.0043 [+0.0025, +0.0061].
- **Leak by source path** (synthetic; summary across S1, B1 and B1.4):

  | Source paths | Unrestricted output | Prototype output |
  |---|---|---|
  | cross-attention only (S1) | 0.30% | 0.02% |
  | plus the position-matched query term | 5.1% | 1.06% |
  | plus the copy path | 19.1% | not possible |

  Only the copy path produced a material leak.
- **Thesis consequence (my reading; state it as such).** No tested configuration, real or synthetic, shows a material leak that the normal-prototype output stops and that a predictor without a copy path does not already avoid. So the proposal's defence is not shown to be needed. The supported claim is the limited one above.
- Not tested: higher-capacity or end-to-end predictors, which might learn an equivalent of the copy path when views are aligned.
- Notes:
  - The `queryonly`/prototype rows of the B1.4 analysis reuse the L-prototype score runs. Their point values are identical to the `leaky`/prototype rows; interval ends differ by at most 0.0004 because the bootstrap draws differ between the two rows.
  - `runs/_b1_smoke.log` was overwritten by the B1 chain's own smoke step; the earlier version is in git history.
  - Figure render `results/20261117T073920Z_figures_08b8ab/` predates the figure-6 label fix (its threshold label sits next to the panel title).
  - Figure 6 now takes its title from the B1.4 decision when that exists (the limited conclusion above) instead of from D039's.
  - `docs/LEDGER.md` was regenerated from all run directories; it had not been regenerated since J1. The ledger cell (`notebooks/realiad.ipynb`) now also marks runs whose config sets `smoke` (at any level), and lists `protocol`.
  - **Entry-point gap in run records.** Every notebook-era run records `command = notebooks/realiad.ipynb`: the notebook that defines the `Run` class, not the notebook that launched the run. Past records are not rewritten. The launching notebook follows from the stage prefix:

    | Stage prefix | Launching notebook |
    |---|---|
    | `riad-*` | `realiad.ipynb` or its executed copies (`realiad_<category>.ipynb`, `realiad_ijepa.ipynb`, `realiad_audiojack_512.ipynb`, `realiad_j1_*.ipynb`, `realiad_knn_only.ipynb`) |
    | `s1-*` | `stress.ipynb` |
    | `j1-*` | `jepa_adapt.ipynb` |
    | `j2-layers` | `j2_layers.ipynb` |
    | `j2c` | `j2c_confirm.ipynb` |
    | `p1-*` | `p1_masked.ipynb` |
    | `j3` | `j3_confirm.ipynb` |
    | `b1-*` | `b1_leaky.ipynb`, except the three `b1-score` runs of family `queryonly` (`ca2972`, `27f6ab`, `16cb16`), launched by `b1_addendum.ipynb` |
    | `b1q-*` | `b1_addendum.ipynb` |
  - My call, under the user's delegation: no further B1 arms. The registered rule has settled the question this control was built for.

### D041 — Disk cleanup: seven J1 adapted caches, the full-frame Tube cache and two R2 caches deleted; checkpoint cleanup proposed, not done (2026-11-26)

- **What was deleted (by another session on 2026-11-26, because C: was 100% full).** Feature caches under `data/features/`, all regenerable by re-running feature extraction:
  - the seven J1 adapted caches `realiad_audiojack_256_adapt-<arm>-<run>_448crop`: `inv-206718`, `inv.novic-7f392a`, `inv.short-1d87aa`, `jepa-844f6a`, `jepa.novic-500be3`, `jepa.short-2b0ce8`, `xjepa-9402f8`;
  - `Tube_dinov2_448` (M2AD protocol v1, full frame; `Tube_dinov2_448crop` is kept);
  - `realiad_audiojack_512_dinov2_448crop` (R2) and `realiad_audiojack_256_ijepa_448crop` (R1-IJ).
- **Nothing that a reported number depends on was lost.** Every result is computed from per-target scores saved under `runs/*/predictions/` and from the tables in `results/`; neither was touched.
- **How to regenerate.** The extraction cells rebuild a cache when `meta.json` or `done.npy` is missing:
  - adapted caches: `notebooks/realiad_j1_audiojack_<arm>.ipynb`, from the kept `encoder.pt` of j1-adapt runs `206718`, `7f392a`, `1d87aa`, `844f6a`, `500be3`, `2b0ce8` and `9402f8` (about 2 minutes each);
  - `Tube_dinov2_448`: the current notebook only builds crop caches. The full-frame v1 cache came from `src/extract_features.py --category Tube --res 448` (removed in D019; last present at commit `96cd3c0`, run `20261113T062049Z_extract_45fbe0`, 289 s). It needs `data/raw/m2ad/Tube.zip`.
    - Only protocol v1 used it, and v1 is kept as history in STATUS.
  - the 512 px and I-JEPA caches: `notebooks/realiad_audiojack_512.ipynb` and `notebooks/realiad_ijepa.ipynb`.
  - A regenerated cache is not guaranteed to be bit-identical to the original (GPU kernels), so treat any re-scored number as a reproduction, not the original.
- **Code that assumed the caches exist.**
  - `notebooks/j1_analysis.ipynb` and `notebooks/mechanism.ipynb` find adapted arms by globbing `data/features/realiad_*_adapt-*`. With the caches gone they would silently drop those arms.
  - Both now `assert` the caches are present and name the regeneration notebook.
  - `notebooks/summary.ipynb` names the 512 px and I-JEPA caches only as labels for saved analyses and still runs.
- **Checkpoint cleanup (tiers 1 and 2 done on 2026-11-26, user: "delete what u think u can delete").** 33.8 of the 35.4 GB in `runs/` are model checkpoints. Per-run detail is in `docs/cleanup/runs_checkpoints_2026-11-26.csv`. Run folders themselves stay, because the ledger and predictions are the record of every run.
  - Tier 1, 14.0 GB: `last.pt` wherever `best.pt` exists. It is training-resume state for finished runs; every scoring cell loads `best.pt`. J3 already drops it after training.
  - Tier 2, 4.4 GB: all checkpoints of killed, failed, interrupted and smoke runs (15 runs).
  - Tier 3, 13.4 GB: `best.pt` of the remaining 99 completed predictors. Only needed to re-score with new sources; **kept**; delete once results are final.
  - Always kept: `encoder.pt` of completed j1-adapt runs (the only copy of the adapted encoders), P1 predictor weights (48 MB each), predictions, logs and `run.json`.
- **Also deleted on 2026-11-26 (my call under the same delegation).** No remaining experiment needs these:
  - `data/features/Tube_dinov2_448crop`, 24.2 GB (M2AD work is closed);
  - `data/raw/m2ad/Tube.zip`, 16.7 GB (re-download at the pinned revision, with the sha256 in README);
  - the four `s1_*` files in `realiad_audiojack_256_dinov2_448crop`, 12.9 GB (S1 is done; `stress.ipynb` rebuilds them in about 4 minutes).
  - Total freed: 72.1 GB. Every deleted path and its size is in `docs/cleanup/deleted_2026-11-26.jsonl`.
- **Kept until the remaining experiments are decided.** The `p1_*` caches and the porcelain_doll and switch DINOv2 caches (P1 seeds 1–2 only); the wooden_beads, mint and audiojack DINOv2 caches (J1 replication, A-ijepa); and tier 3.

### D042 — P1 seeds and the J1 replication closed without running; all remaining DINOv2 and P1 feature caches deleted; best.pt kept (2026-11-26)

- **Context.** The user said "you decide and delete it" about the caches that D041 kept for the remaining experiments.
- **Decisions (autonomous, under that delegation).**
  - **P1 seeds 1 and 2 (P1.4): closed, not run.** They were registered as "if time allows" behind B1 and the presentation. D038 judged a verdict change very unlikely: it would need porcelain_doll's fusion to go from -0.028 to non-negative and two more categories to move above 0. The P1 result stands on seed 0 with that limitation stated.
  - **J1 replication on wooden_beads and mint (J1.3): closed, not run.** D028 postponed it because it would cost about 27 h of GPU to confirm a large negative; J3 then failed to replicate the one exploratory positive on 6 new categories. Report J1 as audiojack-only.
  - **A-ijepa stays open.** It needs the frozen audiojack DINOv2 baseline cache re-extracted first.
- **Deleted** (101.5 GB; paths and sizes appended to `docs/cleanup/deleted_2026-11-26.jsonl`): `data/features/p1_{audiojack,wooden_beads,mint,porcelain_doll,switch}_256_dinov2b_b8` and `data/features/realiad_{audiojack,wooden_beads,mint,porcelain_doll,switch}_256_dinov2_448crop`.
  - All of them rebuild from `data/raw/realiad` (all 30 categories are kept) when their notebook runs. Extraction takes 1.5 to 4 minutes per category, plus prep.
  - Rebuilt caches may not be bit-identical to the originals, so any re-scored number is a reproduction, not the original.
- **Kept on purpose:**
  - `best.pt` of the 99 completed predictors (13.4 GB): re-training them would cost on the order of 50 GPU hours, against minutes for any cache;
  - the `*_crops448` caches, `data/raw/realiad` and `data/models` (user instruction);
  - all predictions, logs and run records.
- **Disk.** C: free space went from 130 GB before D041 to 293 GB.
