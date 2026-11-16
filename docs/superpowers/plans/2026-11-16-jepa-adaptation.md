# Protocol J1 (JEPA-style encoder adaptation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train three adapted DINOv2 ViT-B/14 encoders (A-inv, A-jepa, A-xjepa) under one fixed budget and run each through the unchanged Real-IAD pipeline against frozen DINOv2.

**Architecture:** A new notebook `notebooks/jepa_adapt.ipynb` executes the definition cells of `realiad.ipynb` (config, Run provenance, data, crop), as `stress.ipynb` does, then defines a crop cache, the three objectives and a resumable training stage. `realiad.ipynb` gains one encoder branch, `RIAD_ENC=adapt:<run_id>`, that loads the saved encoder weights. Everything downstream is reused.

**Tech Stack:** PyTorch 2.11 (bf16 autocast, `torch.utils.checkpoint`), transformers 5.6.2 `Dinov2Model` (`embeddings`, `encoder.layer[i](h) -> h`, `layernorm`), nbconvert headless runs.

**Spec:** `docs/superpowers/specs/2026-11-16-jepa-adaptation-design.md`

## Global Constraints

- Base `facebook/dinov2-base` for every arm. Trainable: blocks 8 to 11 and `layernorm`. Blocks 0 to 7 run under `torch.no_grad()`.
- 448 px object crop exactly as R1/R2 (`crop_box`, `preprocess` from `realiad.ipynb`).
- EMA momentum cosine 0.996 to 1.0; AdamW lr 1e-4, cosine with 5% warmup, weight decay 0.05; bf16 autocast.
- Predictor: 6 layers, width 384. Masking: 4 foreground target blocks (I-JEPA scales); VIC weights as EPAR.
- The same batch size and step count for every arm, fixed by Task 1 and written into PROTOCOL.md before Task 4 runs.
- Training data: training ids of the id-disjoint split, normal images only. Last checkpoint is used; nothing selected on test outputs.
- Every stage uses `Run` / `find_run` (unique run id, config, git hash, never overwrite) and resumes from `checkpoints/last.pt`.

## Review Focus

1. Representation collapse (all patch features equal): the training log must show it. Task 3 test: VIC variance term > 0 for constant input and about 0 for unit-variance input; Task 4 logs per-epoch feature std.
2. Masks touching background: target blocks must lie on object patches. Task 3 test: every sampled target index has `FG[idx]` true.
3. An adapted encoder that silently loads the base weights: Task 5 test checks that the loaded state-dict sha256 equals the run's recorded hash and that features differ from frozen DINOv2.
4. A zero-step adapted encoder must reproduce frozen features. Task 5 test: max abs difference < 1e-2 in fp16.
5. 8 GB OOM in the middle of a run: Task 1 fixes the batch with at least 10% VRAM headroom at the worst arm (A-xjepa).

---

### Task 1: Memory and timing probe (laptop)

**Files:** Create `notebooks/jepa_adapt.ipynb` (generator `scratchpad/make_jepa_nb.py`): setup cell, `Encoder` wrapper, `Predictor`, probe cell.

**Interfaces:**
- Produces: `class AdaptEncoder(nn.Module)` with `forward(x: Tensor[B,3,448,448], keep: LongTensor[B,K] | None) -> Tensor[B,K or 1024,768]` (patch tokens only, CLS dropped); `class JPredictor(nn.Module)` with `forward(ctx: Tensor[B,K,768], ctx_idx, tgt_idx, ctx_cam=None, tgt_cam=None) -> Tensor[B,M,768]`; `probe(arm: str, batch: int) -> dict(peak_gb, sec_per_step)`.

- [ ] Step 1: Probe each arm at batch 4, 8, 12 on random 448 px input with real masking shapes (context about 75% of 1024 patches, 4 target blocks). Record peak `torch.cuda.max_memory_allocated` and mean time over 10 steps after 3 warm-up steps.
- [ ] Step 2: Check `loss.isfinite()` for every probe and that the peak at the chosen batch is ≤ 7.3 GB (8 GB minus 10%).
- [ ] Step 3: Choose the largest batch that passes for A-xjepa, and the step count that gives about 3 h for the slowest arm. Save as a `j1-probe` run (`metrics.json`).
- [ ] Step 4: Commit.

### Task 2: Crop cache

**Files:** Modify `notebooks/jepa_adapt.ipynb` (cell `crop_cache()`).

**Interfaces:** Produces `CROPS: np.memmap uint8 [N_TRAIN_NORMAL, 448, 448, 3]` and `CROP_ROWS: list[int]` (indices into `ROWS`), saved under `FEAT_DIR.parent / f"realiad_{CATEGORY}_256_crops448"`.

- [ ] Step 1: Assert crops match `preprocess` exactly for 5 random rows (same pixels before normalisation), and that only train-split, non-validation-id, normal images are included.
- [ ] Step 2: Commit.

### Task 3: Objectives

**Files:** Modify `notebooks/jepa_adapt.ipynb` (cells `sample_blocks`, `vic`, `loss_inv`, `loss_jepa`, `loss_xjepa`).

**Interfaces:** `sample_blocks(fg: BoolTensor[1024], rng) -> (ctx_idx: LongTensor, tgt_idx: list[LongTensor])`; `vic(z: Tensor[N,D]) -> (var, cov)` across patches; each `loss_*(batch) -> Tensor[]` scalar.

- [ ] Step 1: Tests as asserts: target indices ⊂ foreground; context ∩ targets = ∅; `vic` variance term > 0.5 for constant `z` and < 0.05 for `torch.randn(1024, 768)`; each loss finite and backpropagates only into blocks 8 to 11, the layernorm and the predictor (gradient `None` on block 0).
- [ ] Step 2: Commit.

### Task 4: Training stage and protocol registration

**Files:** Modify `notebooks/jepa_adapt.ipynb` (cell `adapt(arm, seed=0)`); modify `docs/PROTOCOL.md` (append J1 with Task 1 values); modify `docs/DECISION_LOG.md`.

**Interfaces:** `adapt(arm: str) -> Path` run dir with `encoder.pt` (trainable params only, plus sha256 in `metrics.json`), `history.json` (loss, VIC terms, feature std per epoch).

- [ ] Step 1: A 20-step smoke run per arm (marked `smoke=True` in its config, kept in the ledger) resumes correctly after a manual stop at step 10: same loss at step 11 as an uninterrupted run, within 1e-3.
- [ ] Step 2: Append protocol J1 (arms, budget from Task 1, endpoints from the spec) to PROTOCOL.md and commit **before** the real runs.
- [ ] Step 3: Run the three arms on audiojack (headless, sequential, background) and commit the ledger.

### Task 5: Adapted encoder in the pipeline

**Files:** Modify `notebooks/realiad.ipynb` cell 1 (`ENCS`) and cell 7 (`load_encoder`).

**Interfaces:** `RIAD_ENC=adapt:<run_id>` makes `ENC = dict(name=f"adapt-{arm}-{run_id[-6:]}", base="facebook/dinov2-base", ckpt=..., sha256=..., patch=14, res=448)`; `load_encoder()` loads base plus the state dict.

- [ ] Step 1: Tests: sha256 check (Review Focus 3); a zero-step state dict reproduces frozen features (Review Focus 4).
- [ ] Step 2: Run the pipeline per arm: `RIAD_ENC=adapt:<id> ... --output realiad_j1_<arm>.ipynb`.
- [ ] Step 3: Commit.

### Task 6: Analysis and replication

**Files:** Modify `notebooks/summary.ipynb` generator (encoder column already parsed from the feature dir name; add a paired kNN-AUROC difference vs frozen with id-cluster bootstrap); write D-entry and STATUS.

- [ ] Step 1: Primary endpoint table: arm minus F0 image AUROC (kNN; unrestricted) with 95% CI, plus A-inv comparison.
- [ ] Step 2: If audiojack finished without technical failure, run wooden_beads and mint (registered), then rerun the summary.
- [ ] Step 3: Findings cells, D-entry, STATUS, commit.
