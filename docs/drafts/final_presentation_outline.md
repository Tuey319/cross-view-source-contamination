# Final presentation: slide outline (draft)

Draft of 2026-11-17, built from `docs/STATUS.md` and the result folders listed under "Where each number comes from". If a number here disagrees with STATUS, STATUS wins.

**Assumed format:** about 15 minutes plus questions, for CS faculty who may not know anomaly detection. 16 core slides, with backup slides for questions. **For 10 minutes:** drop slides 6, 8, 12 and 13, merge 9 with 10, and fold 5 into 4.

**The story in one sentence:** We built a test for whether a defective helper camera hides or invents defects in another camera's anomaly score. On real defects it never did. A leak appeared only when we gave the model a way to copy the helper view. None of the JEPA variants beat frozen DINOv2.

**Wording rules (they protect you in questions):**
- Say "not measurable" or "inside the noise proxy", never "contamination does not exist".
- Say "noise proxy", not "noise floor": no dataset had repeated captures of the same part.
- Say "synthetic" every time you show S1, B1 or B1.4.
- Do not call the prototype method successful. Say what it does: it blocks a copy path, and the models we tested did not need one blocked.
- Let the slide title carry the claim. Crop the title line off figures 1 and 3 to 6, since it repeats the claim. Figure 1's title is also cut off at the right edge.

## Core slides

### 1. Title (30 s)
**Title:** When the helper camera is broken: source contamination in cross-view industrial anomaly detection
**On slide:** [your name] · URD-401 Honors Undergraduate Research Thesis · Advisor: Dr. Etienne · CMKL University · November 2026
**Say:** "Factories check parts with several cameras at once. My thesis asks what happens when the camera that is supposed to help is itself looking at a defect."

### 2. Factories inspect each part from several cameras (1 min)
**Show:** the five camera views of one Real-IAD audiojack capture. Label one "target" and one "source".
**On slide:**
- Anomaly detection: train on normal parts only, flag anything that looks different.
- Multi-view models score one view (the target) with help from the other views (the sources).
- Recent multi-view methods: GLAD, PAR, MVAD.
**Say:** Defects are rare, so the model only sees normal parts during training and learns what normal looks like. When a part is photographed from several angles, newer models let one view help score another. If the source view says "this part looks normal here", the model can be more confident about the target.

### 3. The risk: what if the helper view is itself defective? (1 min)
**Show:**
```
target shows defect + source shows defect  ->  score drops?  = suppression (missed defect)
target is clean     + source shows defect  ->  score rises?  = false alarm
```
**On slide:**
- Suppression: the source's defect makes the target's defect look "expected" (Defect Suppression Score, DSS).
- False alarm: the source's defect raises a clean target's score (False-Alarm Shift, FAS).
- The closest work, GLAD, studies the opposite flow: normal views hiding an anomaly. In our literature screen, no paper holds the target fixed and swaps the source.
**Say:** A model that learns to use the other views could also learn to trust them too much. If the helper view shows the same scratch, the model may treat the scratch as normal and miss it. If only the helper is scratched, it may flag a clean view. Nobody had measured either effect directly.

### 4. The test: keep the target fixed, swap only the source (1.5 min)
**Show:**
```
            same target image (never changes)
                       |
  clean source  ---> model ---> score A
  defect source ---> model ---> score B      effect = B - A, paired per target
```
**On slide:**
- The target image is identical in both runs, so any score change comes from the source.
- Report the effect as a % of the target's own defect signal, next to a noise proxy (swap one clean source camera for another).
- Validity gate first: a model must score defect-showing views above defect-free ones. All thresholds were fixed before any results existed.
**Say:** Because the target image never changes, the score difference isolates the source. We compare it with two yardsticks: how strongly the model reacts to the target's own defect, and how much the score moves when we swap between two clean cameras. A model has to pass the validity gate before its swap results count: it has to see defects at all. Statistics resample whole part ids, never pixels or patches, with 2,000 bootstrap resamples.

### 5. Four detectors on two frozen encoders (1 min)
**Show:** four boxes in a row: kNN (single view) | no-source predictor | unrestricted cross-view predictor | normal-prototype predictor (proposed). Underneath: DINOv2 ViT-B/14 and I-JEPA ViT-H/14, both frozen.
**On slide:**
- kNN memory bank (PatchCore-style): a strong single-view baseline.
- The predictors guess the target's features from the source. The anomaly score is how far the real target is from the guess.
- Proposed method: the guess must be a mix of normal prototypes, so it can never "predict" a defect.
**Say:** The unrestricted predictor can output anything. In principle it could copy a defect from the source and make the target's defect look expected. The proposed method can only output combinations of normal patterns learned from defect-free parts, so it cannot copy a defect.

### 6. What public data can and cannot test (1 min; cut for 10 min)
**On slide:**
- M2AD (12 views × 10 lightings) has no part captured both clean and defective, and no repeated captures. Its cross-view predictors failed the validity gate, so their swap results were not interpreted.
- Real-IAD (5 simultaneous cameras, 30 categories, per-view labels) supports camera swaps within one capture. Clean and defective folders share part ids, but we found no evidence that an id is the same physical part.
- So no public dataset supports the exact swap of the same part going from clean to defective, or a true re-capture noise floor. We used camera swaps for real defects, and synthetic swaps for stress tests only.
**Say:** The proposal's ideal experiment photographs the same part clean, then damaged. We audited both multi-view datasets and neither has that. The best real test available is swapping which camera acts as the source within one capture.

### 7. Main result: on real defects, a defective source camera changes nothing measurable (1.5 min)
**Show:** `results/20261115T223822Z_riad-summary_fdc319/fig_e1_pct_of_target_defect.png`. Point out that every blue dot sits inside its grey bar.
**On slide:**
- 5 categories with DINOv2, plus audiojack at 512 px and with I-JEPA; 3 training seeds. Every model passed the validity gate.
- All 28 effects fall between −1.1% and +3.7% of the target's defect signal, smaller than the noise proxy in every row.
- With DINOv2, the 95% intervals rule out suppression above 2.2% and false alarms above 1.9% of the defect signal.
**Say:** Each row is one model on one dataset. In the left panel the target is defective, and a negative value would mean the source hides the defect. In the right panel the target is clean, and a positive value would mean a false alarm. The grey bar shows how much the score moves anyway when we swap between two clean cameras, and every effect sits inside it. Five intervals exclude zero, but only one points toward suppression, and that one is 1.1%.

### 8. Why nothing leaks: the models do not use the source's defect (1 min; cut for 10 min)
**On slide:**
- Image AUROC per category:

| Category | kNN | Unrestricted | Prototype |
|---|---|---|---|
| audiojack 256 px (seed 0) | 0.868 | 0.773 | 0.755 |
| audiojack 512 px | 0.869 | 0.780 | 0.758 |
| wooden_beads | 0.923 | 0.802 | 0.793 |
| porcelain_doll | 0.874 | 0.839 | 0.825 |
| switch | 0.915 | 0.750 | 0.719 |
| mint | 0.799 | 0.749 | 0.727 |

- Single-view kNN is best everywhere, and cross-view prediction never beat the no-source predictor.
- Exploratory, on audiojack: a source from a different capture moves scores by 2 to 4 times the noise proxy, but a defective source from the same capture does not. What matters is which part the source shows, not whether it is defective.
- The JEPA-style cross-view predictor (P1) ignores its sources: adding all 4 of them changes AUROC by at most 0.0004.
**Say:** The models respond to which part the source shows, but not to whether it shows a defect. Real camera pairs look at different regions, so there is no aligned copy of the defect for the model to use.

### 9. Can we force a leak? Only with a copy path (SYNTHETIC) (1.5 min)
**Show:** figure 6, `results/20261117T101719Z_figures_b6b0f5/fig6_b1_leak.png`. Start with the top two rows, then L-unrestricted at 19.1% and L-prototype at 1.1%.
**On slide:**
- Stress test S1: the source is a near-copy of the target with the same synthetic defect. Leak: 0.30%, still nothing.
- B1: we give the predictor a direct copy path from the aligned source patch. Leak: 19.1% [18.2, 19.9], above our 10% threshold.
- Same setup with the output restricted to normal prototypes: 1.06% [0.90, 1.23], 94% less.
**Say:** Real data never leaked, so we could not test the defence there, and we built a model designed to leak. "Leak" means the share of a defect's signal that disappears when the source shows the same defect. With a copy path, 19% disappears. With the prototype restriction, 1%.

### 10. The control: without the copy path, the leak is below threshold (1 min)
**Show:** figure 6 again, with Q-unrestricted (5.1%) highlighted.
**On slide:**
- B1.4, a control registered in advance: the same unrestricted predictor with only the copy path removed leaks 5.1% [4.8, 5.5], below the 10% threshold.
- So most of the 19.1% came from the copy path (13.9 of the 18.0-point gap), not from the missing prototype restriction.
- The restriction has a cost: the defect signal is 14% smaller (0.095 against 0.110), and about half the useful help from the source is lost (exploratory).
**Say:** A fair test of the defence needs a control that differs only in the prototype restriction. That control leaked 5.1%, under the threshold we fixed before running it, so by our own rule the defence's main test could not be run. We can claim that a predictor restricted to normal prototypes cannot contain a copy path, and leaks far less than one that has it. We cannot claim that the restriction is needed by models without a copy path. With real other-camera sources, neither version leaks.

### 11. JEPA track, the advisor's suggestion: no JEPA variant beats frozen DINOv2 (1 min)
**Show:** figure 1, `fig1_j1_adaptation.png` (blue dots are the registered arms).
**On slide:**
- J1: adapting DINOv2 with a JEPA objective lowers image AUROC from 0.868 to 0.773 (within-view) and to 0.304 (cross-view, below chance).
- J2 and J2c: frozen I-JEPA ViT-H is not better than frozen DINOv2 on 5 + 16 categories. At the last layer it loses in 15 of 16.
- P1: a JEPA-style masked latent predictor on DINOv2 features, alone or fused with kNN, is no better (fusion mean −0.002).
**Say:** We tried three routes to make JEPA beat DINOv2: fine-tune DINOv2 with JEPA, swap in a pretrained I-JEPA, and build a JEPA-style predictor on top of DINOv2. Under the rules fixed in advance, none of them won, across 21 Real-IAD categories.

### 12. Why adaptation hurts: defects stop standing out (30 s; cut for 10 min)
**Show:** figure 2, `fig2_m1_mechanism.png`, left panel.
**On slide:**
- Defect-patch contrast: 4.97 frozen, 1.78 after JEPA, 0.47 after cross-view JEPA.
- The view-invariance explanation we tested was not supported.
- Adaptation collapse is a known risk (PANDA, CVPR 2021). Our addition is the predictive-vs-invariance comparison and the cross-view case.
**Say:** After adaptation, defect patches look much more like their neighbours, so the detector has less to find.

### 13. Registering rules in advance caught a false positive (30 s; cut for 10 min)
**Show:** figure 4, `fig4_j3_inv_short.png`.
**On slide:**
- Exploratory, audiojack: a short invariance adaptation beat frozen DINOv2 (0.891, +0.022 [+0.011, +0.033]).
- Registered replication on new categories: −0.026 [−0.050, −0.008], 0 of 6 positive. Stopped early for futility.
- The same happened to an I-JEPA background pattern: it appeared in J2 and failed confirmation in J2c.
**Say:** This is why we fixed decision rules before seeing results. Reporting the audiojack win would have been a false claim.

### 14. Contributions (1 min)
**On slide:**
1. A fixed-target source-swap test with a validity gate, noise proxies and thresholds fixed in advance. Our literature screen was focused rather than systematic, and in it we found no prior work running this measurement.
2. A data audit: neither M2AD nor Real-IAD supports an exact same-part swap or a re-capture noise floor.
3. Evidence: with frozen-encoder predictors on Real-IAD, source contamination is not measurable (5 categories, physical defects).
4. Mechanism (synthetic): a material leak needed an aligned copy path. The prototype restriction blocks it, but a predictor without that path did not need it, and the restriction costs signal.
5. Negative JEPA results with replication: under the registered rules, frozen DINOv2 was unbeaten across 21 categories.
6. Every run is tracked: 416 runs, including 9 that were killed, interrupted or failed.

### 15. Limitations and next steps (1 min)
**On slide, limitations:**
- Frozen encoders and small predictors. End-to-end multi-view models (GLAD, PAR) were not tested.
- A camera swap also changes the viewpoint, so it is a quasi-experiment, and there is no true re-capture noise floor.
- Leak tests use synthetic defects. One 8 GB laptop GPU, 3 seeds.

**On slide, next steps:**
- Capture our own data: the same part clean and then defective from fixed cameras, plus repeated clean shots.
- Run the swap test on end-to-end multi-view models and on the MANTA dataset.

### 16. Takeaway (30 s)
**On slide:**
- On real defects, a defective helper camera did not measurably change the target's score in any model we tested.
- A leak needed a model that can copy the aligned helper view.
- The swap test is cheap and works on any model: run it before trusting a multi-view inspector.

**Say:** "Thank you. Happy to take questions."

## Backup slides (for questions)

**B1. Definitions.**
- TDE (target-defect effect) = score(defective target | clean source) − score(clean target | clean source).
- SUP = score(defective target | clean source) − score(defective target | defective source).
- Suppression ratio = SUP / TDE.
- FAS = score(clean target | defective source) − score(clean target | clean source).
- Proposal ratios: DSS = −Δ / score(target | clean source), and FAS ratio = Δ / score(target | clean source). Their medians are about 0 in every physical test, and the denominators are never near zero (at least 0.34 on Real-IAD audiojack).
- Noise proxy: mean absolute score change when one clean source camera replaces another.
- Statistics: paired 95% intervals from an id-cluster bootstrap with 2,000 resamples.

**B2. M2AD pilot (protocol v2).** kNN passes the gate (+0.055 [+0.036, +0.075]). All three predictors fail (−0.009 to −0.014, intervals include 0). Lesson: check that the instrument can see defects before testing contamination. Source: STATUS section 0.

**B3. Real-IAD audiojack detail (R1).** Gate for unrestricted: +0.050 [+0.042, +0.056]. E1 effect for a defective target: +0.0001 [−0.0002, +0.0005], against a target-defect effect of 0.0495 and a noise proxy of 0.0033. Source: STATUS section R.

**B4. I-JEPA replication (R1-IJ).** No suppression. A possible small false-alarm shift for the unrestricted model only (+0.0018 [−0.0000, +0.0035], exploratory). I-JEPA is weaker on every standard metric.

**B5. P1 detail:** figure 5, `fig5_p1.png`. It is dense, so walk through it only if asked.

**B6. J2c per category:** figure 3, `fig3_j2c_ijepa_vs_dinov2.png`.

**B7. Related work and status** (from `docs/LITERATURE_LOG.md`):

| Work | Status | Why it matters |
|---|---|---|
| GLAD | ACM MM '26 per arXiv header | Studies the opposite flow: normal views hiding an anomaly. No source swap |
| PAR | ACM MM 2026 per arXiv comment | Tests missing views only, not defective ones |
| EPAR | WACV 2027 per arXiv comment | JEPA-style adaptation for industrial AD already exists, so we do not claim JEPA-for-AD as new |
| PANDA | CVPR 2021 | Adapting pretrained features can collapse |
| Real-IAD | CVPR 2024 | 30 objects, 5 views, about 150K images |
| M2AD | Pattern Recognition per authors' README | 12 views × 10 lightings |

**B8. How the work was run.**
- Every protocol was registered in `docs/PROTOCOL.md` before its outputs existed, and every decision is in `docs/DECISION_LOG.md` (latest D040).
- 416 runs are listed in `docs/LEDGER.md`: 407 completed, 4 killed, 3 interrupted, 2 failed.
- Rerun commands are in `README.md`.
- Hardware: one RTX 5070 Laptop GPU (8 GB).

## Questions to prepare for

- **"Isn't a null result just a weak model?"** Every model first had to pass the validity gate, and all passed on Real-IAD. On M2AD the predictors failed, and we did not interpret their swaps. The intervals are also tight: with DINOv2 they exclude suppression above 2.2% of the defect signal.
- **"Why not run GLAD or PAR?"** Time and compute: everything ran on one 8 GB laptop GPU. The swap test only needs a model and a source to swap, so it applies to them directly, and that is the first next step.
- **"So does your method work?"** It does what its design guarantees: it cannot copy a defect, and when a copy path was present it cut the leak from 19.1% to 1.1% (synthetic). But the control without a copy path leaked only 5.1%, under our threshold, and the restriction costs about 14% of the defect signal. It is a safeguard for models that can copy aligned detail. The models we tested did not need it.
- **"Why camera swaps instead of the same part going from clean to defective?"** No public dataset we audited has that. Swapping cameras within one capture keeps the part and the moment fixed, and we adjust for the camera pair.
- **"Is your noise floor real?"** It is a proxy: the score change when one clean camera replaces another. A true floor needs repeated photos of the same part, which our own capture would provide.
- **"EPAR reports JEPA gains. Why not here?"** EPAR adapts a different encoder on different, multimodal datasets and adds a refinement network. Ours adapted DINOv2 on Real-IAD normals, and defect contrast collapsed (4.97 to 1.78). We do not claim JEPA cannot work, only that our registered variants did not beat frozen DINOv2 here.
- **"But I-JEPA wins on toy_brick in figure 3?"** Yes. At 2/3 depth it wins in a few single categories. The registered test over the 12 black-background categories gave −0.006 [−0.032, +0.023], with 4 of 12 positive, so the pattern does not hold.
- **"Are patches treated as independent samples?"** No. Every interval resamples whole part ids, paired by target.
- **"Are synthetic defects realistic enough?"** They appear only in labelled stress tests (S1, B1, B1.4). The main claim on slide 7 uses physical defects only.
- **"What is actually new?"** The measurement: fixing the target and swapping a clean source for a defective one. In our screen no paper does it. GLAD studies normal views hiding anomalies, and PAR tests missing views.
- **"Would higher resolution change it?"** No. Audiojack at 512 px gives the same answer, with a largest effect of +0.73%.

## Where each number comes from

| Numbers | Source |
|---|---|
| Real-data effects (−1.1% to +3.7%), gate PASS | `results/20261115T223822Z_riad-summary_fdc319/` (`e1_by_dataset.csv`, figure); STATUS headline 1 |
| 2.2% and 1.9% bounds | Derived 2026-11-17 from the same CSV: worst `ci_lo` and `ci_hi` divided by `target_defect_effect`, over the DINOv2 rows. With I-JEPA included: 2.4% and 5.7% |
| AUROC table, slide 8 | STATUS headline table and section R |
| S1 0.30% | `results/20261115T223709Z_s1-analyze_ab21d0/`; figure 6 |
| B1 19.1% and 1.06% | `results/20261117T071246Z_b1-analyze_bf1d00/`, `results/20261117T072238Z_b1-decision_c4e797/` |
| B1.4 5.1% and the cost numbers | `results/20261117T083041Z_b1q-analyze_4323bb/`, `results/20261117T083109Z_b1q-decision_69932d/` |
| J1 / M1 / J2 / J2c / J3 / P1 | `results/20261116T234801Z_j1-analysis_86a937/`, `results/20261116T180106Z_m1-mechanism_91fce2/`, `results/20261116T175136Z_j2-analysis_949a8f/`, `results/20261116T233759Z_j2c-analysis_e3e0ae/`, `results/20261117T023616Z_j3-analysis_cce383/`, `results/20261117T051336Z_p1-summary_4d9053/` |
| M2AD gate | `results/20261114T173134Z_analyze_0c7cbf/` |
| Figures 1 to 6 | `results/20261117T101719Z_figures_b6b0f5/` |
| Run counts | `docs/LEDGER.md` |

## Visuals still to make

- Slide 2: five views of one audiojack capture, taken from the dataset.
- Slides 3 and 4: the two diagrams sketched above.
- Slide 5: four labelled boxes.

Everything else uses existing figures.
