# Chapter 4 | Results

This chapter presents the results in the order the tests were run, because each test was designed after seeing what the previous one could and could not show. Section 4.1 covers the M2AD pilot, Sections 4.2 to 4.4 the real-defect tests on Real-IAD, Sections 4.5 and 4.6 the synthetic stress tests, and Section 4.7 the JEPA track. Section 4.8 answers the research questions and Section 4.9 checks the project objectives. Unless stated otherwise, intervals are 95% id-level bootstrap intervals and all synthetic results are labelled SYNTHETIC.

## 4.1 Pilot on M2AD Tube

### 4.1.1 Protocol v1: a null result that could not be trusted

The first pilot used full-frame DINOv2 features, three training seeds for the cross-view predictors, and the four swap designs of {tab:m2addesigns}. {tab:v1metrics} shows the standard metrics. The single-view kNN memory bank was clearly the best detector. The unrestricted cross-view predictor was a little better than the no-source predictor, but their intervals overlap, and the proposed prototype predictor was the weakest.

!table Standard metrics on M2AD Tube, protocol v1 (8,400 test images, 70 parts, seed 0). | v1metrics
| Method | Source | Image AUROC [95% CI] | Pixel AUROC | AUPRO (FPR 0.3) |
|---|---|---|---|---|
| kNN memory bank | none | 0.848 [0.800, 0.891] | 0.864 | 0.797 |
| No-source predictor | none | 0.736 [0.650, 0.807] | 0.861 | 0.656 |
| Unrestricted cross-view | own neighbour view | 0.757 [0.668, 0.831] | 0.833 | 0.644 |
| Normal-prototype (proposed) | own neighbour view | 0.645 [0.573, 0.709] | 0.827 | 0.623 |

{fig:v1swap} shows the paired swap effects. In the physical designs E1 and E2 every interval included zero. For example, in the E1 view swap the effect on defective targets was +0.0008 [-0.0136, +0.0150] for the unrestricted model and +0.0013 [-0.0039, +0.0074] for the prototype model. Suppression would appear as a negative effect on defective targets, and none was seen. The synthetic swap E4 showed a small and consistent positive shift of about +0.001 to +0.002 for both models, with intervals that excluded zero, but this was below the clean illumination-swap noise proxy (0.004 to 0.008), so by the protocol's rule it was not a material effect.

!fig results/20261113T125549Z_analyze_e51630/fig_swap_effects.png | M2AD Tube protocol v1: change in the target score when a clean source is replaced by a defective one, for the four designs (columns) and for defective and normal targets (rows), averaged over three seeds. Dots are parts, large dots with bars are means with 95% part-bootstrap intervals, and grey ticks show the noise proxy. Saved by run 20261113T125549Z_analyze_e51630. | 16 | v1swap

At first this looked like good news for cross-view models. But an exploratory check of the scores changed the picture completely ({tab:v1sens}). Inside defective parts, views that show the defect did not score higher than views without it: the within-part AUROC of the predictors was 0.42 to 0.44, which is below chance. Their reasonable image AUROC came from something else. Defective parts scored higher in every view, even in views where no defect is visible, and between 79% and 89% of the predictors' highest-scoring patches were on the black background. The predictors could not see the defect in the view they were judging, so a lack of suppression meant almost nothing.

!table Exploratory sensitivity check on M2AD Tube, protocol v1 (seed 0). The second column is the key one: below 0.5 means defect views are not ranked above defect-free views of the same part. | v1sens
| Method | AUROC, defect vs defect-free views within defective parts | AUROC, defect-free views of defective parts vs normal parts | Top-10 patches include the defect |
|---|---|---|---|
| kNN memory bank | 0.740 | 0.771 | 86% of defect images |
| No-source predictor | 0.423 | 0.873 | 29% |
| Unrestricted | 0.438 | 0.889 | 29% |
| Prototype | 0.427 | 0.765 | 24% |

The source controls in {fig:v1source} confirmed that the models do use the source. A clean source from another normal part lowered the unrestricted model's image AUROC from 0.757 to 0.622, and an unrelated MVTec AD image lowered it to 0.596. So the models react strongly to which part the source shows. They just could not see small defects in the target.

!fig results/20261113T125549Z_analyze_e51630/fig_auroc_by_source.png | M2AD Tube protocol v1: image AUROC of each model under different source conditions (own neighbour views at -30 and +30 degrees, another part, an unrelated image, no source), with 95% part-bootstrap intervals. Saved by run 20261113T125549Z_analyze_e51630. | 13 | v1source

### 4.1.2 Protocol v2: the validity gate fails

Protocol v2 cropped the object, used object patches only in the loss and the score, and added the validity gate. {tab:v2gate} shows the result. The kNN baseline passed with a clear margin, which shows that the crop itself worked. All three predictors failed. Their within-part AUROC stayed around 0.48 to 0.53, so even with three times more pixels per defect, they could not rank defect views above defect-free views of the same part.

!table Validity gate on M2AD Tube, protocol v2 (30 defective parts with mixed views, seed 0). | v2gate
| Method | Gate statistic [95% CI] | Result | Within-part AUROC | Image AUROC [95% CI] |
|---|---|---|---|---|
| kNN memory bank | +0.055 [+0.036, +0.075] | PASS | 0.843 | 0.868 [0.820, 0.910] |
| No-source predictor | -0.012 [-0.042, +0.019] | FAIL | 0.523 | 0.712 [0.651, 0.761] |
| Unrestricted cross-view | -0.009 [-0.048, +0.030] | FAIL | 0.531 | 0.730 [0.666, 0.784] |
| Normal-prototype | -0.014 [-0.038, +0.009] | FAIL | 0.484 | 0.702 [0.641, 0.754] |

Following the stopping rule written before the run, no more seeds were trained, the predictors were not tuned on the test parts, and their swap tables were marked as not valid evidence. The patch maps of the predictors did localise defects to some degree (object pixel AUROC 0.83 to 0.85), so the failure was at the level of the image score and the population shift, not complete blindness. A cross-specimen swap (E3) also turned out to be confounded. The score shift was the same whether the part's own source was defective or clean (unrestricted +0.082 against +0.083 on defective targets), so it measured a difference between groups of parts and not the effect of the source defect. E3 was dropped as a contamination test.

The main lesson of the M2AD pilot is methodological: an instrument must be checked before it is used. The project therefore moved to Real-IAD, which offers many more parts and simultaneous views.

## 4.2 Real-IAD Audiojack: the First Valid Test

On Real-IAD audiojack every method passed the validity gate ({tab:r1}). Both cross-view predictors also passed in seeds 1 and 2. This made it the first valid test of the thesis question on physical defects with a cross-view model.

!table Real-IAD audiojack, 256 px, DINOv2 ViT-B/14, protocol R1 (seed 0; image AUROC uses the mean of the four own sources). | r1
| Method | Gate [95% CI] | Image AUROC | Pixel AUROC | AUPRO 0.3 |
|---|---|---|---|---|
| kNN memory bank | +0.090 [+0.081, +0.098] PASS | 0.868 | 0.971 | 0.902 |
| No-source predictor | +0.046 [+0.039, +0.052] PASS | 0.790 | 0.950 | 0.824 |
| Unrestricted cross-view | +0.050 [+0.042, +0.056] PASS | 0.773 | 0.957 | 0.841 |
| Normal-prototype (proposed) | +0.042 [+0.036, +0.049] PASS | 0.755 | 0.940 | 0.802 |

{tab:r1e1} gives the camera-swap effect averaged over the three seeds. On defective targets (107 ids, 504 targets) the effect was +0.0001 for both models, and on defect-free targets in defective sets (135 ids, 1,221 targets) it was 0.0000. Every interval stayed inside ±0.0005. To put this in scale, a real defect in the target raises the score by about 0.04 to 0.05 (the target-defect effect), the mean score of normal images is about 0.56, and the clean camera-swap noise proxy is about 0.003. A defective source moved the target score by less than one hundredth of what the target's own defect does. {fig:r1swap} shows the distribution of per-id effects next to the noise proxy.

!table Camera-swap (E1) effect on audiojack, averaged over seeds 0 to 2, with the noise proxy and the effect of an other-set source for comparison. | r1e1
| Model | Defective target (negative = suppression) | Defect-free target (positive = false alarm) | Noise proxy | Other-set minus own source |
|---|---|---|---|---|
| Unrestricted | +0.0001 [-0.0002, +0.0005] | -0.0000 [-0.0004, +0.0004] | 0.0033 | 0.0139 |
| Prototype | +0.0001 [-0.0002, +0.0004] | -0.0000 [-0.0002, +0.0002] | 0.0030 | 0.0071 |

!fig results/20261114T202516Z_riad-analyze_14f6c9/fig_swap_effects.png | Real-IAD audiojack (protocol R1): per-id camera-swap effects (small dots) with mean and 95% id-bootstrap interval (large dot and bar) for each model and stratum, and the clean camera-swap noise proxy (grey lines). Left: physical camera swap E1. Right: synthetic source E4. Saved by run 20261114T202516Z_riad-analyze_14f6c9. | 16 | r1swap

Two seed-0 intervals excluded zero, but they did not replicate in seeds 1 and 2, and they pointed against contamination. The normalised DSS and FAS ratios agreed, with medians of about 0.000, and the clean-source denominators were never below 0.34, so the ratios were stable. The synthetic source E4 gave effects of +0.0002 to +0.0003, about a tenth of the noise proxy.

The exploratory last column of {tab:r1e1} is interesting. When the source came from a different capture set instead of the same one, the score moved by 2 to 4 times the noise proxy. The models therefore do react to which part the source shows, but not to whether the source shows a defect. The own capture set also gave the lowest image AUROC of all source conditions, which suggests that the source mainly carries part identity, not local detail.

The same protocol with frozen I-JEPA ViT-H features (R1-IJ) gave the same picture. All methods passed the gate, and there was no suppression. The prototype model's interval on defective targets excluded zero, +0.0020 [+0.0009, +0.0032], but in the opposite direction: the defective source slightly raised the defective target's score. This is about one sixth of the I-JEPA noise proxy (0.012 to 0.016). The unrestricted model showed a possible small false-alarm shift, +0.0018 [-0.0000, +0.0035], which we label exploratory. I-JEPA was weaker on every standard metric, for example kNN image AUROC 0.835 against 0.868 for DINOv2.

## 4.3 More Categories and a Higher Resolution

Protocol R2 repeated the test on wooden_beads, porcelain_doll, switch and mint, and on audiojack at 512 px. {fig:gate} shows the validity gate for every dataset at seed 0. All four methods passed everywhere, and the cross-view predictors also passed in seeds 1 and 2. The kNN bank had the largest gate statistic in most datasets, which matches its better detection performance.

!fig docs/report/final/figures/fig_gate.png | Validity gate statistic with 95% id-bootstrap intervals for each Real-IAD dataset and method (seed 0). Every interval is above zero, so every model passes. Data: results/20261115T223822Z_riad-summary_fdc319/gate_by_dataset.csv. | 15 | gate

{tab:r2} summarises the main numbers per category. The largest effect in each row is small, between -1.1% and +0.73% of the target-defect effect for DINOv2.

!table Real-IAD with DINOv2 (protocols R1 and R2). The largest effect is the seed-averaged E1 effect with the largest size among the four estimates of that row (two models, two strata). | r2
| Category | Ids (defective / defect-free targets) | Gate (unrestricted / prototype) | Largest effect (% of TDE) | Image AUROC (kNN / unrestricted / prototype) |
|---|---|---|---|---|
| audiojack 256 px | 107 / 135 | +0.050 / +0.042 PASS | +0.28% | 0.868 / 0.773 / 0.755 |
| audiojack 512 px | 107 / 135 | +0.045 / +0.034 PASS | +0.73% | 0.869 / 0.780 / 0.758 |
| wooden_beads | 141 / 185 | +0.033 / +0.035 PASS | -1.1% (unrestricted, suppression) | 0.923 / 0.802 / 0.793 |
| porcelain_doll | 152 / 181 | +0.050 / +0.042 PASS | -0.28% | 0.874 / 0.839 / 0.825 |
| switch | 168 / 103 | +0.082 / +0.068 PASS | +0.12% | 0.915 / 0.750 / 0.719 |
| mint | 233 / 334 | +0.024 / +0.019 PASS | -0.67% | 0.799 / 0.749 / 0.727 |

{fig:e1all} shows all 28 seed-averaged effects as a percentage of the target-defect effect, next to their noise proxies. These 28 effects come from seven datasets (five categories at 256 px, audiojack at 512 px and audiojack with I-JEPA), two models and two strata. All 28 lie between -1.1% and +3.7% of the target-defect effect, and every one is smaller than its own noise proxy. With DINOv2, the intervals rule out suppression larger than 2.2% and false alarms larger than 1.9% of the defect signal. When the I-JEPA rows are included, these limits become 2.4% and 5.7%. Five of the 28 intervals exclude zero, but only one of them points toward suppression (wooden_beads, unrestricted, -1.1%), and its noise proxy is much larger, at 16.8% of the target-defect effect.

!fig results/20261115T223822Z_riad-summary_fdc319/fig_e1_pct_of_target_defect.png | Every real-data camera-swap effect as a percentage of the target-defect effect (dots with 95% intervals) next to its clean camera-swap noise proxy (grey bars). Left: defective targets, where negative values would mean suppression. Right: defect-free targets, where positive values would mean a false alarm. Saved by run 20261115T223822Z_riad-summary_fdc319. | 16 | e1all

The standard metrics in {fig:auroc} tell the same story in every category. The single-view kNN memory bank was the best detector everywhere, with image AUROC between 0.80 and 0.92. The cross-view predictors were not better than the no-source predictor, and the prototype restriction cost between 0.01 and 0.03 image AUROC against the unrestricted model. Using a source did not help detection in this setting.

!fig docs/report/final/figures/fig_auroc.png | Image AUROC of the kNN memory bank and the two cross-view predictors on each Real-IAD dataset (DINOv2, seed 0, own-source mean; values from the project status record). | 15 | auroc

## 4.4 Why Was There No Contamination?

A defect can only leak from the source if the model actually uses the fine local details of the source. Several pieces of evidence suggest that our cross-view predictors mostly did not. First, other-set sources moved the scores 2 to 4 times more than the noise proxy, but defective sources from the same set did not move them at all, so the source information that the models use is about which part it is, not about small local changes. Second, in the later P1 test the cross-view masked predictor gave almost the same AUROC with four sources as with none: the difference was never larger than 0.0004 AUROC in any category, and its contamination effect was at most 0.14% of the target-defect effect. Third, the cameras of Real-IAD look at the part from different sides. A patch in C1 does not line up with a patch in C3, and a small scratch has no clear place to be copied to.

Put together, the results suggest a simple explanation. Source contamination needs a model that copies aligned local detail from the source. Frozen-feature predictors trained on real camera pairs learn a part-level summary of the source instead, so the defect in the source has no path into the prediction. The synthetic tests in the next two sections were designed to check this explanation by creating aligned, copyable sources on purpose.

## 4.5 SYNTHETIC Stress Test S1

In S1 the source was a slightly transformed copy of the target, and the synthetic defect appeared at the matching place in both images. The predictors were retrained on such pairs. {fig:s1} shows the result. Both stress-trained models could see the synthetic defect clearly (target-defect effect about 0.09 to 0.11). The suppression, however, stayed tiny. The unrestricted model hid only 0.3% of the defect signal, about one tenth of the noise proxy. The registered hypothesis H1 was technically met, because the prototype model's suppression ratio was lower by 0.28 percentage points [-0.37, -0.19]. But the leak that was removed was too small to matter. S1 therefore did not show that the method resists a strong leak, because no strong leak happened.

!fig results/20261115T223709Z_s1-analyze_ab21d0/fig_s1.png | SYNTHETIC. S1 high-overlap stress test on audiojack (DINOv2, seeds averaged): target-defect effect (left), absolute suppression (middle) and suppression ratio (right) for the stress-trained models, the R1 camera-trained models and the no-source reference, with 95% id-bootstrap intervals. Saved by run 20261115T223709Z_s1-analyze_ab21d0. | 16 | s1

## 4.6 SYNTHETIC Predictor Built to Leak (B1) and Its Control (B1.4)

B1 added the copy path of {fig:copypath} to the unrestricted model. All results in this section are SYNTHETIC (audiojack, DINOv2, 313 ids, 2,519 targets, three seeds) and are shown in {fig:b1}.

!fig results/20261117T101719Z_figures_b6b0f5/fig6_b1_leak.png | SYNTHETIC. Left: share of the synthetic defect signal hidden by a defective source (suppression ratio) for each predictor, with the 10% instrument threshold (dashed). Right: the defect signal itself (target-defect effect), which shows the cost of each design. Orange marks unrestricted outputs and blue marks prototype outputs; S-arms are the S1 models, L-arms are B1 and Q-unrestricted is the B1.4 control. Saved by run 20261117T101719Z_figures_b6b0f5. | 16 | b1

With the copy path, the unrestricted model hid 19.1% [18.2, 19.9] of the defect signal. This passed the instrument check, which needed more than 10%. The prototype model, which cannot contain a copy path, hid only 1.06% [0.90, 1.23]. The paired difference was -0.180 [-0.188, -0.172], a reduction of 94%, so the registered hypothesis H1-B was supported.

The two models, however, differed in two ways: the output restriction and the copy path. The control arm B1.4 removed only the copy path from the unrestricted model. It hid 5.1% [4.8, 5.5] of the defect signal, which is below the 10% threshold. By the registered rule the instrument check of the control failed, and the matched comparison H1-B2, which would test whether the restriction itself stops a material leak, could not be run. {tab:b1} breaks the leak down by source path. Most of the original leak came from the copy path itself: 13.9 [13.3, 14.6] of the 18.0 percentage points between the two B1 models.

!table SYNTHETIC suppression ratio (share of the defect signal hidden by a defective source) by source path and output type. | b1
| Source paths | Unrestricted output | Prototype output |
|---|---|---|
| cross-attention only (S1) | 0.30% | 0.02% |
| plus the position-matched query term (B1.4 and B1 prototype) | 5.1% | 1.06% |
| plus the copy path (B1) | 19.1% | not possible |

With matched source paths, the prototype output still lowered the small leak from 5.1% to 1.1% (-4.1 points [-4.4, -3.8]), but this leak was below the material threshold to begin with. The restriction also has a cost. Against the matched control, the prototype model's defect signal was 14% smaller (0.0950 against 0.1103), and its image AUROC on physical defects with no source was 0.785 against 0.792. In an exploratory analysis it also gave up about half of the useful help from the source (0.0053 against 0.0101), which is about the same size as the leak it removes. Finally, with real other-camera sources neither B1 model leaked: the suppression stratum gave +0.6% (unrestricted) and -2.3% (prototype) of the target-defect effect, and both intervals included zero. This supports the explanation of Section 4.4, that a leak needs aligned overlap, which real camera pairs do not provide.

The claim that B1 supports is therefore limited. A predictor restricted to normal prototypes cannot contain a copy path, and it leaks far less than an unrestricted predictor that has one. What B1 does not show is that the restriction is needed by models without a copy path. No tested configuration, real or synthetic, showed a material leak that the prototype output stops and that a predictor without a copy path does not already avoid.

## 4.7 The JEPA Track

{tab:jepa} summarises the five registered JEPA tests. None of them supported the hypothesis that a JEPA approach beats frozen DINOv2 kNN under the rules written before each test.

!table The JEPA track. All differences are in image AUROC with paired 95% id-level bootstrap intervals. | jepa
| Test | Question | Registered rule | Result |
|---|---|---|---|
| J1 | Does adapting DINOv2 with a JEPA objective beat frozen DINOv2 (audiojack, 0.868)? | interval above 0 and above the invariance control | No: 0.773 within-view, 0.304 cross-view |
| J2 | Does frozen I-JEPA ViT-H beat frozen DINOv2-B with a validation-selected layer (5 categories)? | above 0 in at least 3 of 5, below 0 in none | No: 0 of 5 above, 3 below |
| J2c | Does the black-background pattern from J2 hold on 16 untouched categories, also against DINOv2-L? | mean interval above 0 and sign test p < 0.05, both references | No: -0.006 [-0.032, +0.023]; 4 of 12 positive |
| J3 | Does the brief invariance win (+0.022) repeat on untouched categories? | mean interval above 0 and sign test p < 0.05 | No: -0.026 [-0.050, -0.008]; 0 of 6 positive; stopped early |
| P1 | Does a JEPA-style masked predictor on frozen DINOv2, alone or fused with kNN, beat DINOv2 kNN? | above 0 in at least 3 of 5, below 0 in none | No: fusion mean -0.002; predictor alone worse in 4 of 5 |

### 4.7.1 J1: adaptation made the features worse

Every adaptation arm made the kNN detector worse ({fig:j1}). Image AUROC fell from 0.868 for frozen DINOv2 to 0.773 for within-view JEPA (-0.095 [-0.111, -0.080]), 0.678 for the invariance control and 0.304 for cross-view JEPA. The last value is below chance, which means the scores were mostly reversed: normal images scored higher than defective ones.

!fig results/20261117T101719Z_figures_b6b0f5/fig1_j1_adaptation.png | J1 on audiojack: image AUROC change against frozen DINOv2 kNN (0.868) for each adaptation arm. Filled dots are the registered arms; open grey dots are exploratory diagnosis variants, including the brief invariance run. Saved by run 20261117T101719Z_figures_b6b0f5. | 14 | j1

### 4.7.2 M1: local defect contrast collapses

M1 measured why ({fig:m1}). The defect-patch contrast, which says how many standard deviations defect patches stand out from the other object patches, fell from 4.97 for frozen DINOv2 to 3.51 for the invariance control, 1.78 for JEPA and 0.47 for cross-view JEPA. Training on a small set of normal images made the features smoother and washed out the small local differences that make a defect visible. Our first idea was that cross-view training makes the features ignore the viewpoint. The measurements did not support this explanation: the cross-view retrieval measure stayed about the same for the cross-view arm, so the drop in local contrast, not view invariance, is the clearer change. The general risk of collapse when adapting pretrained features is known from PANDA [@panda] and the Mean-Shifted Contrastive loss work [@msc], so this part of the result confirms prior work rather than being new.

!fig results/20261117T101719Z_figures_b6b0f5/fig2_m1_mechanism.png | M1 on audiojack: defect-patch contrast C and within-image homogeneity H for frozen DINOv2 (F0) and the three adapted encoders, with 95% id-bootstrap intervals. Saved by run 20261117T101719Z_figures_b6b0f5. | 14 | m1

Four exploratory diagnosis variants followed. Removing the VIC regulariser made things worse (0.595 and 0.629), and a short JEPA run was still poor (0.683). But the invariance control trained for only 10% of the steps scored 0.891, which is +0.022 [+0.011, +0.033] above frozen DINOv2. This looked promising, but it was one of four variants, found after looking at the results, on the same category used for development. It was therefore treated as a hypothesis and tested in J3.

### 4.7.3 J2 and J2c: frozen I-JEPA is not better

In J2, with the layer chosen on validation data for both encoders, I-JEPA was not better than DINOv2 in any of the five categories and was worse in three. Looking at the details, we noticed that I-JEPA at two thirds depth seemed to win on black-background categories. Because this pattern came from the test results, J2c tested it on 16 untouched categories with DINOv2-L as a size control ({fig:j2c}). The pattern did not hold. On the 12 black-background categories the mean difference was -0.006 [-0.032, +0.023] against DINOv2-B and -0.009 [-0.034, +0.018] against DINOv2-L, with only 4 of 12 categories positive. At the last layer I-JEPA lost in 15 of 16 categories. One category, toy_brick, showed a large I-JEPA advantage of +0.114, but one category is not a pattern. The J2 to J2c sequence is a clear example of an exploratory subgroup finding that failed its registered confirmation.

!fig results/20261117T101719Z_figures_b6b0f5/fig3_j2c_ijepa_vs_dinov2.png | J2c on 16 untouched Real-IAD categories: I-JEPA ViT-H minus DINOv2 image AUROC per category, with 95% intervals, at two thirds depth (d67) and at the last layer. Saved by run 20261117T101719Z_figures_b6b0f5. | 16 | j2c

### 4.7.4 J3: the early win did not replicate

J3 applied the brief invariance recipe unchanged to the untouched categories ({fig:j3}). It did not replicate. Over six categories the mean change was -0.026 [-0.050, -0.008]. None of the six was positive, and four were clearly negative: end_cap -0.081, fire_hood -0.034, eraser -0.021 and mounts -0.009. After five categories the registered sign test could no longer reach p < 0.05 even if all remaining categories were positive, so the run was stopped early for futility, as allowed by the protocol. The +0.022 on audiojack was a false positive. Without the rule written in advance, it would have been easy to report it as the JEPA success that the project was hoping for.

!fig results/20261117T101719Z_figures_b6b0f5/fig4_j3_inv_short.png | J3: image AUROC change after brief invariance adaptation for each untouched category, with 95% intervals. The run was stopped after six categories because the registered test could no longer succeed. Saved by run 20261117T101719Z_figures_b6b0f5. | 14 | j3

### 4.7.5 P1: the advisor's idea on frozen features

P1 kept DINOv2 frozen and trained the masked predictor on its block-8 features ({fig:p1}). The fused score (kNN plus within-view predictor) was better than kNN only in mint and worse in porcelain_doll, with a mean change of -0.002. The within-view predictor alone was worse than kNN in four of five categories, with a mean of -0.086. It was not better than the better DINOv2 layer in any category. The cross-view version ignored its sources, as described in Section 4.4. The advisor's suggested design was therefore tested directly and fairly, and it did not beat DINOv2 kNN. Its architecture is also not new: masked feature prediction on frozen features [@mmr] and cross-view-guided reconstruction [@immoe] already exist in the literature. The optional extra seeds for P1 were later closed without running (decision D042), because they were very unlikely to change the verdict.

!fig results/20261117T101719Z_figures_b6b0f5/fig5_p1.png | P1 on five Real-IAD categories: paired image AUROC differences with 95% intervals for the fused kNN+WV score and WV alone against kNN, XV against WV, and XV with four sources against XV with none. Saved by run 20261117T101719Z_figures_b6b0f5. | 16 | p1

## 4.8 Answers to the Research Questions

{tab:rq} connects the results to the five research questions of the proposal.

!table Research questions and the evidence from this project. | rq
| Question | Answer | Main evidence |
|---|---|---|
| RQ1: does a defective source suppress a defective target? | Not in any measurable way with valid frozen-feature predictors on real defects | 28 of 28 effects within -1.1% to +3.7% of TDE, all below noise; suppression above 2.2% ruled out (DINOv2) |
| RQ2: does a defective source raise a clean target's score? | Not in any measurable way | false alarms above 1.9% of TDE ruled out (DINOv2); I-JEPA one possible small shift, exploratory |
| RQ3: does the prototype restriction reduce harmful influence without losing useful information? | Not shown to be needed; it has a cost | SYNTHETIC: 1.06% against 19.1% with a copy path, but 5.1% without it; 14% less defect signal, about half the source gain lost |
| RQ4: how do view and lighting change this? | Only partly tested | M2AD has lighting but its predictors failed the gate; Real-IAD has no lighting data; camera views do not align patch by patch |
| RQ5: does the source help at all? | No, in this setting | kNN best everywhere (0.80 to 0.92); cross-view predictors no better than no source |

These answers apply to the setting that was tested: frozen-encoder feature predictors, five Real-IAD categories, and the camera swap as a quasi-experiment. They are not a proof that source contamination can never happen. Larger end-to-end multi-view models, which may learn to copy local detail when views overlap, could behave differently. The swap test developed here is ready to check them.

## 4.9 Fulfilment of the Objectives

The first objective, a reproducible source-swap measurement, was met. The pipeline runs from notebooks, every stage is recorded, and all reported numbers can be regenerated from the saved per-target predictions with the analysis notebooks. The second objective, the data audit, was met, and it changed the project: the audit showed that the exact experiment of the proposal is not possible on public data, and it led to the id-disjoint split and the camera-swap design. The third objective, an answer to the contamination question on physical defects, was met for the tested setting, with tight intervals and a validity gate that makes the null result informative. The fourth objective was met as a test but not as a success. The proposed defence and the JEPA alternatives were tested fairly and the answers were negative or limited, and we report them as such.

The code is kept in the project's git repository, which is not public at the time of writing. {tab:repo} gives an overview of its organisation.

!table Organisation of the project repository. | repo
| Folder or file | Content |
|---|---|
| notebooks/ | all experiment code; one executed notebook per category, protocol or summary |
| runs/<run id>/ | per-stage configuration, git state, environment, logs, metrics, predictions and kept checkpoints |
| results/<run id>/ | analysis tables, per-pair effects and figures |
| docs/PROTOCOL.md | every protocol, written before its test |
| docs/DECISION_LOG.md | decisions D001 to D042 in order |
| docs/LEDGER.md | every run (416), generated from runs/ |
| docs/DATA_AUDIT.md and docs/LITERATURE_LOG.md | dataset audit and the literature and source log |
| docs/report/final/ | sources, figure script and build script of this report |
