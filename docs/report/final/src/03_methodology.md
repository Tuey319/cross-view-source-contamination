# Chapter 3 | Methodology

This chapter explains how the experiments were designed and implemented. It starts with the overall research design and the registered protocols (3.1), then describes the data audit (3.2), preprocessing and feature extraction (3.3), the four detectors (3.4), the source-swap test (3.5), the validity gate (3.6) and the statistics (3.7). Sections 3.8 and 3.9 describe the synthetic stress tests and the JEPA track. Section 3.10 covers implementation and record keeping, and 3.11 explains how the pipeline was tested.

## 3.1 Research Design and Registered Protocols

The project follows one fixed pipeline for every experiment, shown in {fig:pipeline}. Images are cropped around the object, passed through a frozen encoder, and turned into a grid of patch features. The detectors are trained on normal parts only. Then every test target is scored under many sources, the validity gate is checked, and only for models that pass the gate the paired source-swap analysis is run. The last step computes intervals with the id-level bootstrap, compares effects with the noise proxy, and applies the decision rule that was written before the run.

!fig docs/report/final/figures/fig_pipeline.png | The common experimental pipeline. Swap results are only interpreted for models that pass the validity gate, and every choice in the chain is fixed in a protocol before any score of that test exists. | 16 | pipeline

Each test was registered in a protocol file before its outputs existed. A protocol states the data and split, the methods, the evaluation, the primary endpoint, the decision rule, and the known limits. If a later change was needed, it was added as a dated addendum and the reason was logged, but an existing rule was never changed after seeing its result. {tab:protocols} lists the protocols in the order they were registered.

!table Registered protocols. All dates are in November 2026, and each protocol was written before any output of its test existed. | protocols
| Protocol | Registered | Question |
|---|---|---|
| Pilot (v1) | 13 Nov | Source swap on M2AD Tube with full-frame features (E1 to E4) |
| v2 | 14 Nov | Same, with object crop, object-only loss and score, and a validity gate |
| R1 | 15 Nov | Real-IAD audiojack camera swap, id-disjoint split |
| R1-IJ | 15 Nov | R1 repeated with frozen I-JEPA ViT-H features |
| R2 | 15 Nov | Four more Real-IAD categories and the 512 px release |
| S1 | 15 Nov | SYNTHETIC high-overlap stress test of the prototype method |
| J1 | 16 Nov | JEPA-style adaptation of DINOv2 against frozen DINOv2 |
| J2 | 16 Nov | Frozen I-JEPA against frozen DINOv2 with a validation-selected layer |
| M1 | 16 Nov | Why adaptation hurts (feature mechanism measurements) |
| J2c | 16 Nov | Confirmation of the J2 background pattern on 16 untouched categories |
| P1 | 16 Nov | JEPA-style masked latent predictor on frozen features |
| J3 | 17 Nov | Confirmation of the brief invariance win on untouched categories |
| B1 | 17 Nov | SYNTHETIC predictor with a copy path, does the restriction remove a real leak |
| B1.4 | 17 Nov | Control arm: the same predictor without the copy path |

Every decision, including changes of plan and corrections of mistakes, was written in a chronological decision log (D001 to D042). This log was very useful in the practice. When a result was surprising, it was possible to look back and see exactly what had been decided before and why.

## 3.2 Data Audit

The proposal assumed that public datasets could support the exact source-swap experiment. That assumption needed to be checked, because the exact experiment needs special properties: the same physical part photographed clean and then defective, and repeated photos of the same part for a noise floor. We audited both datasets from their metadata and files before designing the tests.

### 3.2.1 M2AD

M2AD [@m2ad] has 10 categories. Each part is photographed from 12 angles, one every 30 degrees, and under 10 lighting settings, so every part has 120 images. The released metadata contains 998 parts and 119,760 images, while the paper reports 999 and 119,880, a difference of one part that we could not explain. Labels are given per view, and for each defective image there is a flag that says if the defect is detectable in that view and lighting.

The audit found two limits. First, the normal and defective folders contain different physical objects, so no part was photographed before and after it got a defect. Second, there is exactly one photo for each combination of part, angle and lighting, so there are no repeated captures. The exact swap and a true re-capture noise floor are both impossible on M2AD. We still used its Tube category for the first pilot, because Tube has the most images where the defect is not detectable (774) and 30 of its 50 defective parts have a mix of views with and without a visible defect. The official split gives 30 normal training parts, of which 6 were held out for validation, and a test set of 20 normal and 50 defective parts.

### 3.2.2 Real-IAD

Real-IAD [@realiad] has 30 categories and 151,050 images. Its basic unit is the capture set: five photos of one part taken by cameras C1 to C5 at the same moment. {fig:capturesets} shows one normal and one defective capture set of the audiojack category. Labels and masks are given per view, so all five visibility cases appear naturally, and there are many more parts than in M2AD. Real-IAD has no lighting changes, so lighting questions cannot be studied on it.

!fig docs/report/final/figures/fig_capture_sets.png | Two Real-IAD audiojack capture sets from the 256 px release. Top: a normal set. Bottom: a defective set where the dataset's mask (orange outline) shows the defect in C1, C3 and C5 only. The five photos of a set are taken at the same moment from different directions. Images from Real-IAD [@realiad], CC BY-NC-SA 4.0. | 15.5 | capturesets

One property of Real-IAD needed a closer look. The same numeric id appears in the normal training folder and again in several defect folders, recorded on different days. If one id meant one physical part, Real-IAD would contain exactly the before-and-after photos that the proposal needs. We tested this with an image retrieval check. For each defect-free view from a defective session, we searched for the most similar image among the normal photos of all 493 ids taken by the same camera. If the id meant the same object, the photo with the same id should usually be ranked first. It was ranked first in only 0.7% of 1,226 searches, against 0.2% for random guessing, and its median rank was 337 out of 493. We therefore found no evidence that an id denotes the same physical part. The test has limits, because the images are small, the parts are mass-produced and there is no positive control with known identity, so the honest reading is "not supported" rather than "refuted". We treated ids as unproven identities.

This led to two design choices. All bootstraps resample numeric ids as clusters, which is the safest unit when the true identity is unknown. The training and test sets were also made **id-disjoint**: official training capture sets whose id also appears in the test set were removed from training. For audiojack this removed 58 of 247 training ids and kept 189. Ten percent of the kept ids were held out for predictor validation. I also emailed the dataset authors on 15 November 2026 to ask what the id means, but no answer had arrived when this report was written.

### 3.2.3 What the data can support

{tab:datasupport} summarises the audit. The most important line is the fifth one. Because neither dataset has the same part photographed clean and then defective, the proposal's exact experiment could not be run. The camera swap inside a Real-IAD capture set, described in Section 3.5, was chosen as the best available quasi-experiment.

!table What the two datasets can and cannot support for this project. | datasupport
| Requirement | M2AD | Real-IAD |
|---|---|---|
| Several views of the same part | yes (12 angles) | yes (5 cameras, same moment) |
| Defect labels and masks per view | yes | yes |
| All five visibility cases from real photos | yes (9 of 10 categories) | yes |
| Lighting changes | yes (10 settings) | no |
| Same part photographed clean, then defective | no | not established (retrieval check negative) |
| Repeated photos of the same part (noise floor) | no | not established |
| Cross-view predictors pass the validity gate (our tests) | no (Tube) | yes (all 5 categories) |

### 3.2.4 Category selection for the multi-category test

After the audiojack pilot, four more categories were chosen for protocol R2 using metadata only, before any feature or score existed. Categories were ranked by how many ids have at least one defective capture set with both a defect view and a defect-free view, because only those sets give swap contrasts. The top four that passed an object-mask check were taken. The check measured how much of the image border was marked as object and also included a visual check of the masks ({fig:bgaudit}). Mint, wooden_beads and porcelain_doll passed. Plastic_plug was excluded because a grey table surface is visible in the side views, and toothbrush was excluded because its black bristles on a black background fall outside the mask, so bristle defects would be ignored by an object-only score. Switch, ranked sixth, was included in their place. The audiojack 512 px release was added as a resolution check.

!fig docs/report/final/figures/fig_bg_audit.png | Background audit contact sheets (saved by the audit run): the five camera views of one image per category (top half of each strip) and the object mask from the background rule (bottom half). Toothbrush was excluded because the bristles drop out of the mask. | 14 | bgaudit

## 3.3 Preprocessing and Feature Extraction

The first M2AD pilot used the full camera frame, resized to 448 pixels. The objects are small in the frame, and later analysis showed that most of the highest-scoring patches were on the black background. From protocol v2 onwards every image was therefore cropped around the object. {fig:crop} shows the steps on a Real-IAD image. The object is found with a fixed brightness rule that depends on the background: on white backgrounds the object is the pixels with grey level below 200, and on black backgrounds it is the pixels where the brightest colour channel is above 60. A square box is fitted around the object, enlarged by 15%, padded with the background colour where it leaves the frame, and resized to 448 by 448 pixels. The same box is applied to the ground-truth mask and to any synthetic defect, so all of them stay aligned.

!fig docs/report/final/figures/fig_crop_pipeline.png | Object crop on a Real-IAD audiojack view: raw image, object mask from the brightness rule with the fitted square box (blue), the 448 px crop, and the same box applied to the defect mask (orange). | 16 | crop

The crop was then normalised with the encoder's own mean and standard deviation and passed through the frozen encoder. For DINOv2 ViT-B/14 we used the last layer's patch tokens, giving a 32 by 32 by 768 grid per image. Features were stored as float16 memory-mapped arrays, one cache folder per category, release and encoder. A patch counts as an **object patch** if more than half of its area is inside the object mask. Only object patches are used in the training loss and in the image score, so background patches can never decide the result. The image score of every detector is the mean of the top 1% of object-patch scores, with at least three patches.

## 3.4 Detectors and Training

{fig:detectors} shows the four detectors side by side. They were chosen so that each one answers a specific question. The kNN memory bank tells us how well a strong single-view method does. The no-source predictor shows how well prediction works without any source. The unrestricted cross-view predictor is the normal way to use a source, and the normal-prototype predictor is the proposed defence. The three predictors share the same architecture and training data, so differences between them come from the source and the output restriction only.

!fig docs/report/final/figures/fig_detectors.png | The four detectors. The kNN bank compares each target patch with stored normal patches. The three predictors share a 4-layer transformer decoder; the cross-view versions also attend to the source features, and the proposed version can only output a softmax mix of 2,048 normal prototypes. | 16.5 | detectors

The predictors are transformer decoders with 4 layers, width 384 and 6 attention heads. The query for each target patch is the sum of a learned position embedding and a camera embedding. For the cross-view predictors the queries attend to the source view's tokens through cross-attention, and the source tokens get their own position and camera embeddings. The unrestricted predictor ends in a linear head that maps to a 768-dimensional feature. The prototype predictor ends in a head that gives 2,048 logits, and its output is the softmax-weighted mix of the k-means prototypes in {eq:proto}, with temperature 1.0. In the very first M2AD pilot the temperature was 0.1, but that model collapsed and reached a much worse validation loss, so the temperature 1.0 was used from protocol v2 onward.

Training uses normal capture sets only. For a target camera c, the source is one of the other four cameras of the same normal capture set, chosen at random. With probability 0.1 the source is replaced by a null token, so each cross-view model also learns a no-source mode that can be used as a control at test time. The loss is the mean cosine distance between predicted and real features over the target's object patches. The model with the lowest validation loss on the held-out ids is kept. {tab:hyper} lists the main settings, which are the same for all categories and both encoders.

!table Main training settings of the three predictors (protocols R1, R2 and S1). | hyper
| Setting | Value |
|---|---|
| Architecture | transformer decoder, 4 layers, width 384, 6 heads |
| Output | linear head (unrestricted, no-source) or softmax over 2,048 k-means prototypes, temperature 1.0 |
| Training data | normal capture sets of the id-disjoint training split; 10% of ids held out for validation |
| Source during training | one of the other 4 cameras of the same set; replaced by a null token with probability 0.1 |
| Loss | 1 - cosine similarity on target object patches |
| Optimiser | AdamW, learning rate 3e-4, batch 24, 120 epochs |
| Checkpoint | best validation loss |
| Seeds | 0 for all methods; 1 and 2 for cross-view predictors that pass the gate |
| kNN bank | random 10% of normal training patch tokens |
| Image score | mean of the top 1% of object-patch scores |

At test time every target is scored under several kinds of source. The **own** sources are the four other cameras of the same capture set, and the standard score of a cross-view model is their mean. The **none** source is the null token. The **xset** sources come from the same camera in three random normal test capture sets, the **unrel** sources are two images from MVTec AD [@mvtec], and the **synth** sources are clean views of the same set with a synthetic defect pasted in. This gives a full matrix of target and source scores, which is the raw material for all later analysis.

## 3.5 The Source-Swap Test

### 3.5.1 The camera swap on Real-IAD (E1)

{fig:swapdesign} shows the logic of the main test. For a target view inside a defective capture set, the clean sources are the other cameras of the same set that do not show the defect, and the defective sources are those that do. The target, the part and the moment are the same for both groups. Only the source changes.

!fig docs/report/final/figures/fig_swap_design.png | The paired source-swap test. The same model scores the same target with a clean and with a defective source; the camera-pair adjusted difference is the contamination effect, and it is compared with a clean camera-swap noise proxy. | 15.5 | swapdesign

There is one complication. Some camera pairs give higher scores than others in general, simply because the views are more or less similar. If C3 happened to be a "hard" source for C1, a defect in C3 could look like an effect when it is only a camera effect. To remove this, we first compute the mean score m(c, c') for each target camera c and source camera c' on normal test capture sets, and subtract it from every score ({eq:adj}). This is the **camera-pair adjustment**.

!eq \tilde{a}(T \mid S) = a(T \mid S) - m(c_T, c_S) | adj

For each target, the contamination effect is then the mean adjusted score with defective sources minus the mean adjusted score with clean sources, using only sources from the same capture set. Targets that show the defect give the **suppression stratum** (both-views against target-only, where a negative effect means suppression). Defect-free targets in defective sets give the **false-alarm stratum** (source-only against hidden, where a positive effect means a false alarm). The two strata are always reported separately and never pooled. The raw paired difference without the adjustment is reported next to the adjusted one, and DSS and FAS ratios are only computed where the clean-source score is at least 0.05.

### 3.5.2 The noise proxy

An effect is only meaningful if it is larger than the normal movement of the score. The ideal reference would be a **re-capture noise floor**: photograph the same clean part twice and see how much the score changes. The audit showed that this is not possible with public data. We therefore use a **noise proxy**. On normal capture sets, for each target, we take two clean own sources and compute the mean absolute difference of their adjusted scores ({eq:noise}). This is called a proxy and not a floor, because a different camera also means a different viewpoint, not just a new photo of the same view.

!eq \mathrm{noise} = \mathrm{mean}\, | \tilde{a}(T \mid S_1) - \tilde{a}(T \mid S_2) |,\quad S_1, S_2\ \mathrm{clean} | noise

An effect was called **material** only if its 95% interval excluded zero in the harmful direction and its size was larger than the noise proxy. Effects are also given as a percentage of the target-defect effect (TDE), which is the mean score of defect views minus defect-free views in the same model.

### 3.5.3 The M2AD pilot designs

On M2AD the pilot used four designs, summarised in {tab:m2addesigns}. They differ in what is changed between the clean and the defective source, and each one has a different confound. Only E4 is an exact swap, and it is synthetic. For E1 to E3 the reported effect was a difference-in-differences: the same contrast was computed on normal parts and subtracted.

!table The four swap designs of the M2AD Tube pilot (protocol v1). | m2addesigns
| Design | Clean source | Defective source | Main confound |
|---|---|---|---|
| E1 view swap | neighbour view without the defect | other neighbour view with a detectable defect | source view direction |
| E2 illumination swap | defective view under lights where the defect is not detectable | same view under lights where it is detectable | source lighting |
| E3 cross-specimen swap | same view from 3 other normal parts | the part's own defective neighbour | identity of the part |
| E4 synthetic swap | real clean neighbour image | same image with a pasted dark patch | none, but synthetic |

## 3.6 The Validity Gate

The validity gate was added in protocol v2, after the first pilot gave a null result that turned out to be uninformative. A broken thermometer that always shows 37 degrees never reports a fever, but that says nothing about the patient. In the same way, a detector that cannot see the target's own defect will never show suppression. The gate checks this directly. Inside each defective capture set that has at least one defect view and one defect-free view, we compute the mean score of the defect views minus the mean score of the defect-free views ({eq:gate}), average it per id, and bootstrap over ids.

!eq G = \mathrm{mean}_{\mathrm{ids}}\left[\bar{a}(\mathrm{defect\ views}) - \bar{a}(\mathrm{defect\!-\!free\ views})\right] | gate

A model passes if the whole 95% interval of G is above zero. A model that fails is reported as "not a valid instrument for these defects", and its swap results are tabulated but not read as evidence. The protocol also fixed a stopping rule: if no cross-view predictor passes, the work stops and the negative result is recorded, and no tuning is done on the test parts. Any later change must be chosen on validation normals and synthetic defects only. This rule was applied in the M2AD pilot (Section 4.1).

The gate compares views of the same part at the same moment, so it is not affected by differences between groups of parts. This is a big advantage over image AUROC, which can be high when defective parts differ from normal parts in general, for example because they were produced in a different batch.

## 3.7 Statistical Analysis

All intervals are 95% percentile intervals from a clustered bootstrap with 2,000 resamples. The cluster is the specimen in M2AD and the numeric id in Real-IAD. For each comparison the values are first averaged within each id, so that ids with many images do not dominate. For cross-view predictors trained with three seeds, the scores of the three seeds were averaged per target first, and the per-seed results are reported next to the average as a check of stability.

Comparisons between methods, for example image AUROC of an adapted encoder against frozen DINOv2, were always paired: the same bootstrap resample of ids is used for both methods, and the difference is computed inside each resample. Rules over several categories used a bootstrap over categories for the mean difference and a one-sided sign test on the number of positive categories. No correction for multiple comparisons was applied in the pilot, so every analysis outside the registered endpoints is labelled exploratory. On M2AD a Wilcoxon signed-rank test on specimen means was also reported as a secondary check.

## 3.8 Synthetic Stress Tests

### 3.8.1 The synthetic defect

When real data gave no contamination, synthetic tests were needed to see whether the defence works when contamination does happen. The synthetic defect is a darkened copy of a small object patch pasted onto another location of the object, using a fixed random seed per image. It is simple and it does not look like a real scratch or dent. For this reason synthetic defects were used only for pilots and stress tests, and every synthetic result in this report is labelled SYNTHETIC.

### 3.8.2 S1: a near-copy source

In protocol S1 the source is almost a copy of the target. It is the target's own crop under a random small change: rotation between -8 and +8 degrees, shift up to 5% per axis, scale between 0.93 and 1.07, and brightness and contrast factors between 0.9 and 1.1. The synthetic defect is placed in the same location in both images, so the source shows the defect in the corresponding place. The predictors were retrained on pairs like this (two precomputed augmentations per training image, three seeds), so they could learn to rely on the source. For each defect-free test view x with defect version x', four scores were computed: a = s(x' | A(x)) for a target-only defect, b = s(x' | A(x')) for both views, c = s(x | A(x')) for a source-only defect, and d = s(x | A(x)) for normal. The endpoints follow from them ({eq:s1}).

!eq \mathrm{TDE} = a - d,\qquad \mathrm{SUP} = a - b,\qquad \mathrm{SR} = \frac{\mathrm{SUP}}{\mathrm{TDE}},\qquad \mathrm{FAS} = c - d | s1

TDE must have an interval above zero, otherwise the model cannot see the synthetic defect and is not tested. The suppression ratio SR tells what share of the defect signal is hidden by the defective source. The primary comparison was SR of the prototype model minus SR of the unrestricted model, paired by id.

### 3.8.3 B1: a predictor built to leak

S1 could not create a meaningful leak, so protocol B1 built one on purpose. The query of each target position p now also contains the source token at the same position, src[p], and the unrestricted model gets a **copy path**: its output is U·src[p] plus the normal head output, with the matrix U initialised to the identity ({fig:copypath}). The model starts as a copy of the aligned source token, and training decides how much copying to keep. Because the S1 source is aligned with the target, a defect in the source goes straight into the prediction. The prototype model gets the same position-matched query term, but its output is still a softmax mix of normal prototypes, so it cannot have a copy path.

!fig docs/report/final/figures/fig_copy_path.png | The two B1 predictors. Left: the unrestricted predictor with a copy path from the aligned source token (dashed). Right: the prototype predictor sees the same source information but can only output a mix of normal prototypes. | 16 | copypath

Two thresholds were fixed and approved before the run. The **instrument check** required the lower bound of SR for the unrestricted model to be above 10%, otherwise B1 would report that it could not create a material leak. The primary hypothesis H1-B required the paired difference in SR to be below zero and the point estimate of the reduction to be at least half of the leak. Because the two B1 models differ in two ways, the output restriction and the copy path, a control arm B1.4 was registered after the B1 result: the same unrestricted model with the position-matched query but without the copy path. If this control also leaked more than 10%, a matched comparison H1-B2 would test whether the restriction itself stops a leak.

## 3.9 The JEPA Track

The cross-view predictor can also be framed in JEPA terms, and a JEPA model could in principle learn better features than DINOv2. The goal of the JEPA track was to test this fairly. Three routes were tried: adapt DINOv2 with a JEPA objective (J1, with M1 to explain the result and J3 to confirm a later variant), use frozen I-JEPA features instead of DINOv2 (J2 and J2c), and train a JEPA-style masked predictor on frozen DINOv2 features (P1).

### 3.9.1 J1: adapting DINOv2 with a JEPA objective

J1 compared four arms that are identical except for the training objective ({tab:j1arms}). In all adapted arms the last four blocks of DINOv2-B and its final norm were trained on 850 normal audiojack images for 12,200 steps (batch 12, AdamW, learning rate 1e-4 with warmup and cosine decay, bfloat16). The EMA teacher at the last step became the adapted encoder, without early stopping, and a VIC regulariser was added to prevent collapse. Each adapted encoder was then evaluated with the unchanged R1 pipeline.

!table The four J1 arms (protocol J1). Only the objective differs between the adapted arms. | j1arms
| Arm | What the student sees | What it must predict or match |
|---|---|---|
| F0 | frozen DINOv2-B, no training | (reference) |
| A-inv (control) | an augmented crop | teacher features of the clean crop at the same positions |
| A-jepa | context blocks of the crop | teacher features of 4 hidden target blocks |
| A-xjepa | half A-jepa loss, half cross-view | teacher features of the target camera from another camera |

The registered claim "JEPA beats DINOv2" needed two things for an arm: an interval of the paired image AUROC difference above zero, and a point estimate above the invariance control. The control is important, because any gain could come from simply training on in-domain images, not from prediction.

### 3.9.2 M1: measuring why adaptation hurts

M1 was a mechanism study on the saved features, registered before computing. It measured three quantities per test image: within-image homogeneity H (mean cosine similarity between the object patches of one image), cross-view set identity R (how often an image's nearest neighbour is another camera of the same capture set), and **defect-patch contrast** C, defined in {eq:contrast}. C measures how many standard deviations the defect patches stand out from the other object patches in the kNN score map.

!eq C = \frac{\bar{s}(\mathrm{defect\ patches}) - \bar{s}(\mathrm{other\ object\ patches})}{\mathrm{sd}(\mathrm{other\ object\ patches})} | contrast

### 3.9.3 J2 and J2c: frozen I-JEPA against frozen DINOv2

J2 gave both encoders the same menu of layers (last layer, mean of the last four, the hidden state at one half, two thirds and three quarters of the depth, and a concatenation) and chose the layer per encoder and category on validation images with synthetic defects only. The detector was the same kNN for both. I-JEPA was said to beat DINOv2 in general only if its interval was above zero in at least 3 of 5 categories and below zero in none. J2c then tested a pattern that we noticed in J2 after the fact, that I-JEPA might win at two thirds depth on black-background categories. It used 16 categories that no earlier analysis had touched (12 with black and 4 with white backgrounds) and added DINOv2-L as a size control, because I-JEPA ViT-H is much larger than DINOv2-B. The rule needed a mean interval above zero and a sign test with p < 0.05, against both references.

### 3.9.4 J3: confirming a brief invariance run

After J1, four exploratory diagnosis variants were run on audiojack. One of them, the invariance control trained for only 10% of the steps (1,220), beat frozen DINOv2. Because it was 1 of 4 variants, found after the fact, on the development category, J3 was registered to confirm it on the 16 untouched J2c categories with exactly the same recipe. The rule required a mean interval above zero and a one-sided sign test with p < 0.05.

### 3.9.5 P1: a JEPA-style masked predictor on frozen features

P1 tested the JEPA idea without adapting the encoder. A 6-layer transformer (width 384, 6 heads) receives the frozen DINOv2 block-8 tokens of a target with some positions replaced by a learned mask token, and predicts the hidden features. The within-view version (WV) sees only the target. The cross-view version (XV) also receives between zero and four other cameras of the same capture set, each average-pooled to 256 tokens and never masked. Training ran for 6,000 steps with random block masks. At scoring time the grid is covered with 4 by 4 patch tiles, and in four passes each tile parity is hidden once, so every patch is predicted exactly once with its whole tile hidden ({fig:p1mask}). The patch score is the cosine distance between the prediction and the real feature.

!fig docs/report/final/figures/fig_p1_masking.png | Masking in P1 (schematic). During training random blocks are hidden; at scoring time four tile passes hide every patch exactly once, so the predictor never sees the patch it has to predict. | 15.5 | p1mask

The predictor score was also fused with the kNN score computed on the same block-8 features. Both scores were standardised with the mean μ and standard deviation σ of validation normal images (never test images) and added with equal weight ({eq:fusion}). The primary rule required the fused score to beat kNN in at least 3 of 5 categories and lose in none. For audiojack, half of the test ids (chosen by a hash of the id) had been used for a smoke check, so audiojack results are reported on the other half only.

!eq z_{\mathrm{fused}} = \frac{a_{\mathrm{kNN}} - \mu_{\mathrm{kNN}}}{\sigma_{\mathrm{kNN}}} + \frac{a_{\mathrm{WV}} - \mu_{\mathrm{WV}}}{\sigma_{\mathrm{WV}}} | fusion

## 3.10 Implementation and Reproducibility

All experiments run from Jupyter notebooks. The main notebooks are one for M2AD (protocols v1 and v2) and one for Real-IAD, which is reused for other categories, encoders and releases through environment variables, and then saved as an executed copy per category. Other notebooks hold the stress tests, the JEPA adaptation, the layer comparisons, P1, B1, the summaries and the figures. Every stage is cached by its configuration: if a finished run with the same settings exists, it is loaded instead of recomputed, and an interrupted training run resumes from its last checkpoint.

Each stage runs inside a small run-tracking context. It creates a folder with a unique run id (UTC time, stage name and a random suffix), and it records the configuration, seed, git commit, a SHA-256 hash of any uncommitted changes, the library versions, the GPU, the start and end time, peak GPU memory, warnings, metrics and outputs. Nothing is overwritten, and failed or killed runs are kept. A ledger table is regenerated from these folders. {fig:timeline} shows all 416 ledger runs by day and by status: 407 completed, 4 killed, 3 interrupted and 2 failed. Most work happened in five intense days, from 13 to 17 November, because the laptop GPU could run long jobs overnight.

!fig docs/report/final/figures/fig_timeline.png | All 416 runs in the project ledger by start day and experiment family (left) and by final status (right, log scale). Failed, killed and interrupted runs are kept on purpose. | 16 | timeline

Disk space became a real constraint near the end of the project. Feature caches for one category and encoder took about 9 to 23 GB, and training checkpoints took about 34 GB. In late November the disk was full, so regenerable caches and training-resume checkpoints were deleted in two logged steps (decisions D041 and D042). No reported number depended on them, because all results are computed from the per-target predictions saved with each run, which were kept. The best checkpoints of the 99 completed predictors were also kept, because retraining them would cost far more time than re-extracting features. Two analysis notebooks now stop with an assertion if the adapted feature caches they read are missing, instead of silently dropping those arms.

## 3.11 Testing

Testing in a research pipeline is different from testing an application, because the main risk is not a crash but a wrong number that looks reasonable. Several kinds of checks were used. Every new pipeline was first run as a **smoke test**, for example 20 training steps or a handful of images, to catch shape errors and to measure memory use and speed. Smoke runs are kept in the ledger and labelled as such. The data loaders **assert** that no specimen or id appears in two splits, so train and test leakage would stop the run.

The validity gate and the instrument checks are tests of the measurement itself. They were written into the protocols so that a broken instrument could not produce a "clean" null result. Reproducibility checks were built into later protocols: in J3, the frozen DINOv2 AUROC of each category had to match the value saved by J2c within 0.002, which confirmed that the two code paths agreed.

Some mistakes were found by reading outputs critically, and they were corrected openly. In protocol v2 the first pixel AUROC of the predictors was 0.29, far below chance. The cause was that the metric used all crop pixels as negatives, while the v2 predictors were trained and scored on object patches only. The metric was changed to use object pixels as negatives, the notebook was re-executed, and the correction was recorded in decision D020 together with the superseded result folder. In a similar way, the first M2AD pilot's null result was not reported as "no contamination" once we found that the predictors could not see the target's own defects. This finding is the reason the validity gate exists.
