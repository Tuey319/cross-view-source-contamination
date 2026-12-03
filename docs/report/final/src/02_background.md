# Chapter 2 | Background

This chapter gives the background that is needed to follow the methods and results. Section 2.1 explains the main theory, from the basic setting of industrial anomaly detection to the statistics used in the analysis. Section 2.2 describes the software and hardware. Section 2.3 reviews related research and shows where this project fits. A market analysis section is not included, because the project is a research study and does not build a product.

## 2.1 Fundamental Theory and Concepts

### 2.1.1 Unsupervised industrial anomaly detection

In industrial anomaly detection the training set normally contains only defect-free parts. This setting is often called unsupervised or one-class detection, even though the training images are in fact labelled as normal. The model learns what normal looks like, and at test time it measures how far a new image is from that picture of normality. The output is an **anomaly score** for the whole image and, for many methods, an **anomaly map** that gives a score to every small region. The map is useful for operators because it shows where the problem probably is. The MVTec AD benchmark [@mvtec] made this setting popular, and most later methods report both image-level and pixel-level results.

There are three common families of methods. Memory-bank methods store features of normal patches and score a new patch by its distance to the nearest stored patch, and PatchCore [@patchcore] is the best known example. Reconstruction methods train a network to rebuild normal images or features, and they score a region by how badly it is rebuilt. Knowledge-distillation methods train a student network to copy a teacher only on normal data, so the student fails on defects [@efficientad]. This project uses a memory bank as the strong baseline and several feature predictors, which are close to the reconstruction family.

A known weakness of reconstruction methods is the **identity shortcut**. If the network can see the input that it should rebuild, it may simply learn to copy it. Then defects are copied too and the reconstruction error becomes small everywhere. UniAD [@uniad] described this "identical shortcut" and limited the information flow to prevent it. Source contamination is a cross-view version of the same danger: the defect is copied from the source instead of from the target itself.

### 2.1.2 Multi-view inspection and cross-view prediction

A multi-view inspection system photographs the same part from several cameras. In Real-IAD the five cameras take their photos at the same moment, so the five images form one **capture set** [@realiad]. The labels are given per view, so inside one defective capture set some views show the defect and some do not. This is natural because a small defect is only visible from some directions.

A **cross-view predictor** uses this structure. It receives the features of the source view and tries to predict the features of the target view, as they would look if the part was normal. Where the real target feature is far from the prediction, the patch score is high. If the source is clean, this can help, because the source carries information about the specific part, its exact shape, colour and position. A model without a source can only predict the average normal part. In this project we compare both kinds of model directly, so it is possible to see if the source really helps (research question RQ5).

### 2.1.3 Source contamination and the five visibility cases

The proposal defined five cases based on which views show the defect. In the **normal** case the part has no defect. In the **target-only** case only the target shows the defect. In the **both-views** case both the target and the source show it. In the **source-only** case only the source shows it, and in the **hidden** case the part is defective but neither of the two chosen views shows it. Suppression is measured by comparing the both-views case with the target-only case, because the only difference is whether the source shows the defect. In the same way, false alarm is measured by comparing the source-only case with the hidden case.

For a fixed target T, let a(T | S) be its anomaly score when the source is S. The basic quantity of the whole project is the paired change in {eq:delta}.

!eq \Delta(T) = a(T \mid S_{\mathrm{def}}) - a(T \mid S_{\mathrm{clean}}) | delta

When the target shows a defect, a negative Δ means suppression. When the target is clean, a positive Δ means a false alarm. The proposal also defined two ratios. The Defect Suppression Score (DSS) and the False-Alarm Shift (FAS) divide the change by the clean-source score, as in {eq:dss}.

!eq \mathrm{DSS} = \frac{-\Delta}{a(T \mid S_{\mathrm{clean}})}, \qquad \mathrm{FAS} = \frac{\Delta}{a(T \mid S_{\mathrm{clean}})} | dss

Ratios like these can become very large if the denominator is close to zero, so they must be used carefully. In this project the absolute change Δ is the main result, the denominators were checked before any ratio was reported, and the change is also expressed as a percentage of the **target-defect effect** (TDE). The TDE is how much the score increases when the target itself has a defect. Comparing contamination with the TDE answers a practical question: is the harm from the source large compared with the signal that the detector is supposed to find?

### 2.1.4 Vision Transformers and patch features

Modern detectors do not compare images pixel by pixel. They first pass the image through a pretrained **encoder** that turns it into features, which are vectors of numbers that describe the content of each region. All encoders in this project are Vision Transformers (ViT) [@vit]. A ViT cuts the image into small square patches, here 14 by 14 pixels. Each patch is flattened and projected to a vector, a position embedding is added so the model knows where the patch is, and the sequence of patch vectors passes through a stack of transformer blocks [@transformer]. {fig:patch} shows this for one of our object crops. With a 448 by 448 pixel input, the image becomes a grid of 32 by 32 = 1,024 patches, and each patch has a 768-dimensional feature for ViT-B (1,280 for ViT-H).

!fig docs/report/final/figures/fig_patch_grid.png | Patch tokens in a Vision Transformer. The 448 px object crop is cut into a 32 x 32 grid of 14 x 14 pixel patches (left; one patch is outlined in blue), and each patch leaves the encoder as one 768-dimensional feature vector (right, schematic). | 15 | patch

The key part of a transformer block is **self-attention**. Every patch looks at every other patch and takes a weighted average of their values, where the weights depend on how similar their query and key vectors are, as shown in {eq:attn}. Here Q, K and V are the query, key and value matrices and d is the vector size.

!eq \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{Q K^{\top}}{\sqrt{d}}\right) V | attn

Because of attention, the feature of one patch depends on the whole image, so it carries both local detail and some global context. The same mechanism is used in a different way in our cross-view predictors. There the queries come from target positions, but the keys and values come from the source view's patches. This is called **cross-attention**, and it is the only way the source can influence the prediction.

Features from different layers have different properties. Early layers keep more local texture, and the last layers are more semantic. In some of our tests the layer was chosen on validation data (test J2), and in the P1 test we used the hidden state after block 8, which is at about two thirds of the depth of ViT-B.

### 2.1.5 Self-supervised encoders: DINOv2 and JEPA

Our encoders were trained without labels, which is called **self-supervised learning**. Two encoders were used. DINOv2 [@dinov2] is trained with a self-distillation method. A student network sees augmented crops of an image and has to match the output of a teacher network on other crops of the same image, and the teacher weights are an exponential moving average (EMA) of the student weights. DINOv2 features are known to work very well with simple detectors, which is why many recent anomaly detection papers use them frozen [@dinomaly; @par]. We used the base model (ViT-B/14) in most tests and the large model (ViT-L/14) as a size control in test J2c.

The second family is the **Joint-Embedding Predictive Architecture** (JEPA). I-JEPA [@ijepa] hides several blocks of an image and trains a predictor to guess the features of the hidden blocks from the visible context. The important point is that the loss is computed in feature space, not in pixel space, as shown in {fig:jepa}. The target features come from an EMA teacher, so the model does not need to rebuild every pixel and can focus on more meaningful content. We used the released I-JEPA ViT-H/14 model as a second frozen encoder, and we also used the JEPA objective to adapt DINOv2 in test J1.

!fig docs/report/final/figures/fig_jepa.png | Schematic of JEPA training. A context encoder (student) sees the visible patches, a predictor guesses the features of the hidden target blocks, and the loss compares these predictions with the features from a target encoder whose weights are a moving average of the student. | 15 | jepa

Self-supervised training has one classic failure mode called **collapse**, where all inputs map to the same feature and the loss becomes trivially small. JEPA and DINO avoid it with the EMA teacher and other tricks. In our adaptation experiments we also added a VIC regulariser, which is the variance and covariance part of VICReg [@vicreg]. The variance term keeps each feature dimension spread out across samples, and the covariance term pushes different dimensions to carry different information.

The advisor's idea connects JEPA directly to anomaly detection: predict the normal target representation from the source, and use the prediction error as the anomaly score. This is very close to a cross-view predictor, but described in JEPA language. Chapter 3 explains how we tested this idea in several ways.

### 2.1.6 Memory-bank anomaly detection

The memory-bank method is simple and strong. During training, it stores the patch features of normal images. In our version a random 10% of all normal training patches is kept, which is a simplified form of the coreset idea in PatchCore [@patchcore]. For a test patch with feature f, the patch score is one minus the highest cosine similarity to any stored feature m in the bank M, as in {eq:knn}.

!eq s(f) = 1 - \max_{m \in \mathcal{M}} \cos(f, m) | knn

If even the closest normal patch is far away, the patch is probably unusual. The image score is the mean of the top 1% of patch scores on the object, so one bad region is enough to raise the score while single noisy patches have less effect. This detector never sees a source, so it cannot be contaminated by one. It is the "strong single-view baseline" of the proposal.

### 2.1.7 Feature prediction, cosine distance and prototypes

All three predictors in this project output a predicted feature for each target patch, and the patch score is the cosine distance between the prediction and the real feature, as in {eq:cos}. Cosine distance is 0 when the two vectors point in the same direction and grows up to 2 when they point in opposite directions. It ignores the length of the vectors, which is useful because feature norms can change with brightness and other small effects.

!eq s(p) = 1 - \frac{\hat{f}_p \cdot f_p}{\|\hat{f}_p\| \, \|f_p\|} | cos

The proposed predictor restricts what the prediction can be. First we run **k-means clustering** [@kmeans] on normal training patch features to find k = 2,048 cluster centres, called prototypes. K-means chooses centres that minimise the squared distance between each feature and its nearest centre, as in {eq:kmeans}.

!eq \min_{c_1, \ldots, c_k} \sum_{i} \min_{j} \| x_i - c_j \|^2 | kmeans

The predictor then outputs a softmax weighting over the prototypes, so the prediction is always a weighted average of normal prototypes ({eq:proto}). The weights w depend on the source through cross-attention, and τ is a temperature that controls how sharp the weighting is.

!eq \hat{f}_p = \sum_{j=1}^{k} w_{pj} \, c_j, \qquad w_{p} = \mathrm{softmax}(h_p / \tau) | proto

{fig:toy} gives an intuition with toy two-dimensional data. Every prototype is a normal feature, so a mix of prototypes lies inside the region of normal features. Even if the source contains a defect feature far outside this region, the prediction cannot follow it there. This is the reason the method was expected to resist contamination. The same restriction also has a cost: a real source may carry useful part-specific detail that is not well described by any mix of the 2,048 prototypes.

!fig docs/report/final/figures/fig_prototype_toy.png | Toy illustration (random two-dimensional points, not real data) of the prototype restriction. A defect feature in the source (orange cross) cannot be reproduced, because the best mix of normal prototypes (star) stays inside the normal region. | 11 | toy

### 2.1.8 Evaluation metrics

Three standard metrics were used. **Image AUROC** is the area under the receiver operating characteristic curve for image scores. It has a simple meaning, shown in {eq:auroc}: it is the probability that a random defective image gets a higher score than a random normal image. A value of 0.5 means guessing and 1.0 means perfect ranking.

!eq \mathrm{AUROC} = P\left(a(x^{+}) > a(x^{-})\right) | auroc

**Pixel AUROC** is the same idea applied to single pixels of the anomaly map, using the ground-truth masks. It is easy to get a high pixel AUROC because most pixels are normal and easy, so we also report **AUPRO** [@mvtecijcv]. AUPRO measures how much of each connected defect region is covered by the map, averages over regions so that small and large defects count about equally, and integrates up to a false positive rate of 30%. We computed the maps at 128 pixels.

For the contamination question these metrics are not enough. A model can have a high image AUROC because defective parts look different in general, even when it cannot see the defect in the specific view. Chapter 4 shows that this really happened on M2AD. For this reason the project also uses the validity gate, which is explained in Chapter 3.

### 2.1.9 Statistical ideas: pairing, clustered bootstrap and registration

The unit of analysis in this project is the part, not the image, the patch or the pixel. Patches from the same image are strongly correlated, and the five views of one capture set are also correlated. If they were treated as independent samples, the confidence intervals would look much narrower than they should. We therefore average all values per part (per specimen in M2AD and per numeric id in Real-IAD) before any statistics.

Confidence intervals were computed with the **bootstrap** [@bootstrap]. The ids are resampled with replacement 2,000 times, the statistic is recomputed each time, and the 2.5% and 97.5% percentiles give a 95% interval. Resampling whole ids is called a **clustered bootstrap**, because all observations of one id stay together. When two methods are compared on the same test images, the same resampled ids are used for both, which gives a paired comparison. Pairing removes much of the variation between parts, so small differences can be measured precisely.

The last idea is **registration**. For every main test, the data, the method, the metric and the decision rule were written in a protocol file before any result of that test existed. After the run, the rule was applied as written. Anything decided after seeing results is called **exploratory**. This matter because a researcher who tries many variants and then reports only the best one can easily find a "win" that is just chance. Section 4.7 shows a real example from this project, where a promising result did not survive a registered replication.

Some registered rules also use a **sign test**. If a method truly has no advantage, it should be better in about half of the categories by chance. The sign test asks how unlikely the observed number of wins is under that assumption. With a small number of categories it can only reach p < 0.05 if almost all categories agree, which makes it a strict but simple rule.

## 2.2 Technologies

The project is a software and data study, so the technology stack is mostly Python libraries. {tab:versions} lists the versions recorded in every run file. The exact versions matter because feature values and random number streams can change between library versions.

!table Software versions and hardware used for all runs (recorded automatically in each runs/<id>/run.json). | versions
| Component | Version or model | Role in the project |
|---|---|---|
| Python | 3.11.9 | language for all code |
| PyTorch | 2.11.0 with CUDA 12.8 | model training and inference on the GPU |
| Hugging Face Transformers | 5.6.2 | loading DINOv2 and I-JEPA weights and running the encoders |
| NumPy / SciPy | 2.4.6 / 1.17.1 | arrays, memory-mapped feature caches, statistics |
| pandas | 3.0.2 | result tables and per-target score files |
| scikit-learn | 1.8.0 | k-means prototypes and AUROC computation |
| matplotlib | 3.10.8 | all figures |
| Jupyter and nbconvert | current at run time | notebooks as the only experiment entry point, headless execution |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB | all training and feature extraction |
| CPU memory | about 32 GB | feature caches and analysis |

**PyTorch** [@pytorch] is an open-source deep learning library first developed at Meta AI and now maintained by the PyTorch Foundation. It provides tensors on the GPU, automatic differentiation and building blocks for neural networks. All predictors, the JEPA adaptation and the masked predictors of P1 were written directly in PyTorch. Mixed precision (bfloat16) was used in the adaptation runs to fit the 8 GB GPU.

**Hugging Face Transformers** [@hf] is an open-source library that gives a common interface to many pretrained models. We used it to load `facebook/dinov2-base`, `facebook/dinov2-large` and the I-JEPA ViT-H/14 checkpoint, and to read hidden states from intermediate layers. The model files were hashed (SHA-256) and the hashes were stored with the runs, so a later rerun can check that it uses the same weights.

**NumPy, pandas and SciPy** [@numpy] handle the arrays and tables. Feature caches were stored as memory-mapped float16 arrays, so tens of gigabytes of features could be read without loading everything into memory. **scikit-learn** [@sklearn] provided k-means and the ROC computations.

**Jupyter notebooks** were the only entry point for experiments. Early in the project the code was a set of command-line scripts, but after decision D019 everything was moved into notebooks, where each stage is cached by its configuration. Long jobs were run headless with nbconvert, so a notebook could run overnight and still keep its outputs. **Git** stored the code, and every run recorded the commit and a hash of any uncommitted changes.

The **hardware** was a single laptop with an NVIDIA RTX 5070 Laptop GPU (8 GB) and about 32 GB of RAM. This limit shaped several choices. Full fine-tuning of I-JEPA ViT-H did not fit, some tests used one seed only, and disk space for feature caches had to be managed carefully (Section 3.10).

## 2.3 Related Works

### 2.3.1 Datasets for multi-view anomaly detection

MVTec AD [@mvtec] is the classic single-view benchmark with 15 categories, pixel masks and normal-only training data. It was used in this project only as a source of unrelated images for one control. Real-IAD [@realiad] is a large multi-view dataset with 30 object categories, five cameras per capture set and about 150,000 images. It provides per-view labels and masks, which is what makes the visibility cases possible. M2AD [@m2ad] focuses on the interplay of view and illumination: every part is photographed from 12 angles and under 10 lighting settings. MANTA [@manta] is another multi-view benchmark for tiny objects with five views per object, and the PAD dataset [@pad] studies pose-agnostic detection. None of these datasets, as far as our audit found, contains the same physical part photographed first clean and then defective. This is important, because the proposal's exact experiment needs exactly that (Section 3.2).

### 2.3.2 Multi-view anomaly detection methods

Several recent methods combine information across views. MVAD [@mvad] introduced attention-based fusion of views on Real-IAD. Multi-Flow [@multiflow] passes messages between neighbouring views inside normalizing flows, and VSAD [@vsad] aligns views with homographies before comparing them. These methods show that cross-view information can improve detection scores, but they evaluate with standard metrics and do not hold a target fixed while changing the source.

The closest work is GLAD [@glad]. It also talks about "information leakage" in multi-view anomaly detection, but in the opposite direction from this project. In GLAD, normal information from clean views flows into the reconstruction of the defective region, so the reconstruction looks normal there and the defect seems to disappear. They reduce this by limiting how views are fused. PAR [@par] reconstructs frozen DINOv2 features with consensus aggregation across views and one decoder per view, and it names the identity-mapping shortcut as a risk. It tests robustness when views are missing, but not when views are defective. IMMoE [@immoe] masks large parts of each view and uses cross-view experts to guide the reconstruction, which is close to our cross-view masked predictor in test P1. PADFormer [@padformer] uses masked reconstruction from reference views for pose-agnostic detection.

### 2.3.3 Reconstruction on frozen features and prototypes

Dinomaly [@dinomaly] showed that a simple decoder on frozen DINOv2 middle-layer features, with a noisy bottleneck, gives strong multi-class results on Real-IAD. MMR [@mmr] masks patch embeddings and recovers frozen multi-scale features of the masked patches, which is the same basic architecture as our within-view masked predictor. INP-Former [@inpformer] extracts normal prototypes from the test image itself and uses them to guide reconstruction. It is prior art for the idea of restricting reconstruction to normal prototypes. Our prototypes come from normal training parts and the restriction is applied to a cross-view predictor, but the general idea is not new and we do not claim it as new.

### 2.3.4 JEPA and adaptation in anomaly detection

EPAR [@epar] uses I-JEPA-style masked embedding prediction to adapt encoders for multi-modal industrial anomaly detection, with RGB images and 3D point clouds. It works inside one view, not across views, but it is the closest prior art for JEPA-style training in this field. Adapting pretrained features to normal data has a known risk. PANDA [@panda] showed that naive adaptation can lead to catastrophic collapse of the features, and the Mean-Shifted Contrastive loss paper [@msc] reported that feature quality first improves and then degrades during adaptation. These two papers became directly relevant when our own adaptation experiments made the features worse (Section 4.7).

### 2.3.5 Summary of the gap

{tab:gap} compares the closest works with this project on the properties that matter for the contamination question. In our focused literature screen we did not find a study that measures the fixed-target source swap. The screen was not a full systematic review, so the careful claim is "we did not find one" and not "it does not exist". The search log and the screening decisions are recorded in the project's literature log.

!table Closest related work compared with this project. "Yes" means the property is a main part of the paper, based on our reading of the abstract or full text. | gap
| Work | Multi-view | Leakage or contamination discussed | Fixed target, swapped defective source | JEPA-style training |
|---|---|---|---|---|
| GLAD [@glad] | yes | yes, normal views hiding a defect | no | no |
| PAR [@par] | yes | identity shortcut; missing views | no | no |
| IMMoE [@immoe] | yes | missing views | no | no |
| UniAD [@uniad] | no | identical shortcut | no | no |
| EPAR [@epar] | no (multi-modal) | no | no | yes |
| PANDA [@panda] | no | feature collapse | no | no |
| This project | yes | defective source contaminating a target | yes | yes (tested) |
