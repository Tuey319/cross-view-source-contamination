## B. Settings of the JEPA-Track and Stress Tests

!table Main settings of the adaptation, masked-predictor and stress tests (from the registered protocols). | jsettings
| Test | Encoder and trained part | Data and budget | Other settings |
|---|---|---|---|
| J1 adaptation | DINOv2-B, blocks 8 to 11 and final norm; blocks 0 to 7 frozen | 850 normal audiojack images; batch 12, 12,200 steps, seed 0 | AdamW lr 1e-4, 5% warmup, cosine; weight decay 0.05; EMA 0.996 to 1.0; VIC weights 1.0 and 0.04; bfloat16 |
| J3 brief invariance | as J1, invariance objective | normal training images per category; 1,220 steps | otherwise identical to the audiojack run |
| J2 / J2c | frozen DINOv2-B, DINOv2-L, I-JEPA ViT-H | 5 / 16 categories, 256 px release | kNN bank 10%, top-1% object score; layer menu or fixed d67 and last |
| P1 masked predictor | frozen DINOv2-B block 8; 6-layer predictor, width 384 | 6,000 steps, batch 16, seed 0 | AdamW lr 3e-4, 300 warmup steps; 4 tile passes at scoring; fusion by validation z-scores |
| S1 stress test | frozen DINOv2-B; R1 predictors retrained | self-copy sources, 2 augmentations per image; seeds 0 to 2 | rotation ±8 degrees, shift ±5%, scale 0.93 to 1.07, brightness and contrast 0.9 to 1.1 |
| B1 / B1.4 | as S1, with position-matched queries | seeds 0 to 2, 313 ids | copy path U·src[p] with U initialised to identity (B1 unrestricted only) |

## C. How to Reproduce the Results

The environment is described in {tab:versions}. The raw data are downloaded from the official dataset pages at the pinned revisions recorded in the project README, and their checksums are recorded in the data audit. All experiments are then run by executing the notebooks, either interactively or headless, for example with `python -m nbconvert --to notebook --execute --inplace notebooks/realiad.ipynb`. The category, release and encoder of the Real-IAD notebook are selected with environment variables, and each execution saves a copy named after its category.

Every stage first looks for a finished run with the same configuration in the runs folder and loads it, so a rerun only recomputes what is missing. Feature caches that were deleted to free disk space (decisions D041 and D042) are rebuilt automatically by the extraction cells, except the adapted-encoder caches of J1, which are rebuilt by running the per-arm Real-IAD notebooks with the kept adapted encoders. The figures in this report that are not already saved under the results folder are produced by `docs/report/final/make_figures.py`, and the report itself is built by `docs/report/final/build_report.py`, which also exports the PDF through Microsoft Word.

@ref mvtec | P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019.
@ref mvtecijcv | P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, "The MVTec anomaly detection dataset: A comprehensive real-world dataset for unsupervised anomaly detection," *International Journal of Computer Vision*, vol. 129, 2021.
@ref patchcore | K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards total recall in industrial anomaly detection," in *Proc. CVPR*, 2022, arXiv:2106.08265.
@ref realiad | C. Wang, W. Zhu, B.-B. Gao, Z. Gan, J. Zhang, Z. Gu, S. Qian, M. Chen, and L. Ma, "Real-IAD: A real-world multi-view dataset for benchmarking versatile industrial anomaly detection," in *Proc. CVPR*, 2024, pp. 22883-22892, arXiv:2403.12580.
@ref m2ad | Y. Cao, Y. Cheng, X. Xu, Y. Zhang, Y. Sun, Y. Tan, Y. Zhang, X. Huang, and W. Shen, "Visual anomaly detection under complex view-illumination interplay: A large-scale benchmark," arXiv:2505.10996, 2025. Stated by the authors as accepted by *Pattern Recognition*.
@ref glad | S.-F. Chen, K.-C. Peng, J.-C. Wu, W.-H. Cheng, and K.-L. Hua, "See more, detect less? Taming information leakage in multi-view anomaly detection," arXiv:2608.25168, 2026 (arXiv version carries an ACM MM '26 proceedings header).
@ref par | Y. Son, J. Yun, and J. H. Hong, "Perturb, aggregate then reconstruct: Consensus aggregation and Fourier-attended multi-decoders for reconstruction-based multi-view anomaly detection," arXiv:2611.12477, 2026 (ACM MM 2026 according to the arXiv comment).
@ref efficientad | K. Batzner, L. Heckler, and R. König, "EfficientAD: Accurate visual anomaly detection at millisecond-level latencies," in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV)*, 2024, pp. 128-138.
@ref uniad | Z. You, L. Cui, Y. Shen, K. Yang, X. Lu, Y. Zheng, and X. Le, "A unified model for multi-class anomaly detection," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022, arXiv:2206.03687.
@ref vit | A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021.
@ref transformer | A. Vaswani et al., "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
@ref dinov2 | M. Oquab et al., "DINOv2: Learning robust visual features without supervision," *Transactions on Machine Learning Research*, 2024, arXiv:2304.07193.
@ref dinomaly | "Dinomaly: The less is more philosophy in multi-class unsupervised anomaly detection," arXiv:2405.14325 (CVPR 2025 according to search results).
@ref ijepa | M. Assran et al., "Self-supervised learning from images with a joint-embedding predictive architecture," in *Proc. CVPR*, 2023, arXiv:2301.08243.
@ref vicreg | A. Bardes, J. Ponce, and Y. LeCun, "VICReg: Variance-invariance-covariance regularization for self-supervised learning," in *Proc. ICLR*, 2022.
@ref kmeans | S. Lloyd, "Least squares quantization in PCM," *IEEE Transactions on Information Theory*, vol. 28, no. 2, pp. 129-137, 1982.
@ref bootstrap | B. Efron, "Bootstrap methods: Another look at the jackknife," *The Annals of Statistics*, vol. 7, no. 1, pp. 1-26, 1979.
@ref pytorch | A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.
@ref hf | T. Wolf et al., "Transformers: State-of-the-art natural language processing," in *Proc. Conf. Empirical Methods in Natural Language Processing: System Demonstrations (EMNLP)*, 2020.
@ref numpy | C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357-362, 2020.
@ref sklearn | F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
@ref manta | L. Fan et al., "MANTA: A large-scale multi-view and visual-text anomaly detection dataset for tiny objects," in *Proc. CVPR*, 2025, pp. 25518-25527, arXiv:2412.04867.
@ref pad | Q. Zhou, W. Li, L. Jiang, G. Wang, G. Zhou, S. Zhang, and H. Zhao, "PAD: A dataset and benchmark for pose-agnostic anomaly detection," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2023, arXiv:2310.07716.
@ref mvad | H. He, J. Zhang, G. Tian, C. Wang, and L. Xie, "Learning multi-view anomaly detection," arXiv:2407.11935, 2024.
@ref multiflow | M. Kruse and B. Rosenhahn, "Multi-Flow: Multi-view-enriched normalizing flows for industrial anomaly detection," arXiv:2504.03306, 2025 (VAND 3.0 workshop at CVPR 2025 according to the arXiv comment).
@ref vsad | X. Chen, X. Xu, B. Zheng, Y. Liu, and Y. Wu, "Unsupervised multi-view visual anomaly detection via progressive homography-guided alignment," arXiv:2511.18766, 2025 (AAAI).
@ref immoe | "Incomplete multi-view anomaly detection via mixture of view experts fusion," arXiv:2607.19032, 2026.
@ref padformer | R. Wang, Y. Qian, F. Yu, Y. Lu, D. Wang, H. Zhang, and J. Huang, "PADFormer: Pose-agnostic anomaly detection from sparse view images," arXiv:2608.04210, 2026 (ECCV 2026 according to the arXiv comment).
@ref mmr | "Industrial anomaly detection with domain shift: A real-world dataset and masked multi-scale reconstruction," arXiv:2304.02216, 2023.
@ref inpformer | W. Luo, Y. Cao, et al., "Exploring intrinsic normal prototypes within a single image for universal anomaly detection," in *Proc. CVPR*, 2025, pp. 9974-9983, arXiv:2503.02424.
@ref epar | J. Cho, J. Bang, and T. Kim, "Embedding predictive adaptation and refinement for multi-modal industrial anomaly detection," arXiv:2611.09521, 2026 (WACV 2027 according to the arXiv comment).
@ref panda | T. Reiss, N. Cohen, L. Bergman, and Y. Hoshen, "PANDA: Adapting pretrained features for anomaly detection and segmentation," in *Proc. CVPR*, 2021, pp. 2806-2814.
@ref msc | T. Reiss and Y. Hoshen, "Mean-shifted contrastive loss for anomaly detection," in *Proc. AAAI Conf. Artificial Intelligence*, 2023, arXiv:2106.03844.
