# Abstract

Many factories inspect each part with several cameras at the same time, and some recent anomaly detection models use this. To judge the image from one camera (the target), they also look at another camera's image of the same part (the source). This helps when the source is clean, but in our literature screen we did not find a study that measures what happens when the source itself shows a defect. A defective source could hide a real defect in the target, which we call suppression, or it could make a clean target look abnormal, which is a false alarm. This project designed and ran a paired source-swap test: the target image is kept fixed, the source is changed from a clean view to a defective view, and the change in the target's anomaly score is measured. Every model first had to pass a validity gate that shows it can see the target's own defect, and effects were compared with a clean camera-swap noise proxy. We compared a single-view kNN memory bank, a no-source predictor, an unrestricted cross-view predictor and the proposed normal-prototype predictor, using frozen DINOv2 and I-JEPA features. On M2AD Tube the cross-view predictors failed the validity gate, so their swap results were not used. On Real-IAD (five categories, two resolutions, two encoders) all 28 measured effects were between -1.1% and +3.7% of the real defect signal, and all were below the noise proxy. A large leak (19.1%) appeared only in a SYNTHETIC test where a copy path was built into the model on purpose. The prototype predictor leaked 1.06% there, but the same model without the copy path leaked only 5.1%, so the defence was not shown to be needed. A JEPA track with five registered tests did not beat frozen DINOv2 kNN. The main contribution is a measurement method, an audit of what public multi-view datasets can support, and a set of fully recorded negative results from 416 tracked runs.

# Acknowledgements

I would like to thank my advisor, Dr. Etienne Mueller, for his feedback on the proposal and for suggesting the JEPA direction, which became a large part of this semester's work. I also thank the AI and Computer Engineering program at CMKL University for the chance to do an honors research project, and for the computing resources and support that made it possible.

I am grateful to the authors of the Real-IAD and M2AD datasets for releasing their data publicly. Without multi-view datasets with per-view labels, the experiments in this report could not have been done. Thanks also go to the open-source communities behind PyTorch, Hugging Face Transformers, NumPy, pandas, scikit-learn and Jupyter, and to the teams who released the DINOv2 and I-JEPA model weights.

Finally, I want to thank my family and friends for their patience during the long nights when the laptop GPU was running experiments and I was waiting for the results.

@pagebreak
@center **Table of Contents**
@toc
@pagebreak
@center **List of Figures**
@lof
@pagebreak
@center **List of Tables**
@lot
@pagebreak
@center **List of Abbreviations**

!table Abbreviations and short names used in this report. | abbrev
| Term | Meaning |
|---|---|
| AD / IAD | Anomaly detection / industrial anomaly detection |
| AUROC | Area under the receiver operating characteristic curve |
| AUPRO | Area under the per-region overlap curve |
| CI | Confidence interval (95% unless stated) |
| DSS | Defect Suppression Score, the proposal's suppression ratio |
| E1 | The camera-swap contrast inside one Real-IAD capture set |
| EMA | Exponential moving average (used for teacher weights) |
| FAS | False-Alarm Shift, the proposal's false-alarm ratio |
| GPU | Graphics processing unit |
| I-JEPA | Image-based Joint-Embedding Predictive Architecture |
| JEPA | Joint-Embedding Predictive Architecture |
| kNN | k-nearest neighbour (here the nearest normal patch) |
| NG / OK | Defective / normal folder names in Real-IAD |
| SR | Suppression ratio, suppression divided by the target-defect effect |
| TDE | Target-defect effect, how much a real defect raises the score |
| ViT | Vision Transformer |
| VIC | Variance-invariance-covariance regularisation |
| WV / XV | Within-view / cross-view masked predictor (test P1) |
