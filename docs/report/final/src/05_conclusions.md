# Chapter 5 | Conclusions

## 5.1 Summary of Accomplishments

This project set out to find out whether a defective source view contaminates the anomaly score of a fixed target view in cross-view industrial anomaly detection, and whether a normal-prototype predictor can stop it. The main outcomes are summarised below.

1. **A working measurement method.** We built a paired source-swap test with a validity gate, a camera-pair adjustment, a clean camera-swap noise proxy and id-level bootstrap intervals. The gate turned out to be essential: on M2AD Tube it showed that the cross-view predictors could not see the target's own defect, so their apparent "no contamination" result was not used.
2. **A data audit with real consequences.** Neither Real-IAD nor M2AD contains the same part photographed clean and then defective, and neither supports a true re-capture noise floor. A retrieval test found no evidence that a Real-IAD id denotes one physical part. These findings led to the id-disjoint split and the camera-swap quasi-experiment.
3. **A clear answer on real defects for the tested setting.** On five Real-IAD categories, two resolutions and two encoders, all 28 camera-swap effects were between -1.1% and +3.7% of the real defect signal and below the noise proxy. With DINOv2 the intervals rule out suppression above 2.2% and false alarms above 1.9%.
4. **A limited result for the proposed defence.** In a SYNTHETIC test with a built-in copy path, the prototype predictor leaked 1.06% against 19.1%. Without the copy path the unrestricted model leaked only 5.1%, below the 10% threshold, so the defence was not shown to be needed, and it cost about 14% of the defect signal.
5. **A complete JEPA track.** Five registered tests found no JEPA approach that beats frozen DINOv2 kNN. Adaptation removed local defect contrast (4.97 down to 0.47 for cross-view JEPA), and one early win (+0.022) did not replicate on new categories (-0.026).
6. **A full record.** All 416 runs, including failed and stopped ones, are in the ledger with their configurations, seeds, commits, environments and predictions, and every decision is in the decision log.

The thesis does not end with a new method that wins. Its contribution is a careful way to measure source contamination, an honest check of what public data can support, and negative results that are fully recorded and can be rerun.

## 5.2 Issues and Obstacles

The biggest obstacle was the data. The proposal's exact experiment needs the same physical part photographed clean and then defective, and repeated photos of the same part. We hoped Real-IAD's shared ids might provide this, but the retrieval check did not support it, and the dataset authors had not answered our question when this report was written. We worked around this with the camera swap inside one capture set. It keeps the part and the moment the same, but the source also changes its viewpoint, so it is a quasi-experiment and not the exact swap. For the same reason we only have a noise proxy and not a real noise floor.

The second obstacle was that the instrument did not work at first. The M2AD pilot produced a clean-looking null result that was meaningless, because the predictors could not see the defects at all. It took some time and an exploratory analysis to understand this. The solution was the validity gate and the object crop, and then a move to Real-IAD, where every model passed.

The third obstacle came from the results themselves. Because real data showed no contamination, the proposed defence had nothing to fix and could not be tested there. We solved this with synthetic stress tests, first S1 and then B1, which created a real leak by design. But the control arm B1.4 showed that the leak came mostly from the copy path we built, so the defence's main test could not be run under our own rules. This was disappointing, but changing the rule after seeing the result would have made the conclusion unreliable.

The hardware was also a constant limit. With one 8 GB laptop GPU, I-JEPA ViT-H could not be fully fine-tuned, several tests used only one seed, and long jobs ran overnight. Running two jobs at the same time sometimes slowed both down because of memory paging, so jobs had to be scheduled carefully. Near the end of the semester the disk was full completely, and regenerable feature caches and training checkpoints had to be deleted in a recorded way. Finally, the advisor was not reachable for about three weeks in the middle of the project, so many decisions had to be made without feedback. Writing every decision and its reason in the log made this manageable.

## 5.3 Future Directions

The most valuable next step is a small capture dataset made for this question. The same parts would be photographed from fixed camera positions, first clean, then with a real defect, plus several repeated clean photos. This would allow the exact swap from the proposal and a true re-capture noise floor, and it could be done with a simple turntable and a few cameras.

The second direction is to apply the swap test to higher-capacity multi-view models, such as GLAD-style or PAR-style reconstructors [@glad; @par] and newer flow-matching models. These models fuse views more strongly and are trained end to end, so they may learn something similar to our copy path when views overlap. MANTA [@manta] would be a good second benchmark for this, because it also has five views per object. If such models do leak, the normal-prototype restriction, or other ways to limit what the source can contribute, would become worth testing again with matched source paths.

Smaller items are also open. Fine-tuning I-JEPA ViT-H partially, for example only the last blocks with a shared frozen trunk, was found to fit in memory and could be registered as an addition to J1. The camera-swap analysis could be extended to more Real-IAD categories. Two planned extensions, extra seeds for P1 and a J1 replication on two more categories, were closed without running, because they would cost many GPU hours to confirm results that are already clear.

## 5.4 Lessons Learned

The most important technical lesson was to check that the measurement works before trusting what it says. A null result from a broken instrument looks exactly like a null result from a working one. The validity gate cost little to add, and without it the M2AD pilot would have been reported as evidence that cross-view models are robust, which would have been wrong.

The second lesson was about honest research practice. Writing the decision rule before each test felt slow at first, but it protected the project from fooling itself. The clearest case was the brief invariance run: +0.022 on audiojack looked like the JEPA win we wanted, and a registered replication showed it was a false positive. In the same way, the J2 background pattern disappeared on untouched categories. I learned that a negative result reported carefully is more useful than positive result that will not replicate.

I also learned to think about the unit of analysis. Treating patches or images as independent samples would have produced very narrow intervals and many "significant" effects. Grouping by part and using a clustered bootstrap gave more honest uncertainty. Related to this, the data audit taught me not to assume dataset properties from a paper or a folder structure, because the shared Real-IAD ids looked like a perfect solution until they were tested.

On the engineering side, strict record keeping paid off. Unique run ids, saved configurations and predictions, and a ledger that includes failed runs made it possible to answer questions weeks later, to regenerate every figure, and to delete large caches safely when the disk was full. Working with limited hardware also taught me to plan experiments by memory and time budgets, to use smoke tests before long runs, and to schedule overnight jobs.

Finally, I learned something about research communication. The advisor's expectation was that a JEPA approach would probably outperform DINOv2, and it was tempting to keep trying variants until something looked good. Reporting that it did not, with the evidence and the reasons, is less exciting but it is a stronger basis for the next step, and it is what the data actually supports.

# References

@references

# Appendix

## A. Glossary

!table Short glossary of terms used in this report. | glossary
| Term | Meaning |
|---|---|
| Target view | The image whose anomaly score we care about; it stays fixed in the swap test |
| Source view | Another view of the same part that a cross-view model uses as extra input |
| Suppression | A defective source lowers the score of a defective target, so the defect is easier to miss |
| False alarm | A defective source raises the score of a clean target |
| Target-defect effect (TDE) | How much the score rises when the target itself shows a defect |
| Noise proxy | Mean score change when one clean source camera is swapped for another clean camera |
| Validity gate | Check that a model scores defect views above defect-free views of the same part |
| Capture set | Five Real-IAD photos of one part taken by cameras C1 to C5 at the same moment |
| Id-disjoint split | Training and test sets that share no specimen ids |
| Clustered bootstrap | Resampling whole ids 2,000 times to get a 95% interval |
| Prototype | A typical normal feature, one of 2,048 k-means centres |
| Copy path | A shortcut that copies the aligned source feature into the prediction (B1 only) |
| Frozen encoder | A pretrained network used without changing its weights |
| Registered / exploratory | Fixed in writing before the results, or decided after seeing them |
| Synthetic defect | A darkened patch pasted onto the object, used for stress tests only |
