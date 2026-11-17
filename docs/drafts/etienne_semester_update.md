Draft reply to Dr. Etienne's 2026-11-16 message (he suggested a JEPA-style predictor). Not sent yet. Every number is from `docs/STATUS.md` and the result folders it cites. Fill in the brackets, attach the slide PDF (deck: Share › Export › PDF), then send.

## Slack reply (to his Slack message: proposal praise, "lean more into JEPA ... will probably outperform DINOv2", "What are you currently working on? Should we have a call soon?")

Thank you! Yes, a call would be great. Would [time 1] or [time 2] ([time zone]) work for you?

Quick update: the experiments are done and I'm preparing the final presentation. What you describe is what I tested: predict the normal target representation from the source in frozen DINOv2 feature space, score by prediction error, and restrict the prediction to normal prototypes. I also tried JEPA training of the encoder and frozen I-JEPA.
• On real defects (Real-IAD), a defective source didn't measurably change the target score, so the prototype part had nothing to fix.
• No variant beat plain DINOv2 kNN (one early exploratory win didn't replicate).
• A sizeable leak only appeared in a synthetic test where I gave the predictor a direct copy path from the source.

I'd value your view on presenting this as a measurement study with a negative result. Slides attached.

## Short email version

Subject: Thesis update and a call before the final presentation

Dear Dr. Etienne,

Thank you for the JEPA suggestion. I have tested it along with the rest of my proposal, and I would like to show you the results before the final presentation. Could we meet for 30 minutes at [option 1], [option 2] or [option 3]?

The short version:
- On real defects (Real-IAD, 5 categories), a defective source camera did not measurably change the target's anomaly score. All 28 effects were between -1.1% and +3.7% of the target-defect effect, smaller than the clean camera-swap noise, so the normal-prototype defence had nothing to fix.
- A material leak (19.1% of the defect signal) appeared only in a synthetic test where I gave the predictor a direct copy path from the source. The prototype predictor, which cannot copy, leaked 1.1%. But a control without the copy path leaked only 5.1%, below the 10% threshold I set in advance, so the defence was not shown to be needed.
- None of the three JEPA routes (JEPA adaptation of DINOv2, frozen I-JEPA ViT-H, a JEPA-style masked predictor) beat frozen DINOv2, including on 16 categories not used in development.

I also found that neither M2AD nor Real-IAD allows the exact same-part swap from the proposal. The slides are attached. I would especially value your view on presenting this as a measurement study with a negative main result.

[Keep or edit to match what you did: I used Claude Code, an AI coding assistant, for much of the implementation, the experiment runs and the write-ups.]

Best regards,
[Your name]

## Long version

Subject: Thesis update: semester results, the JEPA follow-up, and a short call before the final presentation

Dear Dr. Etienne,

Thank you for suggesting a JEPA-style predictor. I have now tested it, along with the rest of the plan from my proposal, and I would like to walk you through the results before the final presentation. Could we meet for 30 minutes at one of these times: [option 1], [option 2], [option 3]? I have attached the slides (16 main slides and 7 backup).

**In short:** on real defects, a defective source camera did not measurably change the target's anomaly score, so the normal-prototype defence had nothing to fix. A material leak appeared only in a synthetic test where I gave the predictor a direct copy path from the source. None of the JEPA variants beat frozen DINOv2.

**What I did this semester**

- **Proposal and literature review.** While verifying the references I found three citation errors (CrossJEPA, PAD, PADFormer) and three recent papers to add. The closest work, GLAD (Chen et al., 2026), studies normal cues from intact views leaking into anomalous regions. I found no prior work on the reverse case, a defective source changing a fixed target's score, although my screen was focused rather than systematic.
- **Data audit.** Neither M2AD nor Real-IAD has the same part captured clean and then defective, or repeated captures, so the exact swap from the proposal and a true re-capture noise floor are not possible on public data. Instead I swap which camera serves as the source among Real-IAD's five simultaneous views. Each model must first pass a validity gate (it must detect the target's own defect), and effects are compared with a clean camera-swap noise proxy.
- **Experiments.** The four methods from the proposal (single-view kNN, no-source predictor, unrestricted cross-view predictor, normal-prototype predictor) on frozen DINOv2 and I-JEPA. I registered each protocol and its decision rule before running it, and logged every run (416 runs, including the failed and stopped ones).

**Results** (95% paired bootstrap intervals over specimen ids)

1. **Real defects** (Real-IAD, 5 categories): every method passes the validity gate, and all 28 contamination effects lie between −1.1% and +3.7% of the target-defect effect, smaller than the clean camera-swap noise. The predictors respond to which part the source shows, but not to whether it shows a defect.
2. **Synthetic copy path:** with the copy path, a defect loses 19.1% [18.2, 19.9] of its signal under the unrestricted predictor and 1.06% [0.90, 1.23] under the prototype predictor. But a control without the copy path loses only 5.1%, below the 10% threshold set in advance, so by that rule the main test of the defence could not be run. The prototype restriction also costs about 14% of the defect signal.
3. **JEPA, three routes:**
   - Adapting DINOv2 with a JEPA objective lowers image AUROC on audiojack from 0.868 to 0.773 (0.304 for the cross-view version).
   - Frozen I-JEPA ViT-H is not better, on 5 development and 16 untouched categories.
   - A JEPA-style masked predictor on DINOv2 features is not better, alone or fused with kNN.
   - One exploratory gain (+0.022 on audiojack) did not replicate on 6 new categories (−0.026 [−0.050, −0.008]).
   - JEPA-style adaptation for industrial anomaly detection also already exists (EPAR, accepted at WACV 2027), so it would not be new on its own.
4. **Baseline:** single-view kNN on frozen DINOv2 was never beaten under the rules set in advance.

**Questions for you**

1. Is it acceptable to present this as a measurement study with a negative main result, rather than as a method that wins?
2. For further work, which would be more useful: capturing my own clean and defective images of the same parts (for the exact swap and a real noise floor), or testing a higher-capacity cross-view model?
3. Is any part of this worth writing up for a workshop?

All numbers come from saved run outputs and can be regenerated from the repository, which I can share.

[Keep or edit to match what you did: I used Claude Code, an AI coding assistant, for much of the implementation, the experiment runs and the write-ups.]

Best regards,
[Your name]
