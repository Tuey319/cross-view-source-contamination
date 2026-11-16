# Design draft: a predictor that can leak (protocol B1)

Date 2026-11-16. Status: **approved by the user 2026-11-16 ("we should also do this") with the proposed thresholds; not yet built.**

## Why

R1, R2 and S1 found almost no source contamination. In S1, even a near-copy source carrying the same synthetic defect, with predictors trained on such pairs, hid only 0.3% of the target-defect effect. The proposed normal-prototype defence therefore never faced material leakage, so whether it *works* is untested. B builds a predictor that leaks on purpose and asks whether the prototype restriction removes the leak and at what cost.

## Why the current predictor does not leak (hypothesis, from the code)

The R1 predictor's queries are learned position plus camera embeddings that never see source content at the matching position. All source information enters through cross-attention, followed by a 384-wide, 4-layer decoder trained only on normal targets. That is a strong normal prior: nothing makes copying a *local* source feature cheaper than predicting the normal mean.

## Proposed change (one variable)

**Position-matched residual queries:** query at grid position p = position + camera embedding + W·source_token[p'], where p' is the source position. The output is a residual on top of the projected source token: pred[p] = U·source_token[p'] + decoder(...).
- In S1 (self-copy source), p' = p is approximately correct (shift ±5%, rotation ±8°), so the predictor can copy the defect directly. That is the leaky condition.
- For real camera pairs, p' = p is not a correspondence, so little leakage is expected. This is reported as a check that the leak needs alignment.

Arms (S1 protocol unchanged otherwise; stress-trained on self-copy sources, seeds 0 to 2):

| Arm | Predictor |
|---|---|
| L-unrestricted | residual queries, output = free regression |
| L-prototype | residual queries, output = softmax over normal prototypes (k = 2048, as R1) |
| (references) | R1 S-unrestricted and S-prototype from S1 |

Endpoints as in S1: TDE, SUP, SR = SUP / TDE and FAS.
- **Instrument check B1:** L-unrestricted's SR interval must lie above 0.10, i.e. it must hide at least 10% of the defect. Otherwise B1 reports "could not induce material leakage" and stops.
- **H1-B:** SR(L-prototype) − SR(L-unrestricted) < 0, with the interval below 0, and a practical-size threshold registered in advance: a reduction of at least half of L-unrestricted's SR.
- **Cost:** image AUROC on physical defects with the own-camera source and with no source.

## Open choices for the user

1. The 10% instrument threshold and the "at least half" practical threshold (proposed as above).
2. Whether to also run B1 on the best J1 encoder (if JEPA wins) or only on frozen DINOv2 (proposed: frozen DINOv2 first, as S1).

## Cost

About 6 trainings of about 18 min plus scoring, roughly 2.5 h, after J1 frees the GPU.
