# Human confidence and choice accuracy

**Participants reported higher confidence for correct choices at every replacement level in both tasks.** Even when comparisons were restricted to the same image category and replacement level, confidence distinguished correct from incorrect responses on average.

| Measure | Three choices | Four choices |
|---|---:|---:|
| C1 reports among DT3-retained trials | 8,350 / 10,785 | 11,117 / 14,324 |
| Overall AUROC2 | 0.674 [0.644, 0.703] | 0.832 [0.780, 0.872] |
| Within-condition AUROC2 | 0.629 [0.598, 0.658] | 0.796 [0.747, 0.836] |
| Participant–condition combinations with both outcomes | 299 / 300 | 312 / 400 |
| Mean confidence for correct choices and errors (0–100) | 75.50 and 57.92 | 82.28 and 51.94 |
| Paired confidence gap, correct minus error (points) | 17.59 [14.07, 21.04] | 30.34 [24.71, 35.78] |
| Accuracy in the lowest and highest confidence quintiles | 40.50% and 76.73% | 68.54% and 97.51% |

Accuracy rose across all five within-person confidence quintiles. In the three-choice task, the confidence gap narrowed from 15.23 points at 68% replacement to 8.23 at 92%. In the four-choice task, the corresponding gaps were 27.72 and 25.14 points. The overall gap pools each participant's trials separately by outcome. Correct responses and errors occur at different frequencies across conditions, so this gap can exceed the individual level-specific gaps.

AUROC2 estimates the probability that a participant rates a correct choice above an error, counting ties as half. We averaged each person's estimable category-by-replacement values before averaging across 20 participants. Fewer errors limited this comparison in the four-choice task. Only three participants made both correct and incorrect responses to car images at 68% replacement. The tasks differ in categories and accuracy, so their AUROC2 difference cannot be attributed to the number of choices alone. These measures assess discrimination, leaving probability calibration untested.

The primary analysis used the fixed C1 image screen on DT3-retained trials. Before applying C1, overall AUROC2 was 0.664 and 0.820, respectively. Confidence quintiles kept tied scores together. Brackets show pointwise 95% percentile intervals from 4,000 whole-participant bootstrap draws, conditional on the images and screens. The AUROC2 estimates and intervals reproduce A09. The overall paired confidence gaps reproduce A13.

## How much did C1 change the estimates?

We held DT3 fixed and recomputed participant means within each condition before and after C1. Averaging category means equally gives the following comparison.

| Task | Images retained at 68% and 92% | Change in confidence, DT3 alone | Change in confidence, DT3 and C1 |
|---|---:|---:|---:|
| Three choices | 100/108 and 56/108 | −30.61 | −32.37 |
| Four choices | 140/144 and 57/144 | −24.03 | −19.12 |

At 92% replacement in the four-choice task, C1 retained 290 of 994 errors (29.2%) and 834 of 1,854 correct responses (45.0%). Mean confidence rose from 58.48 to 63.70 after screening at this level. C1 selects images by variability across people and changes which observations contribute. Differences in absolute confidence deserve caution even though the downward trend persisted without C1.

The [earlier implementation audit](../../06_audits/A24_order/order.md) found a 30° offset between the drawn and scored confidence ring in the three-choice code it inspected. The version used at acquisition is unknown. We retained the recorded scores and cannot estimate the fraction of affected responses from that observation.

[C1 sensitivity](files/confidence_sensitivity.csv) · [AUROC2](files/auroc2.csv) · [Participant counts by condition](files/cell_support.csv) · [Confidence by outcome](files/confidence_gap.csv) · [Accuracy by confidence](files/accuracy_by_confidence.csv)
