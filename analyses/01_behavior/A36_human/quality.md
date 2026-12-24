# Human screening, presentation order and variation across participants

**Accuracy increased and cursor departure became faster from block 1 to block 3 in both tasks.** Shared image orders matter. Giving each distinct order equal weight reduced the estimated accuracy increase from 8.03 to 5.21 percentage points for three choices and from 4.41 to 2.98 for four.

## Screening and measurement quality

The selected cohort included 20 participants per task. All original choice, departure, click and confidence values were present. The audited pre-screen CSV matched its registered digest. Reconstructing the masks from those values reproduced both retained trial sets exactly. All 35 human condition means and standard errors for each of the three outcomes matched the A24 audit, as did the 24 previously reported order contrasts.

| Count | Three choices | Four choices |
|---|---:|---:|
| Selected trials before screening | 10,800 | 14,400 |
| Whole trials excluded by DT3 | 15 | 76 |
| Trials retained for accuracy and departure | 10,785 | 14,324 |
| Departures below 100 ms retained | 159 (1.47%) | 206 (1.44%) |
| Images eligible for confidence | 418 of 540 | 558 of 720 |
| Further confidence reports masked | 2,435 | 3,207 |
| Confidence reports retained | 8,350 | 11,117 |

DT3 removes a trial if log departure time exceeds that participant’s upper quartile plus three interquartile ranges within the task. C1 ranks images by the variance of original confidence scores across participants and excludes the highest 22.5% from confidence estimates, rounding the quota half up. Short departures remain in the primary data. The counts below 100 ms describe the lower tail and cannot establish whether those responses were anticipatory.

## Variation across participants

Each entry gives the median and interquartile range of 20 participant means across their own eligible trials. These distributions describe differences between people. The main condition estimates use the original outcome-specific weighting.

| Participant measure | Three choices | Four choices |
|---|---:|---:|
| Accuracy (%) | 58.6 [47.4, 66.5] | 86.7 [79.8, 91.9] |
| Departure time (ms) | 665 [477, 834] | 533 [417, 630] |
| Confidence (0–100) | 71.1 [67.3, 77.0] | 83.7 [76.3, 89.6] |

## Changes within a session

For each participant and outcome, the comparison gave equal weight to category and replacement combinations present in both segments. It then averaged participants equally. The half-block comparison pools the same half of each of the three blocks. Confidence uses C1-eligible reports. Brackets in this table give exploratory 95% percentile intervals from 20,000 paired participant bootstrap samples per task, with fixed screens and observed schedules. Intervals are pointwise and do not include uncertainty over new image orders.

| Later minus earlier | Three choices | Four choices |
|---|---:|---:|
| Block 3 minus block 1, accuracy (pp) | +8.03 [4.90, 11.08] | +4.41 [2.04, 6.61] |
| Block 3 minus block 1, departure (ms) | −116.3 [−215.0, −20.5] | −160.7 [−265.8, −78.5] |
| Block 3 minus block 1, confidence (points) | +2.94 [−2.33, 8.48] | +3.56 [1.10, 5.89] |
| Second half minus first, accuracy (pp) | −1.56 [−3.09, −0.002] | +3.26 [2.07, 4.47] |
| Second half minus first, departure (ms) | −28.9 [−70.5, 21.7] | −59.4 [−97.5, −29.9] |
| Second half minus first, confidence (points) | −1.99 [−3.85, −0.23] | −0.10 [−1.55, 1.37] |

The short-term and across-block patterns differ, especially for three-choice accuracy, where the half-block interval ends very close to zero. There were only 10 distinct image sequences for three choices and 12 for four, despite 20 distinct choice streams in each task. The order sensitivity gives each sequence equal weight after averaging its participants. The data cannot separate practice, fatigue, order and image composition. In the three-choice task, worksheet-based assignment of 10,260 trials leaves possible exchanges of images within a category.

The separate four-choice display-timing checks in A16 cover only 18 participants with logs. No additional timing exclusions were applied here.
