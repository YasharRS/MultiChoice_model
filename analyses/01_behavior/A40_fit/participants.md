# How well did one fitted network describe individual observers?

[Fit overview](README.md) · [Participant profiles](files/participants_profiles.csv) · [Condition breakdown](files/participants_cells.csv) · [Image ranks](files/participants_images.csv) · [Code](participants.py)

For each of 20 observers, we compared the same R10 predictions with the average for the other 19 observers. We use **LOPO** for this leave-one-participant-out human benchmark. Only the human reference excludes the target person. The fitted model used information from the cohort. The comparison measures agreement within this sample and cannot establish performance for new participants.

## Individual profiles across the 35 conditions

Each person contributed a profile across 15 three-choice or 20 four-choice conditions. We averaged the absolute differences across conditions for each person, then averaged those errors across the 20 people. Smaller values indicate closer agreement. Each task has its own units and people. The results below use all available eligible observations.

| Task and outcome | Wang MAE | LOPO MAE | Wang minus LOPO [95% interval] | Lower Wang error, out of 20 |
|---|---:|---:|---:|---:|
| Three, accuracy (pp) | 14.64 | 13.92 | +0.72 [−1.04, 2.10] | 6 |
| Three, departure (ms) | 207.17 | 214.88 | −7.71 [−33.61, 11.44] | 16 |
| Three, confidence (points) | 14.72 | 13.53 | +1.18 [−1.50, 2.40] | 7 |
| Four, accuracy (pp) | 10.27 | 10.12 | +0.15 [−2.12, 1.90] | 5 |
| Four, departure (ms) | 149.03 | 151.09 | −2.06 [−25.84, 16.71] | 9 |
| Four, confidence (points) | 13.42 | 13.70 | −0.28 [−2.69, 1.82] | 11 |

The raw error contrasts have intervals spanning zero for all six comparisons. This does not establish equivalence. The absolute errors here concern deviations from an individual, which can be large even when a group mean is close.

**How much does a person’s overall response level matter?** Subtracting the mean of each profile before comparing shapes reduced Wang’s departure MAE from 207.17 to 69.01 ms with three choices and from 149.03 to 57.24 ms with four. Centering uses the target person’s own outcomes and describes the pattern across conditions. It supplies no prospective time correction.

| Task and outcome after profile centering | Wang MAE | LOPO MAE | Wang minus LOPO [95% interval] | Lower LOPO error, out of 20 |
|---|---:|---:|---:|---:|
| Three, accuracy (pp) | 9.98 | 9.02 | +0.96 [−0.06, 1.45] | 15 |
| Three, departure (ms) | 69.01 | 65.40 | +3.62 [−6.65, 9.92] | 12 |
| Three, confidence (points) | 8.54 | 5.84 | +2.70 [1.00, 4.15] | 16 |
| Four, accuracy (pp) | 8.04 | 7.40 | +0.64 [−0.54, 1.53] | 13 |
| Four, departure (ms) | 57.24 | 55.50 | +1.74 [−9.45, 6.58] | 11 |
| Four, confidence (points) | 6.27 | 5.38 | +0.89 [0.26, 1.29] | 16 |

**Confidence varied more like the other observers’ profiles.** After centering, the human reference yielded lower confidence errors for 16 of 20 people in each task. The pattern persisted on shared images with equal image weighting. Under that restriction the excess Wang MAE for confidence was 2.57 [0.94, 3.93] and 0.94 [0.32, 1.35] points. Some four-choice confidence cells retained as few as four images in this sensitivity analysis.

## Which images elicited similar responses?

We reproduced [A12](../A12_lopo/analysis.md) using the images with a valid observation from all 20 people and at least one eligible Wang value for that endpoint. We computed each participant’s Spearman correlation with the R10 image means and with the corresponding means for the other 19 people, then averaged correlations across participants. Higher values indicate closer agreement. The centered comparison removes the corresponding category-by-replacement mean from each image series **before ranking across images**. This differs from subtracting a single grand mean from a condition profile.

| Task and outcome | Shared images | Raw Wang / LOPO | Within condition Wang / LOPO | Centered difference [95% interval] |
|---|---:|---:|---:|---:|
| Three, accuracy | 525 | 0.045 / 0.302 | 0.036 / 0.206 | −0.170 [−0.236, −0.071] |
| Three, departure | 521 | 0.105 / 0.205 | 0.049 / 0.122 | −0.073 [−0.136, 0.014] |
| Three, confidence | 405 | 0.115 / 0.406 | 0.018 / 0.252 | −0.235 [−0.301, −0.113] |
| Four, accuracy | 648 | 0.201 / 0.388 | 0.228 / 0.286 | −0.059 [−0.194, 0.013] |
| Four, departure | 639 | 0.150 / 0.276 | 0.107 / 0.176 | −0.069 [−0.120, 0.025] |
| Four, confidence | 516 | 0.134 / 0.372 | 0.124 / 0.324 | −0.201 [−0.258, −0.094] |

Within conditions, the human reference agreed more closely with individual confidence ratings for all 20 people with three choices and 19 with four. The three-choice image assignment has [documented uncertainty](../../06_audits/A24_order/order.md). Small exchanges within category could affect image-level agreement. Distinct observers and simulations also have different sample sizes, so the human reference should not be interpreted as a biological ceiling.

## Estimation and checks

- The available-observation analysis uses each person’s DT3 accuracy and cursor-departure means, and C1-screened confidence means. LOPO weights the other 19 participants equally within a condition. Wang uses the frozen pooled [A06](../A06_r10/analysis.md) cell estimates. Its unresolved paths count as incorrect and have no departure time. Confidence uses the frozen valid C1 mask. The shared-image analysis averages Wang paths within each eligible image before averaging images within a condition.
- The profile table reports 10,000 participant bootstrap draws per task with seeds 40093 and 40094. Each draw samples 20 people with replacement and keeps each person’s whole profile. The reference excludes all copies of the target identity. The draw weights each target’s error difference by its sampled multiplicity. Percentiles are conditional on the observed images, screens and fixed Wang predictions. The 95% intervals are pointwise and exploratory.
- The image table recomputes all 12 A12 point contrasts and checks them to absolute tolerance 1e−10. Its interval columns reproduce the [archived A12 intervals](../A12_lopo/files/image_agreement_summary.csv), whose 2,000 crossed draws resampled participants and objects within category while holding Wang image means and eligible image sets fixed. These are different from the participant-only profile intervals.
- Model latency plus the frozen offset gives cursor departure in seconds. Profile errors use milliseconds. Rank correlations use average ranks for ties. We preserve A12’s binary accuracy and seconds for image ranks. Rounding the image values to ten decimal places after any centering changed no mean rank correlation by as much as 0.0001. The profile table uses ten-decimal rounding for ranks only. Uniform shifts leave profile ranks unchanged. The participant counters use a numerical tie tolerance of 1e−10.
- The [cell table](files/participants_cells.csv) reports equally weighted participant means and standard deviations, the two MAEs and counts of lower errors. Its participant means can differ slightly from pooled trial averages. No individual rows are exported.

Run from this directory with assertions enabled. INPUT contains the two authorized DT3/C1 files used by [A36](../A36_human/README.md).

```sh
python -B participants.py --data-dir INPUT --out rebuild
```
