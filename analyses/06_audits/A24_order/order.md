# Independent audit of human responses and presentation order

This report describes the checks at the time of the audit. Record A24 covers presentation order and screening. Record A25 covers choice probabilities.

**Main finding.** Reconstructing the behavioral measures from the original records reproduced the reported values at the stated precision. The main limitations were repeated presentation sequences, uncertainty about the three-choice confidence ring, and large changes in the set of images eligible for confidence analysis as degradation increased. This report contains aggregate results only.

## Reconstruction and verification

- File digests matched the archive inventory for 126 MATLAB response files and 42 presentation schedules. The audit recovered choice, category label, cursor-departure time, completion time and confidence for all 26,640 trials. It checked image names and replacement levels against 19 Excel worksheets and 23 MATLAB schedules. The archive index supplied the file identifiers and the original participant strata. Ranking with seed 0 and retaining 16 participants from one stratum and four from the other recovered the same 20 participants per task. Category names resolved the different codes for car and cow in the four-choice task.
- The audit recomputed both screens. The departure-time screen (DT3) excluded trials where a participant's log departure time exceeded the third quartile plus three interquartile ranges. The confidence screen (C1) excluded the 22.5% of images with the highest between-participant variance in the original confidence reports. Both sets of retained rows matched the final selections exactly. Of 10,800 and 14,400 selected trials, 10,785 and 14,324 contributed to choice and timing, and 8,350 and 11,117 contributed to confidence.
- All 105 means and 105 standard errors across the 35 category-by-replacement cells matched the fixed reference. The largest time difference was below 0.000001 ms. Accuracy and departure time pooled eligible trials within a cell. Confidence gave equal weight to participant means. The comparison used the stored model estimates without a new neural simulation.

| Task | Accuracy MAE (pp) | Departure MAE (ms) | Confidence MAE (points) | Human AUROC2 | Human within-cell AUROC2 |
|---|---:|---:|---:|---:|---:|
| Three choices | 5.122 | 48.204 | 7.154 | 0.674 | 0.629 |
| Four choices | 3.607 | 33.170 | 4.293 | 0.832 | 0.796 |

MAE denotes mean absolute error, and pp denotes percentage points. The type-2 area under the receiver operating characteristic curve (AUROC2) measures how well confidence distinguishes correct responses from errors. The calculation used average ranks for ties and weighted participants equally. For correct human responses, the mean difference between the 90th and 10th percentiles of departure time was 643.0 ms with three choices and 403.9 ms with four. All six discrimination estimates and four timing widths agreed with the [confidence summaries](../../../research/r10_review/confidence_AUROC2_summary.csv) and [timing summaries](../../../research/r10_review/timing_width_summary.csv) at the reported precision. With screening fixed, 20,000 participant bootstrap samples gave 95% percentile intervals of 0.645–0.701 and 0.780–0.872 for overall human AUROC2.

For four choices, the original values gave AUROC2 of 0.83166815, compared with 0.83167248 in the analysis output. Repeating the decimal conversion with `pd.to_numeric` in pandas 3.0.1 reproduced the entire discrepancy. Conversion changed 3,236 values by at most 1.4211 × 10⁻¹⁴, affecting tied ranks. Version 3.1.1 preserved the original values. Record the parser version when comparing these estimates.

## Sensitivity analyses

1. **Repeated orders.** Across 20 participants per task, the audit recovered only 10 distinct complete image sequences with three choices and 12 with four. The most common sequences occurred for six and seven participants, respectively. Weighting distinct sequences equally gave human AUROC2 of 0.670 and 0.814. A shared sequence alone does not establish duplicate participant data or a recording error. Practice and fatigue may covary with image identity. Future experiments should record each presentation order independently.
2. **Three-choice image alignment.** Worksheets supplied the order for 10,260 trials, leaving possible exchanges of images within a category. For the other 540 trials, an alternative worksheet disagreed with the MATLAB schedule on every filename and 371 labels. The selected MATLAB schedule matched the label sequence in the responses. Omitting the trials with conflicting metadata gave MAEs of 5.088 pp for accuracy, 49.817 ms for departure and 6.885 points for confidence. This audit did not independently repeat the pixel matching.
3. **Confidence eligibility.** From 68% to 92% replacement, C1 coverage fell from 100 to 56 of 108 images with three choices, and from 140 to 57 of 144 images with four. At 92% replacement in the four-choice task, 29.2% of incorrect and 45.0% of correct reports retained after DT3 were eligible for confidence analysis. Retaining DT3 but removing C1 gave human AUROC2 of 0.664 and 0.820. Some cell means changed by up to 4.43 and 8.35 confidence points, respectively. Estimating the variance mask without each participant in turn and then evaluating that participant gave 0.672 and 0.832. The small overall change leaves substantial differences in cell composition. This particular check did not estimate model confidence errors under the alternative screens. See A16 for the separate fixed-model sensitivity analysis.
4. **Display timing.** Of 12,960 four-choice trials with timestamps, 18 deviated from the target by more than half a frame in at least one phase. This tolerance was an exploratory choice. The 908 positive flags for image onset do not count trials with abnormal exposure duration. Applying the original screening rules to logged trials within tolerance gave MAEs of 3.383 pp, 34.985 ms and 4.119 points. The other 1,440 trials and the entire three-choice task lacked the logs needed for this check.
5. **Confidence-ring geometry.** In the inspected three-choice implementation, the angular origins for drawing the ring and scoring a click produced an effective 30° discrepancy. The colored region and click eligibility disagreed at 6,000 of 36,000 sampled angles. This is a geometric proportion. It does not estimate the fraction of affected trials. The software revision used for acquisition remains unknown. Any interpretation of three-choice confidence should acknowledge that uncertainty. Future checks should also verify a consistent fixation protocol across blocks before pooling them.

## Reproducibility and scope

The reconstruction passed with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.1 and pandas 3.0.1. Only the decimal-conversion check required pandas. Reproduction requires authorized access to the original response files, schedules and screened records. A24 contains aggregate cell estimates, eligibility counts, sensitivity scenarios and order contrasts. The checks did not test the original hardware, recover the acquisition revision or assess generalization to new participants.

## Independent check of individual choice predictions

A second pass read the MATLAB responses and matched image names and replacement fractions to the aggregate stimulus reference. It also checked source identifiers against the three- and four-choice model records. All 25,200 filename matches recovered the stored visual index. This establishes consistency with the available schedule. It cannot resolve uncertainty about the display sequence actually seen.

For each image, the ten model repeats supplied an empirical probability distribution over the named categories and nonresponse. The multiclass Brier score sums the squared differences between these probabilities and the indicator vector for the participant's choice. Each trial received equal weight. Lower scores indicate better agreement. The uniform reference assigned equal probability to the named categories and zero to nonresponse. The last column gives the exact expected score after permuting model predictions across the 36 images in the same category and replacement cell. This is a descriptive comparison without a significance test.

| Sample | Trials | Model Brier score | Uniform | Within-cell permutation |
|---|---:|---:|---:|---:|
| Three choices after DT3 | 10,785 | 1.06184 | 0.66667 | 1.05670 |
| Three choices, MATLAB schedule | 540 | 1.20689 | 0.66667 | 1.16027 |
| Three choices, Excel schedules | 10,245 | 1.05419 | 0.66667 | 1.05124 |
| Four choices before screening | 14,400 | 0.49176 | 0.75000 | 0.52120 |
| Four choices after DT3 | 14,324 | 0.48769 | 0.75000 | 0.51685 |

Both three-choice subgroups had higher error than the uniform reference. Reliance on Excel schedules alone cannot explain the poor scores. The MATLAB schedule covered one participant, so the effects of participant and schedule format cannot be separated. In the four-choice task, the model outperformed the uniform reference, and matching predictions to the correct images reduced error relative to permutation within cells. These comparisons describe ten-repeat empirical distributions. They do not measure exact model probabilities in the limit of infinitely many repeats.

## Repeated presentation orders and behavior across the session

The 20 schedule files in each task differed at the byte level. Nevertheless, 24 of 190 three-choice participant pairs and 23 of 190 four-choice pairs had identical sequences of image names. Category sequences also had only 10 and 12 distinct orders. **All 23 four-choice pairs with matching orders had identical random-mask pixel arrays in all three blocks.** Only one three-choice MATLAB schedule was available, precluding the same comparison. Each task had 20 distinct choice sequences and 20 distinct departure-time series.

After line-ending normalization, the inspected task code matched the archived reference. The historical generator sampled without replacement within each category and replacement level, then shuffled each block with `randperm`. Pixel scrambling used the same function. The generator neither set an explicit seed nor saved the random state. The task read the stored sequence without another shuffle. A common initial random state or schedule reuse could explain the observations. The acquisition version and the cause of repetition remain unknown. A revised generator records its state. Future data collection should verify the uniqueness of both orders and masks across schedules before testing.

For each participant, the audit compared the two session segments within each category and replacement cell. It averaged paired differences equally across cells represented in both segments, then equally across participants. Screening retained all paired cells except for four-choice confidence, where participants contributed 19 or 20. The half-block contrast pooled corresponding halves of all three blocks, using position within each block.

| Contrast after screening | Three-choice accuracy (pp) | Four-choice accuracy (pp) | Three-choice departure (ms) | Four-choice departure (ms) |
|---|---:|---:|---:|---:|
| Third block minus first | +8.03 | +4.41 | −116.33 | −160.68 |
| Second half minus first | −1.56 | +3.26 | −28.86 | −59.37 |

Accuracy was higher in the third block for 17 and 18 participants, respectively. Mean confidence rose by 2.94 and 3.56 points. Without screening, the third-minus-first block accuracy differences were 8.06 and 4.92 pp. These exploratory comparisons cannot separate differences in image composition, shared presentation order, practice and fatigue.
