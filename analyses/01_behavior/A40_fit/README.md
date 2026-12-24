# Human behavior and the frozen Wang fit

[Eight-page illustrated report](files/fit.pdf) · [All 35 conditions](files/fit_cells.csv) · [Intervals and tests](files/cell_intervals.csv) · [Methods and reproduction](methods.md) · [Complete evidence register](analysis.md)

**Wang followed the broad decline in accuracy, but agreement depended on what we compared.** In the three-choice task the mean departure times differed by just 0.34 ms. People slowed by 171.89 ms from the least to the most degraded images, while Wang slowed by 46.25 ms. The four-choice model tracked the average confidence decline more closely, yet assigned high confidence to many errors. Image-level and individual comparisons revealed differences that the overall means concealed.

The analysis uses 10,785 and 14,324 screened human trials, 20 participants per task, 540 and 720 images, and all 5,400 and 7,200 R10 paths. The groups of 15 and 20 conditions each contain 36 images per condition. The network, readout, time offsets and confidence maps remain frozen. All results concern this fitted cohort and image set.

## 1 · Fit to the condition means

The primary outcomes are accuracy and cursor-departure time. Confidence is secondary. We computed errors separately in each category and replacement level before averaging over the 15 or 20 conditions. Signs throughout are **Wang minus human**. Accuracy differences are percentage points (pp).

| Choices | Outcome | Human mean | Wang mean | Mean absolute error | Reference margin | Rank correlation |
|---|---|---:|---:|---:|---:|---:|
| 3 | Accuracy (%) | 58.01 | 61.83 | 5.12 pp | 8.14 pp | 0.752 |
| 3 | Departure (ms) | 678.49 | 678.15 | 48.20 | 156.62 | 0.693 |
| 3 | Confidence (points) | 66.78 | 70.78 | 7.15 | 9.07 | 0.811 |
| 4 | Accuracy (%) | 83.92 | 83.38 | 3.61 pp | 6.14 pp | 0.916 |
| 4 | Departure (ms) | 533.56 | 548.28 | 33.17 | 104.54 | 0.821 |
| 4 | Confidence (points) | 76.88 | 78.29 | 4.29 | 8.71 | 0.800 |

![Accuracy, cursor departure and confidence across five replacement levels. Bars show one SEM across 20 participants or ten repeats.](files/profiles.svg)

| Change from 68% to 92% replacement | Three choices, Wang minus human [95% interval] | Four choices, Wang minus human [95% interval] |
|---|---:|---:|
| Accuracy (pp) | +0.98 [−4.61, 5.86] | −5.76 [−10.40, −0.57] |
| Departure (ms) | −125.64 [−207.11, −55.48] | −46.52 [−111.82, 7.95] |
| Confidence (points) | +18.31 [12.39, 23.73] | +1.68 [−2.40, 5.73] |

These are differences in changes, with categories equally weighted. Intervals resample observers and repeats independently while keeping images fixed. They are pointwise and exploratory. A near-zero change difference can coexist with systematic errors in particular categories.

[Fit metrics](files/fit_summary.csv) · [Means and SEMs](files/profiles.csv) · [Task and category changes](files/changes.csv) · [Original Figure 3](../A01_figure3/figure3.md)

## 2 · Where the discrepancies occurred

![Signed model errors for every condition, with teal for positive and rust for negative differences](files/residuals.svg)

- **Accuracy.** The largest three-choice error was cow at 80% (+18.75 pp). At the same level Wang exceeded human accuracy by less than half a point for dog and horse. The largest four-choice error was pear at 86% (−9.48 pp).
- **Departure.** At 80% with three choices, Wang departed 45.94 ms earlier for cow, 10.73 ms earlier for dog and 58.57 ms later for horse. The average gap was +0.63 ms, and the mean absolute gap was 38.41 ms. The largest individual time errors were cow at 92% (−103.69 ms) and four-choice cup at 92% (−99.35 ms).
- **Confidence.** At 92% three-choice replacement, Wang exceeded the observed means for cow, dog and horse by 17.25, 20.16 and 14.66 points. Four-choice gaps at the same level ranged from −9.39 for car to +12.86 for cup.

The original diagnostic compares participant and repeat means using Welch tests, with Holm correction across both primary outcomes within each task. Three accuracy differences survived that correction at 0.05, namely three-choice cow at 74% and 80%, and four-choice pear at 68%. These tests use equal unit means. The [condition estimates](files/cell_intervals.csv) also give pooled differences and separate pointwise and simultaneous bootstrap intervals. The tests serve different comparisons. A large numerical gap can have a wide interval.

## 3 · What the fit criteria can establish

![Reference margins, comparison predictors and squared-error decomposition](files/diagnostics.svg)

Both primary point errors were below their task margins. **Two qualifications matter for the three-choice result.** The 95th percentile of accuracy MAE with images fixed was 8.54 pp, above the 8.14 pp margin. In repeat ten, 395 of 418 C1 paths supplied confidence (94.50%), below the required 95%. All ten repeats are retained. The [original acceptance record](../A06_r10/analysis.md) distinguishes the unmet three-choice rule from the accepted four-choice run.

| Accuracy MAE (pp) | Three choices | Four choices |
|---|---:|---:|
| Point estimate | 5.12 | 3.61 |
| 95th percentile, fixed images | 8.54 | 5.65 |
| 95th percentile, also resampling objects | 12.80 | 8.59 |

Object sensitivity keeps all views and degraded versions of an object together. The larger upper estimates show sensitivity to the composition of this stimulus set. They are exploratory. The original margins and acceptance decisions remain fixed.

**Error structure.** Variation with replacement level alone accounted for 67.6% of squared three-choice timing error and 56.9% of squared confidence error. With four choices, category differences alone accounted for 60.6% and 60.0%. The category-by-level interaction accounted for 42.8% and 45.1% of squared accuracy error. These are arithmetic components of the observed discrepancies.

**Benchmark sensitivity.** A constant prediction equal to the median human cell time gave MAEs of 56.64 and 52.38 ms, both below their reference margins. Predicting a cell from human means for the other categories at its replacement level met all six references. These simple predictors use information from the same participants. The errors alone cannot identify which neural mechanism produced the data.

[Frozen configuration](files/configuration.csv) · [Repeat checks](files/sensitivity.csv) · [Reference predictors](files/benchmarks.csv) · [Error components](files/residual_components.csv) · [Earlier statistical audit](../../06_audits/A28_uncertainty/statistics.md)

## 4 · Responses, timeouts and wrong alternatives

![Accuracy differences under two denominators, timeouts and distances between full response distributions](files/choices.svg)

The primary analysis includes timeouts as incorrect. Restricting accuracy to responses selects a different set of paths. At 92% replacement the two definitions give the following results, averaging category percentages equally.

| Choices | Human accuracy | Wang, all paths | Wang, resolved | Unresolved | Gap, all paths | Gap, resolved |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 43.06% | 45.19% | 50.91% | 115 / 1,080 | +2.13 pp | +7.85 pp |
| 4 | 65.09% | 61.32% | 72.56% | 211 / 1,440 | −3.77 pp | +7.47 pp |

Pooling the 883 correct four-choice paths among 1,229 responses instead gives 71.85%. Nine four-choice images at 92% never elicited a response. Restricting to shared images and weighting images equally within category gave a gap of +5.54 pp. None of these comparisons imputes a response to a timeout.

The mean total variation between human and model choice distributions was 10.44 and 9.83 pp. This distance includes each named rival and a separate unresolved outcome. At four-choice cow, 92%, the accuracy gap was −3.69 pp but the distribution distance was 30.28 pp. Of 109 timeouts, 105 never passed the rate test and four fell short of the dwell requirement in [A39](../../05_neural/A39_wang/reader.md).

[All option shares](files/choice_shares.csv) · [Coverage, delays and exposure by condition](files/coverage.csv) · [Summary](files/coverage_summary.csv)

## 5 · Timing beyond the mean

![Departure quantiles, width of the central 80 percent and slow minus fast accuracy](files/timing.svg)

For correct responses, mean within-person widths from the 10th to the 90th percentile were 643 and 404 ms. The corresponding within-repeat widths were only 14 and 144 ms. Substantial differences remained for errors. The fitted time offset shifts the distribution without changing its width.

The three-choice gate and offset imply a minimum departure of 662.84 ms. Seven of 15 human means fell below that floor, imposing a minimum possible MAE of 20.63 ms with that mapping. Of 5,253 decisions, 3,704 occurred at the first permitted tick. Keeping ties intact left both extreme time quintiles available in only nine of 150 repeat–conditions, all horse at 92%. Panel E therefore shows an exploratory expected ordering of ties. With four choices, intact ties supported every cell. The average slowest-minus-fastest accuracy gap was −20.54 pp in humans and −3.68 pp in Wang.

[Timing methods and limitations](distributions.md) · [Quantiles](files/distributions_timing.csv) · [Intact and redistributed ties](files/distributions_gaps.csv)

## 6 · Confidence on correct choices and errors

![Confidence by outcome, discrimination and coverage](files/confidence.svg)

| Choices | Correct, human / Wang | Error, human / Wang | Within-condition AUROC2, human / Wang |
|---|---:|---:|---:|
| 3 | 75.50 / 74.65 | 57.92 / 67.01 | 0.629 / 0.621 |
| 4 | 82.28 / 81.72 | 51.94 / 70.01 | 0.796 / 0.668 |

The model’s confidence on correct choices was close to the human average. On errors its scores were higher, particularly with four choices. Within four-choice conditions, the probability of assigning a higher confidence to a correct response than an error, giving ties half credit, differed by −0.128 [−0.171, −0.076]. The human and model samples contributing both outcomes differ. Removing the C1 restriction left a difference of −0.103. Confidence discrimination and calibration answer different questions.

At four-choice cup, 92%, a post hoc example, the human and model within-cell scores were 0.708 and 0.341. In the same condition, the slowest-minus-fastest accuracy gaps were −20.00 and +70.24 pp. The [Wang analysis](../../05_neural/A39_wang/README.md) found frequent changes in the leading population after an error in this task. A reported choice stays fixed. These observations motivate a separate investigation of timing and confidence, without establishing causality.

[Outcome contrasts](files/distributions_confidence.csv) · [AUROC2](files/distributions_auc.csv) · [Cell coverage](files/distributions_cells.csv)

## 7 · Agreement on individual images

![Image rank correlations, response concentration and Brier scores](files/images.svg)

We removed each series’ category-by-replacement means before ranking individual images. The resulting Spearman correlations are small compared with the corresponding condition correlations.

| Outcome | Three choices [95% object interval] | Four choices [95% object interval] |
|---|---:|---:|
| Accuracy | −0.004 [−0.121, 0.118] | 0.265 [0.153, 0.354] |
| Departure | 0.105 [0.010, 0.190] | 0.231 [0.127, 0.325] |
| Confidence | 0.019 [−0.093, 0.116] | 0.200 [0.082, 0.344] |

Across repeated presentations of one image, Wang placed an average 94.61% and 94.92% of its probability on its most frequent named choice. People placed 60.83% and 84.66%. With equal image weights, the Wang Brier scores were 1.062 and 0.489 against 0.667 and 0.750 for uniform choice. Lower is better. The other-observer and other-image human references both scored better than Wang in all 35 cells. Some three-choice images may have been exchanged within category during assignment. Excluding the known conflicting schedule left the centered accuracy correlation near zero.

[Matched images and assignment limits](images.md) · [Ranks by condition](files/images_cells.csv) · [Choice scores](files/images_choices.csv)

## 8 · Agreement with individual observers

![Individual-level image agreement and comparison with the other 19 observers](files/participants.svg)

We compared R10 and the other 19 observers with each individual. Only the human reference excludes the person being evaluated. On the raw condition profiles, all six intervals for differences in MAE included zero. After removing each profile’s overall mean, the other observers tracked the pattern of confidence better for 16 of 20 people per task. Wang’s excess confidence MAE was +2.70 [1.00, 4.15] and +0.89 [0.26, 1.29] points. Restricting to shared images preserved this pattern.

[Individual comparisons and resampling](participants.md) · [Profile estimates](files/participants_profiles.csv) · [Image agreement](files/participants_images.csv)

## Implications for the manuscript

Report the condition means alongside the change in departure time, response coverage, error confidence and within-condition image agreement. Together they show which features of human behavior the fitted networks captured and where systematic differences remained. The tasks differ in images, category sets, network parameters and readout. These results describe fitted performance and cannot isolate the effect of choice count, demonstrate performance on new objects or people, or establish the necessity of recurrence.

[Human reference](../A36_human/README.md) · [Visual model](../../05_neural/A37_vision/README.md) · [Visual input](../../05_neural/A38_transfer/README.md) · [Wang dynamics](../../05_neural/A39_wang/README.md) · [All analyses](../../README.md)

[Integrated analysis · Tracing errors from Conv3 through Wang to behavior](../../05_neural/A41_origins/README.md)
