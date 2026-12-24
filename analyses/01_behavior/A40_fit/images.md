# Does Wang identify the same difficult images as people?

[Fit overview](README.md) · [Image ranks](files/images_ranks.csv) · [Each condition](files/images_cells.csv) · [Screens](files/images_sensitivity.csv) · [Choice scores](files/images_choices.csv) · [Intervals](files/images_choice_intervals.csv)

**Agreement depended on the task and the level of comparison.** After removing mean differences among conditions, the four-choice network retained modest agreement with people about the relative difficulty, departure times and confidence of individual images. In the three-choice task the corresponding accuracy and confidence correlations were near zero. Group means can agree even when different images drive the successes and errors.

## Matched images

Each image contributes one mean for people and one for Wang. The raw comparison ranks all matched images in a task. The centered comparison subtracts each source’s mean over the same matched images within each target category and replacement level, then ranks the pooled residuals. This second measure is a single correlation across all residuals. The [cell table](files/images_cells.csv) also reports separate correlations within each condition.

| Choices | Measure | Images | Raw Spearman | Centered Spearman [95% interval] | Image MAE |
|---|---|---:|---:|---:|---:|
| 3 | Accuracy | 540 | 0.105 | −0.004 [−0.121, 0.118] | 44.09 pp |
| 3 | Cursor departure | 536 | 0.278 | 0.105 [0.010, 0.190] | 105.17 ms |
| 3 | Confidence | 415 | 0.180 | 0.019 [−0.093, 0.116] | 15.65 points |
| 4 | Accuracy | 720 | 0.389 | 0.265 [0.153, 0.354] | 20.62 pp |
| 4 | Cursor departure | 710 | 0.372 | 0.231 [0.127, 0.325] | 95.75 ms |
| 4 | Confidence | 556 | 0.328 | 0.200 [0.082, 0.344] | 9.30 points |

Image MAE averages the absolute differences between the two raw image means. An accuracy difference is expressed in percentage points. The ten model repeats allow accuracy steps of ten points per image. Taking the absolute value after averaging an entire condition can hide errors of opposite signs on different images. The condition estimates also use endpoint-specific weights. The two MAEs therefore measure different aspects of fit.

### Support and sensitivity

- **Accuracy.** All DT3-screened human responses and all ten model paths enter. An unresolved path counts as incorrect. For choice probabilities it occupies a separate omission category.
- **Departure.** We use the first departure of the cursor for people. We add the frozen task offset to the neural latency, which starts 50 ms after the origin of the circuit clock. The analysis omits four and ten images with no model response. It averages the available paths for every other image.
- **Confidence.** C1 retains 418 and 558 images before requiring a defined model estimate. The common support is 415 and 556 images. At four-choice cow and 92% replacement, only seven images have a matched confidence score, with 51 contributing model paths. Individual cell associations with sparse support are highly uncertain.
- **Stricter coverage.** Requiring 20 eligible people and ten eligible paths leaves 525 and 648 accuracy images, 495 and 616 departure images, and 363 and 488 confidence images. The corresponding centered correlations are −0.001 and 0.256, 0.060 and 0.204, and 0.010 and 0.148. Changing support also changes the image mix.
- **Confidence without C1.** Keeping DT3 and all defined model confidence values gives centered correlations of −0.002 and 0.249 over 534 and 710 images. The primary and alternative estimates reproduce the [A10 checks](../../03_confidence/A10_images/analysis.md).
- **Three-choice schedules.** Excluding the one schedule for which alternate metadata conflicted leaves 10,245 human trials and produces centered correlations of 0.000, 0.105 and 0.035. This does not resolve possible exchanges of images within categories in the remaining worksheets. The [assignment audit](../../06_audits/A24_order/order.md) explains the uncertainty.

## Probabilities assigned to human choices

For each image, the frequencies of the ten Wang outcomes define probabilities over the named options and an omission. The Brier score is the sum of squared differences between these probabilities and a one-hot vector for the human response. It ranges from zero to two. Lower scores mean closer agreement with human choices. This score evaluates choice distributions, independently of the confidence scale.

| Equal weight per image | Three choices | Four choices |
|---|---:|---:|
| Wang Brier [95% interval] | 1.062 [0.997, 1.121] | 0.489 [0.427, 0.552] |
| Uniform across named options, zero omissions | 0.667 | 0.750 |
| Other people on the same image | 0.558 | 0.255 |
| Other 35 images in this condition, human frequencies | 0.560 | 0.272 |
| Expected Wang score after random pairing within condition | 1.057 | 0.518 |
| Wang with finite-repeat correction | 1.056 | 0.485 |
| Wang on images with ten resolved paths | 1.046 | 0.441 |
| Mean highest named-option share in Wang | 94.61% | 94.92% |
| Mean highest named-option share in humans | 60.83% | 84.66% |

The Wang score was lower than the uniform score in zero of 15 three-choice conditions and 16 of 20 four-choice conditions. The four exceptions were cow at 86% and cow, cup and pear at 92% replacement. Both human comparisons yielded lower scores than Wang in every condition. They use observations from this cohort and are descriptive benchmarks.

The top named option in Wang accounted for 33.79 [31.12, 36.33] percentage points more mass than in humans with three choices, and 10.26 [7.69, 12.66] points more with four. We leave omission mass in the denominator. A concentrated prediction receives a large penalty if people often choose alternatives. The [A25 audit](../../06_audits/A25_brier/analysis.md) examines whether reassigning options alone could close the gap.

When weighting human **responses** equally, Wang scored 1.06184 and 0.48769. Random pairing within the same condition gave expected scores of 1.05670 and 0.51685. The differences were +0.00514 and −0.02916. Each human observation is weighted inversely by its image's sample size in the equal-image analysis, so the two versions can differ. Both sets of estimates reproduce the [earlier comparator](../../06_audits/A25_brier/files/comparators.json) and [trial-weighted check](../../06_audits/A25_brier/files/brier.csv).

### Calculation details

For a model probability vector p and the empirical human vector h on one image, mean loss equals 1 − ‖h‖² + ‖p − h‖². The first term measures disagreement among human responses. The second measures squared distance between the distributions. Both components are in the choice table.

For the same-image human reference, each person’s response is compared with the other eligible people on that image. With n responses, its mean score is (n / (n − 1))² × (1 − ‖h‖²). The other-image reference averages the human vectors of the other 35 images within the condition, weighting each equally. Those images may contain responses from the same people. The random alignment calculation averages the score over all 36 possible model vectors for each image, including the original one. The sensitivity correction subtracts (1 − ‖p‖²) / 9 per image, the estimated variance contribution of ten independent draws at fixed probabilities.

### Uncertainty and reproduction

We sampled the original number of objects with replacement within each category, retaining all views, replacement levels and image means of a selected object together. There were 29 objects with three choices and 39 with four. The 4,000 draws used seeds 40053 and 40054. Each draw recomputed means within condition and reranked the residuals with average ranks for ties. Rounding to ten decimals before ranking eliminates numerical differences between analytically tied values. Confidence and departure retain only images with a defined mean in each source. The score intervals resample paired image contributions, holding the reference predictions fixed.

These pointwise percentile intervals describe sensitivity to object composition with people, repeat outputs, screening and the fitted model fixed. They differ from resampling people or model runs. The analysis does not estimate performance on an independent cohort or newly trained model. For comparisons to individual participants, see [A12](../A12_lopo/analysis.md).

Run [images.py](images.py) with the [A36 screened exports](../A36_human/README.md) in INPUT and the frozen repository arrays. No participant or image identifiers are written.

```sh
python -B images.py --data-dir INPUT --out rebuild
```
