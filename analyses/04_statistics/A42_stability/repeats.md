# How much depended on the ten recorded repeats?

[Overview](README.md) · [Task summaries](files/repeats_summary.csv) · [Conditions](files/repeats_cells.csv) · [Replacement levels](files/repeats_levels.csv) · [Leave one out](files/repeats_drop.csv) · [Image scores](files/repeats_brier.csv)

**All 1,023 nonempty subsets of repeats in each task kept the three task-wide mean absolute errors below their numerical references.** Every subset also showed less slowing in Wang than in humans as replacement increased from 68% to 92%. Local comparisons were more sensitive. In four-choice cow at 92%, the signed departure difference ranged from −38.30 to +17.11 ms across five-repeat subsets.

We retained all ten repeats for the primary estimate. We varied only which recorded repeats contributed to a diagnostic comparison. For each subset we pooled the original paths within condition using the [A40 definitions](../../01_behavior/A40_fit/methods.md). Accuracy includes timeouts as incorrect. Departure uses resolved paths and the fixed time offset. Confidence uses defined C1 scores. We kept the human estimates, images, model, readout and mapping fixed.

## Fit to the same people

Ranges are observed minima and maxima across all subset sizes, each computed using the full set of conditions. Accuracy is in percentage points (pp), departure in ms and confidence in points.

| Choices | Outcome | Full ten MAE | Across all subsets | Numerical reference |
|---|---|---:|---:|---:|
| 3 | Accuracy | 5.12 | 4.37–6.12 | 8.14 |
| 3 | Departure | 48.20 | 46.96–49.49 | 156.62 |
| 3 | Confidence | 7.15 | 6.84–7.34 | 9.07 |
| 4 | Accuracy | 3.61 | 3.31–4.39 | 6.14 |
| 4 | Departure | 33.17 | 31.23–37.53 | 104.54 |
| 4 | Confidence | 4.29 | 3.77–4.98 | 8.71 |

The references apply to the MAE over all 15 or 20 conditions, weighted equally. Confidence is secondary. These comparisons hold people and stimuli fixed. The [A40 participant and object intervals](../../01_behavior/A40_fit/files/fit_summary.csv) address other sources of variability and can extend beyond these references.

With three choices, the mean signed departure gap ranged from −2.69 to +1.79 ms. Yet the deficit in slowing was 116.63–133.46 ms. The corresponding four-choice deficit was 23.91–57.51 ms. In four choices Wang also lost 3.61–7.77 pp more accuracy than people between the endpoints. The three-choice accuracy contrast could change sign. Changes use the difference between the 92% and 68% means after averaging the categories at each level.

## How well did disjoint halves agree?

There are 252 ways to select five of ten repeats and 126 unordered splits into two disjoint halves. Within each split we calculated the mean absolute difference between the two model estimates across cells and the Spearman correlation of their cell ranks. The table averages these quantities over splits. The last column counts cells whose Wang minus human difference kept the full estimate’s sign in every half.

| Choices | Outcome | Distance between halves | Rank correlation | Signs retained |
|---|---|---:|---:|---:|
| 3 | Accuracy | 1.05 pp | 0.981 | 10/15 |
| 3 | Departure | 1.57 ms | 0.965 | 15/15 |
| 3 | Confidence | 0.42 points | 0.982 | 15/15 |
| 4 | Accuracy | 0.98 pp | 0.976 | 16/20 |
| 4 | Departure | 3.29 ms | 0.990 | 17/20 |
| 4 | Confidence | 0.63 points | 0.982 | 19/20 |

The four-choice cow departure gap at 92% was positive in 59 halves and negative in 193. Its ten-repeat estimate was −9.60 ms. For the category average at that level all halves gave a negative gap, from −17.00 to −1.77 ms. The three four-choice time differences that changed sign all concerned cow, at 80%, 86% and 92%. The confidence difference for cow at 92% stayed positive but ranged from +2.51 to +9.92 points, with as few as 22 scored paths in a half.

The direction of 85 of 105 cell differences was retained by every single repeat, 92 by every half and 104 by every set of nine repeats. The one nine-repeat exception was car accuracy at 92% in four choices. Excluding repeat two moved its gap from +0.91 to −0.04 pp. The sign diagnostic treats magnitudes below 10⁻⁹ as ties. It measures direction only. A small shift close to zero can reverse a sign.

## Coverage and repeat ten

Every subset had a defined estimate in every cell. Among single repeats the minimum resolved counts per cell were 28 and 23. The corresponding C1 score counts were 13 and four. A positive count alone says little about precision.

Three-choice repeat ten supplied 395 scores for 418 C1 paths (94.50%), below the 95% per-repeat requirement. Pooled coverage was 95.79% and would have been 95.93% without this repeat. Omitting it raised the three MAEs by 0.0885 pp, 0.0239 ms and 0.0278 points, with no cell sign changes. The original guard still failed. The [recorded acceptance results](../../01_behavior/A40_fit/files/configuration.csv) remain unchanged. The omission table is a diagnostic with repeat numbers starting at one.

## Choice probabilities and finite repeats

For each image we used the empirical frequencies over named choices and timeout. The Brier score compares that vector with each eligible human choice, then averages first within image and then equally across images. Lower is better. In all 1,023 three-choice subsets the score exceeded both the uniform named-choice score and the expected score under random pairing of whole model vectors with images in the same condition. In all 1,023 four-choice subsets it fell below both. At ten repeats the differences from expected random pairing were +0.0051 and −0.0293. These small differences are conditional on the existing image assignments. [A40](../../01_behavior/A40_fit/images.md) describes object uncertainty and the three-choice schedule limitation.

| Choices | One repeat, mean | Five repeats, mean | Ten repeats | Ten, corrected |
|---|---:|---:|---:|---:|
| 3 | 1.1139 | 1.0676 | 1.0619 | 1.0561 |
| 4 | 0.5250 | 0.4931 | 0.4891 | 0.4852 |

Let V be the image mean of one minus the sum of squared outcome frequencies using all ten repeats. At subset size n, the exact mean raw score exceeds the ten-repeat score by V × (10 − n) / (9n). This follows from the variance of a sample mean drawn without replacement. We verified the identity at every size. For n ≥ 2 the [A40 correction](../../01_behavior/A40_fit/files/images_choices.csv) subtracts the corresponding subset dispersion divided by n − 1. Its mean across all subsets of a given size equals the corrected ten-repeat estimate by construction. Interpreting the correction as an estimate of performance with infinitely many repeats requires independent identically distributed repeats conditional on each image.

## Reading and reproducing the tables

At size n every subset has equal weight. The cell, level and task tables report ranges across the same subsets. The support columns count model paths contributing to each estimate. In the task table, distance to the full result involves shared repeats. It necessarily falls to zero at ten. The disjoint comparisons instead pair each subset with its complement of size 10 − n, leaving those columns blank at ten. Symmetric comparisons at five count each split twice with identical values. The pair count reports 126 distinct splits. All correlations use average ranks for ties. These ranges describe sensitivity within one archive. The subsets overlap and cannot supply independent replicates, population confidence intervals or a minimum sample size for a future study.

Run [repeats.py](repeats.py) with the authorized screened human exports in INPUT. The script checks the ten-repeat estimates, single-repeat MAEs, coverage, endpoint changes and full image scores against A40.

```sh
python -B repeats.py --data-dir INPUT --out rebuild
```
