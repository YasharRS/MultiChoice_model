# Sensitivity to the sample of objects, people and circuit repeats

[Overview](README.md) · [Task estimates](files/sampling_summary.csv) · [Both primary margins](files/sampling_joint.csv) · [All 35 conditions](files/sampling_cells.csv) · [Single omissions](files/sampling_influence.csv) · [Reduced grids](files/sampling_omissions.csv) · [Code](sampling.py)

**Resampling objects produced the largest typical changes in the accuracy gap in all 35 conditions. Resampling participants produced the largest changes in the departure gap in all 35.** For confidence, participants ranked first in 24 conditions and objects in 11. These rankings compare three separate experiments that vary a single source at a time. All use the same frozen R10 observations.

## Which estimates move?

Each entry below is the root mean square change of a condition's Wang minus human gap from the observed gap, averaged over draws and conditions inside the square root. Values keep the outcome's natural units. These magnitudes depend on the sample sizes and the particular objects, people and paths available. They do not form an additive decomposition of variance.

| Task and measure | Participants only | Repeats only | Objects only | All three |
|---|---:|---:|---:|---:|
| Three choices, accuracy (pp) | 3.67 | 0.68 | 8.01 | 8.96 |
| Three choices, departure (ms) | 57.54 | 1.35 | 19.94 | 62.89 |
| Three choices, confidence (points) | 3.85 | 0.25 | 3.59 | 5.38 |
| Four choices, accuracy (pp) | 3.19 | 0.66 | 5.94 | 6.89 |
| Four choices, departure (ms) | 42.34 | 3.62 | 21.28 | 49.12 |
| Four choices, confidence (points) | 3.75 | 0.50 | 3.68 | 5.36 |

When all three sources varied, three-choice cow at 80% replacement was the only accuracy gap with a pointwise 95% interval excluding zero, +18.75 pp [2.64, 34.86]. The intervals describe one condition at a time. They do not adjust for scanning the grid.

Across the five replacement levels, the 92% minus 68% departure change was smaller in Wang than in people by 125.64 ms in three choices. The interval for the signed contrast was [−217.03, −44.78] ms. In four choices the difference was −46.52 ms [−118.20, 18.30]. For confidence the analogous differences were +18.31 [10.05, 26.23] and +1.68 [−5.69, 8.59] points. In the three-choice task Wang's confidence declined less than human confidence on average.

## How often did both primary errors stay within their reference margins?

Both observed task means met the [A40 numerical reference margins](../../01_behavior/A40_fit/files/fit_summary.csv) for accuracy and departure. We kept those margins fixed and compared the two mean absolute errors (MAEs) in every paired draw. Each percentage below uses 5,000 complete primary draws. The original acceptance record, including the three-choice confidence coverage exception, remains unchanged.

| Sources resampled | Three choices | Four choices |
|---|---:|---:|
| Participants | 92.10% | 97.48% |
| Repeats | 100.00% | 100.00% |
| Objects | 45.46% | 67.28% |
| Participants and repeats | 91.82% | 97.38% |
| Objects and participants | 35.16% | 52.14% |
| Objects and repeats | 44.28% | 66.02% |
| All three | 34.24% | 50.90% |

When object sampling was added to the same participant and repeat draws, 2,927 and 2,332 draws moved outside at least one primary margin. Only 48 and 8 moved back inside both. The accuracy comparison accounts for most of the change. With all three sources varying, accuracy MAE stayed within its reference in 34.38% and 51.32% of draws. Departure MAE stayed within its reference in 99.58% and 98.54%. These are conditional frequencies under the stated resampling scheme. They cannot estimate the chance of meeting a criterion on new data.

**Why the resampled MAE can be larger than the observed value.** The absolute value of a gap averaged over draws can be much smaller than the average of its absolute values. For each task, we averaged the signed gap within each cell over all complete draws, then calculated the MAE of that profile. For accuracy this gave 5.11 and 3.54 pp, near the observed 5.12 and 3.61 pp. Taking absolute values before averaging over draws gave 9.12 and 6.21 pp. The differences of 4.01 and 2.67 pp quantify the effect of sign changes across draws. This explains why the observed MAE can fall below the 2.5th percentile of resampled MAEs. The percentile ranges provide sensitivity summaries and warrant caution as confidence limits for a population MAE.

## Can one omission explain the sensitivity?

Every single removal of a participant, a circuit repeat or an object kept both primary MAEs within their reference margins. Leaving out one object gave accuracy MAEs of 4.57–6.64 and 3.02–4.13 pp. Leaving out one participant changed departure MAE by at most 4.65 and 7.45 ms. The largest single-object shifts in one accuracy cell were 6.46 and 6.74 pp. A stable task mean can hide an influential condition. A bootstrap draw can change the weights of many objects together.

Weighting each original view by the reciprocal of the number of views of its object gave accuracy MAEs of 5.21 and 3.05 pp. This equalizes total object weight before response exclusions. A separate calculation removed one entire target category or replacement level at a time and averaged over the remaining cells. Three-choice cow contributed 55.82% of total absolute accuracy error. Removing its five cells reduced the average from 5.12 to 3.39 pp. Removing four-choice pear reduced the corresponding average from 3.61 to 2.96 pp. These reduced grids change the target population of conditions, so we do not compare them against the full-grid margins.

## Design, support and reproduction

- We used the [A40 fit definitions](../../01_behavior/A40_fit/methods.md) and the exact 5,000 object, participant and repeat draws from its crossed sensitivity check. Seeds were 675363 and 675364. The separate larger A40 analysis with fixed objects used 100,000 and 50,000 different draws. Here the same weights across seven schemes allow paired comparisons.
- Each draw selects the original number of physical objects with replacement within each category. The two sources share all selected objects and their views at all replacement levels. The tasks have 29 and 39 objects. Independent whole-participant and whole-repeat draws retain each unit's complete observed profile across conditions. A source held fixed receives unit weights of one.
- Accuracy includes every model path. Timeouts have no departure or confidence estimate. We pool eligible human accuracy and departure trials and retain pooled model means. For C1 confidence, we first recompute each person's mean on the sampled views, then average defined participant means using participant multiplicities. We pool eligible model scores. A zero denominator yields a missing result. All comparisons preserve the original masks and parameter values.
- Task MAE, bias and the task-wide root mean square change require support in every cell for that metric. Endpoint contrasts require support at 68% and 92% only. The only missing values occurred in four-choice cow confidence at 92% in two draws of each scheme varying both objects and repeats. This leaves 4,998 complete draws for those confidence comparisons. All other task and cell comparisons had 5,000. The primary joint table requires both primary metrics to be defined. Confidence remains secondary.
- The cell table reports the proportion of valid draws retaining the observed sign. Values within 10⁻¹⁰ of zero count as ties. The three source rankings use the largest isolated root mean square change. The summary's mean profile shift plus the absolute value effect equals the change from observed MAE to mean resampled MAE. The joint table records counts lost and gained against the participant and repeat comparison.
- The assignment uncertainty documented for [three-choice images](../../01_behavior/A40_fit/images.md) applies to analyses that reweight objects. All outcomes describe the fitted sample. Resampling does not retrain the circuit, select new memberships, refit the reader or supply unseen objects.

Run with the authorized DT3/C1 exports in INPUT. The script checks all observed gaps and crossed intervals against A40, including valid draw counts, and exports aggregate results only.

```sh
python -B sampling.py --data-dir INPUT --out rebuild
```
