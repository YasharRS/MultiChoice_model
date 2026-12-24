# What does R10 capture beyond the average degradation effect?

[Category comparisons](files/behavior_benchmark.csv) · [Individual profiles](files/behavior_profiles.csv) · [Code](behavior.py) · [A40 fit](../../01_behavior/A40_fit/README.md)

On average, Wang's accuracy estimates were closer to the human condition means than predictions from the other categories. That numerical advantage was sensitive to which objects, participants and repeats were sampled. A second comparison asked how well the network described individual observers. On average, the other 19 observers better tracked the pattern of each person's confidence after centering.

These comparisons use the same 35 conditions as the two fitted tasks. The category reference uses human responses. It differs from the nonrecurrent accumulator, which receives sensory rates. In both tables **gain equals the reference error minus the Wang error**. Positive values favor Wang.

## Predicting one category from the others

For each category and replacement level, the reference averages the human estimates of the remaining categories in that task at the same level. We calculate the absolute discrepancy against the human target in each condition and average across the 15 or 20 cells. Accuracy differences are percentage points (pp). Departure means first cursor exit for people and mapped crossing time for resolved Wang responses. Confidence uses C1.

| Choices | Outcome | Wang MAE | Other categories MAE | Gain [95% range] |
|---|---|---:|---:|---:|
| 3 | Accuracy (pp) | 5.12 | 7.49 | +2.36 [−6.15, 3.54] |
| 3 | Departure (ms) | 48.20 | 32.03 | −16.18 [−86.32, 1.91] |
| 3 | Confidence (points) | 7.15 | 3.79 | −3.36 [−6.64, −0.40] |
| 4 | Accuracy (pp) | 3.61 | 5.05 | +1.44 [−4.40, 3.68] |
| 4 | Departure (ms) | 33.17 | 33.61 | +0.44 [−65.64, 12.69] |
| 4 | Confidence (points) | 4.29 | 4.36 | +0.07 [−4.17, 2.02] |

The three-choice confidence gain favored the category reference throughout its central resampling range. The other five ranges included zero. Gains use unrounded errors. This is a descriptive comparison with a fixed network and targets from its fitting cohort.

### What survives removal of the replacement means?

With *k* categories, the reference's absolute discrepancy in a cell is exactly *k* / (*k* − 1) times the absolute departure of the human value from its own level mean. This amplifies the category deviations by 1.50 and 1.33 in the two tasks. A smaller MAE alone cannot establish that the network captures the category pattern.

We therefore calculated Pearson correlations across cells in three ways. **Raw** uses the condition estimates. **Level removed** subtracts each series' own mean across categories at each level. **Interaction** additionally removes each category's mean from the residuals. This last comparison measures how the two series agree on departures from an additive category and replacement pattern. We pooled the resulting residuals over cells within task. These coefficients differ from the rank correlations in A40.

| Choices | Outcome | Raw r | Level removed r [95% range] | Interaction r [95% range] |
|---|---|---:|---:|---:|
| 3 | Accuracy | 0.831 | 0.200 [−0.602, 0.704] | −0.173 [−0.677, 0.584] |
| 3 | Departure | 0.736 | −0.721 [−0.760, 0.417] | −0.182 [−0.699, 0.585] |
| 3 | Confidence | 0.824 | −0.223 [−0.671, 0.591] | −0.040 [−0.669, 0.655] |
| 4 | Accuracy | 0.956 | 0.777 [−0.009, 0.880] | 0.507 [−0.345, 0.806] |
| 4 | Departure | 0.802 | 0.123 [−0.387, 0.623] | 0.165 [−0.487, 0.737] |
| 4 | Confidence | 0.803 | 0.386 [−0.299, 0.718] | 0.157 [−0.553, 0.744] |

All six raw correlations remained positive across the central 95% of draws. All twelve residual ranges included zero. The largest positive residual association was four-choice accuracy. Its wide range limits a claim of reliable agreement on category differences beyond the shared degradation trend.

## How close was the fit to an individual?

We compared each observer with Wang and with the average of the other 19 people in that task. For each comparison, we averaged absolute errors across cells and then across people. For the centered profiles, we subtracted each profile's own mean before calculating errors. This uses the evaluated person's responses and only describes shape. It cannot be applied as a prospective calibration.

| Choices | Outcome | Raw gain [95% range] | Centered gain [95% range] | People with lower centered Wang MAE |
|---|---|---:|---:|---:|
| 3 | Accuracy (pp) | −0.72 [−4.49, 0.78] | −0.96 [−4.75, 0.04] | 5/20 |
| 3 | Departure (ms) | +7.71 [−12.89, 35.88] | −3.62 [−7.99, 11.57] | 8/20 |
| 3 | Confidence (points) | −1.18 [−3.08, 1.49] | −2.70 [−4.68, −0.67] | 4/20 |
| 4 | Accuracy (pp) | −0.15 [−3.18, 1.73] | −0.64 [−3.22, 0.31] | 7/20 |
| 4 | Departure (ms) | +2.06 [−20.48, 26.63] | −1.74 [−8.83, 11.24] | 9/20 |
| 4 | Confidence (points) | +0.28 [−2.32, 2.63] | −0.89 [−2.45, −0.05] | 4/20 |

For three-choice departure, Wang had smaller raw errors for 16/20 observers. Varying objects alone yielded a gain range of 4.07 to 9.99 ms. Also varying participants and repeats widened it to −12.89 to 35.88 ms. All six raw joint ranges included zero. This leaves closeness to an individual uncertain. It does not establish equivalence.

After centering, the other observers had lower confidence MAE for 16/20 people in each task. The centered confidence differences remained negative through both joint central ranges. The [original participant analysis](../../01_behavior/A40_fit/participants.md) reports the opposite subtraction order and varies participants alone. Only the human reference excludes the target participant. The network used information from this cohort.

## Resampling and checks

- Each bracket gives the 2.5th and 97.5th percentiles of joint resamples. These exploratory summaries have no multiplicity adjustment. They are separate from the six primary comparisons with the accumulator. They do not correct for model selection or resampling bias. Percentile ranges need not contain the original estimate, as occurs for the raw four-choice accuracy correlation.
- We used the same 5,000 draws per task as [A43](../../01_behavior/A43_synthesis/methods.md). Objects are resampled within category with all views and replacement levels together, sharing weights across humans and Wang. Whole participants and repeats are sampled independently. We retain the [A40 outcome definitions and masks](../../01_behavior/A40_fit/methods.md). Reference estimates, absolute errors and centering are recomputed within each draw. A comparison requires a full grid. No cell is imputed.
- For the individual analysis, all copies of a selected target identity are excluded from its human reference. Remaining observers contribute according to their draw multiplicities. Each selected target contributes its multiplicity to the final average. The model pools the eligible paths in each cell. A separate object-only analysis retains all people and repeats once.
- All comparisons used 5,000 valid draws except four-choice confidence, with 4,998 for group comparisons and 4,997 for individual profiles in both designs. An individual contrast requires complete participant profiles for all selected observers. The group confidence estimate only requires contributing participants in each condition.
- The inputs are the archived A40 estimates and authorized screened records. No new R10 fitting or simulation enters either comparison.

### Reproduction

From this directory, use the A44 Python environment. The public check verifies all observed MAEs and observer counts against A40 and rebuilds the 18 observed correlations from the public condition estimates.

```sh
python -B behavior.py --check
```

For a new calculation, replace INPUT with the authorized directory containing both screened DT3 and C1 CSVs. The code checks each resampled group estimate against A43 and independently verifies one joint observer draw per task by expanding its rows.

```sh
python -B behavior.py --data-dir INPUT --out rebuilt
python -B behavior.py --check --out rebuilt
```
