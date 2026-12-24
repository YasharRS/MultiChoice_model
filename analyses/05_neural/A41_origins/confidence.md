# Where did the confidence differences arise?

[Integrated results](README.md) · [Condition decomposition](files/confidence_cells.csv) · [Task and level estimates](files/confidence_summary.csv) · [Evidence on the same paths](files/confidence_paths.csv) · [Code](confidence.py)

**Scores on errors accounted for most of the average upward shift in Wang confidence.** With four choices, lower scores on correct responses partly offset the difference on errors. The relative frequency of correct and incorrect reports contributed little to either task mean. The balance changed at specific degradation levels.

## Separating outcome frequency from scores within each outcome

We compared confidence on the same scale and with the same weighting as the [A40 fit](../../01_behavior/A40_fit/README.md). Positive differences indicate higher model scores. Components sum to the signed gap before rounding. All values are points on the 0–100 confidence scale.

| Choices and replacement | Wang minus human | Outcome mixture | Scores on correct responses | Scores on errors |
|---|---:|---:|---:|---:|
| 3, all | +4.003 | +0.320 | −0.352 | +4.034 |
| 3, 92% | +17.356 | +1.033 | +6.584 | +9.739 |
| 4, all | +1.408 | +0.031 | −1.507 | +2.884 |
| 4, 92% | +3.583 | −0.515 | −1.025 | +5.124 |

For a given condition and source, let p denote the fraction correct among eligible confidence reports, a the weighted mean score on correct responses, and b the weighted mean on errors. Mean confidence equals p × a + (1 − p) × b. For each variable, Δ denotes Wang minus human and a bar denotes the midpoint of the two source values. We use the exact symmetric identity

**Δ confidence = Δp × (ā − b̄) + p̄ × Δa + (1 − p̄) × Δb.**

The first term measures how much the mixture of outcomes matters at midpoint scores. The next two weight score differences at midpoint outcome frequencies. The components are descriptive and depend on this averaging convention. We first decompose within every condition, then give each condition equal weight. Products of task-wide averages will generally differ from averages of cell products.

Each eligible human report receives weight inversely proportional to that participant’s number of eligible reports in the condition. We assign the weights before separating correct responses and errors. Every defined model score receives equal weight within its condition. Thus the decomposition reproduces all 35 A40 confidence means in each source. Its outcome-specific means differ from the [separate paired contrasts](../../01_behavior/A40_fit/distributions.md) that first average correct and incorrect scores within each contributing person or repeat. The fractions correct here exclude observations without a confidence score. Primary task accuracy has a different denominator.

For each task we drew whole participants and repeats independently with replacement 10,000 times, using seeds 41033 and 41034. Every draw retained the full grid for each sampled unit. A component requires both outcomes in every contributing cell of both sources. The scores-on-errors term was +4.03 [0.55, 7.64] for three choices and +2.88 [1.13, 4.64] for four. These pointwise 95% percentile intervals use 10,000 and 9,629 complete draws respectively. The remaining four-choice draws lack an outcome in at least one cell at 68%. We made no substitutions. Total gaps retained all draws and both task-wide intervals included zero. These comparisons condition on the fitted networks, screens and sampled images.

## What evidence accompanied confident errors?

We examined trials with an incorrect recorded choice and a defined C1 confidence of **at least 80**. We chose this descriptive cutoff for exploration. The fixed maps differ between the tasks. This score is neither a common firing threshold nor a demonstrated probability of being correct. Each row below uses the same eligible paths in its task.

| Observation | Three choices | Four choices |
|---|---:|---:|
| All model errors with C1 confidence | 1,387 | 575 |
| Errors with confidence ≥80 | 355 | 234 |
| Images / physical objects contributing those errors | 44 / 24 | 26 / 12 |
| Chosen rival led selected Conv3 counts through bin 3 | 315 | 209 |
| Chosen rival led integrated input at 101.7 ms | 321 | 161 |
| Chosen rival led 50 ms population counts at 101.7 ms | 286 | 135 |
| Chosen rival led integrated input at the crossing | 355 | 234 |
| Mean chosen-minus-best-other firing gap at crossing | 14.06 Hz | 44.17 Hz |
| Human target choices on these images | 59.47% | 84.38% |
| Human choices matching the model’s wrong alternative | 17.60% | 9.13% |
| Additional input favored the target over the next 100 ms | 103 | 209 |
| Target population led 100 ms later | 15 | 197 |

The first three leader counts are marginal counts on a common set of paths. They can refer to different subsets. They do not imply continuous leadership or identify the first time an incorrect option led. Bin 3 was available at 101.7 ms, though only part of its input had arrived. We used the [A38 rate convention](../A38_transfer/methods.md) to integrate only the input available before the recorded crossing. As in [A39](../A39_wang/methods.md), the population measure counts emitted selective spikes in trailing 50 ms windows. The frozen score applies a sigmoid to an affine transform of log(1 + gap in Hz). A positive chosen-pool gap is required. We verified the mapping against every defined confidence score before C1. High scores and large gaps are linked by construction.

Across all C1 errors, the integrated input favored the chosen rival on 1,355/1,387 and 546/575 paths. Their mean mapped confidence was 67.33 and 71.39, compared with 53.09 and 42.47 on the remaining 32 and 29 errors. The small comparison groups include ties or a different input leader. These are path-weighted averages, with no adjustment for different category, image or decision-time distributions.

All 355 high-scoring three-choice errors occurred at the first permitted time. The later target leads in this group and in the four-choice task all coincided with additional input favoring the target. Sensory input continued after many crossings. This later activity left the original choice unchanged. In particular, **158 of the 234 four-choice errors scoring at least 80 concerned cup**. The target led 100 ms later on all 158 cup paths but on just 39 of the 76 remaining paths. This category comparison was selected after reviewing the results. A recurrence-specific correction cannot be inferred.

## Robustness and interpretation

- **Screening.** Removing C1 while retaining DT3 and the requirement for a valid positive model gap raised the task-wide signed difference from +4.00 to +5.29 and from +1.41 to +3.05. The contribution of scores on errors remained positive (+4.57 and +3.42). Without C1, integrated input still favored the chosen rival in 414/414 and 293/293 errors scoring at least 80.
- **Score cutoffs.** At 70 the counts with supporting input were 567/570 and 315/316. At 90 they were 120/120 and 77/77. A task-specific upper quartile threshold among C1 errors gave 348/348 and 144/144. Support at the crossing depends on the sampled decision time and is very common even before conditioning on high scores.
- **Repeated images.** Each path contributes once. Human percentages average eligible choice fractions for the corresponding image, weighted by how many qualifying model paths that image produced. Weighting each contributing image equally gave human target shares of 62.01% and 84.15%, and later target leads on 4.77% and 80.77% of the qualifying paths on an average image. These human choices provide context for model errors. The three-choice image assignment has [documented uncertainty](../../01_behavior/A40_fit/images.md). We make no independent-trial inference for these selected paths.

In the path table, input_margin_at_choice compares the chosen alternative with its strongest competitor in expected input events per source. Crossing_ms is on the circuit clock. New_input_target compares only additional input over the next 100 ms, capped at input offset. Target_input_and_plus100 counts its overlap with a later target lead. Equal-image percentages first average each image’s qualifying paths. The upper quartile cutoff is task- and screen-specific. Empty means correspond to zero qualifying paths. Alternative cutoffs and groups overlap and must not be added together.

Use the [A38 transfer cache](../A38_transfer/methods.md), [A39 dynamics cache](../A39_wang/methods.md) and [A36 screened exports](../../01_behavior/A36_human/README.md). Run from this directory with assertions enabled.

```sh
python -B confidence.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
```
