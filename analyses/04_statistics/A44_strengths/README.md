# Where did Wang improve on a simple accumulator?

[Brier scores and adjusted tests](files/brier_by_level.pdf) · [Six-page illustrated report](files/strengths.pdf) · [Proposed manuscript text](paper.md) · [Full numerical results](files/primary.csv) · [All 35 conditions](files/cells.csv) · [Methods and code](methods.md) · [Evidence register](analysis.md)

**Two of six adjusted comparisons favored the fitted Wang network.** In the three-choice task it incurred less loss when predicting human choices. In the four-choice task it came closer to the human spread of correct departure times. The comparisons used the same sensory rates from Conv3, 25,109 eligible human trials and ten evaluation repeats for each model on 1,260 images. We used the original R10 parameters and [A17 accumulator](../../05_neural/A17_accumulator/wang_comparison.md).

The earlier comparison concerned errors in condition means. Here we ask whether the models also differ in the probabilities assigned to choices on particular images and in the timing of movements. We chose these questions after observing the descriptive results. The intervals adjust for the six comparisons in this analysis. They do not account for earlier model and outcome selection.

## 1 · Primary comparisons

The difference is the **accumulator error minus the Wang error**. A positive value favors Wang. For choice, error is the Brier score. For timing, it is the absolute distance from the human statistic. Slowing compares 92% with 68% foreground replacement. Spread is the distance between the 90th and 10th percentiles of correct departure times.

| Choices | Measure | Human | Wang | Accumulator | Difference [adjusted interval] |
|---|---|---:|---:|---:|---:|
| 3 | Choice loss | — | 1.0619 | 1.1213 | **+0.0594 [0.0217, 0.0875]** |
| 3 | Slowing (ms) | 171.89 | 46.25 | 36.85 | +9.40 [−7.89, 30.37] |
| 3 | Spread (ms) | 642.98 | 13.64 | 11.24 | +2.41 [−29.09, 13.98] |
| 4 | Choice loss | — | 0.4891 | 0.5086 | +0.0195 [−0.0277, 0.0587] |
| 4 | Slowing (ms) | 168.67 | 122.16 | 86.64 | +35.52 [−26.41, 72.75] |
| 4 | Spread (ms) | 403.91 | 143.93 | 88.07 | **+55.86 [6.63, 74.00]** |

Each task had 50,000 valid paired draws. The two models shared resampled participants and objects, while each model's repeats varied independently. Bonferroni adjustment uses a two-sided 99.17% interval per comparison to target 95% simultaneous coverage. In particular, four-choice slowing had a positive pointwise interval [6.59, 59.57] ms and an adjusted interval spanning zero.

![Six comparisons with pointwise and Bonferroni-adjusted intervals](files/primary_effects.svg)

**Scale matters.** A uniform distribution over the named choices scores 0.6667 and 0.7500. Both models scored worse than uniform in three choices and better in four. The four-choice width improvement still left Wang 259.98 ms short of the human spread. Neither comparison establishes a general advantage of recurrence.

## 2 · What changed across participants and degradation levels?

For the fixed prediction vectors and images, Wang had lower mean Brier loss for **20 of 20 people in each task**. The difference varied with replacement level. The tests below weight individuals equally. The primary scores above weight images equally and also vary stimulus composition and stochastic repeats.

| Choices | Mean difference [paired 95% interval] | t(19) | Cohen’s d<sub>z</sub> | Holm p | Model × level F (GG df) | Partial η² | Holm p for interaction |
|---|---|---:|---:|---:|---|---:|---:|
| 3 | +0.05945 [0.04853, 0.07037] | 11.40 | 2.55 | 1.85 × 10⁻⁹ | F(3.13, 59.56) = 8.63 | 0.312 | 6.02 × 10⁻⁵ |
| 4 | +0.01925 [0.01475, 0.02375] | 8.96 | 2.00 | 5.98 × 10⁻⁸ | F(2.95, 55.97) = 92.49 | 0.830 | 6.32 × 10⁻²¹ |

Each repeated-measures ANOVA compares two models at five levels within each person. The interaction uses Greenhouse–Geisser (GG) degrees of freedom. Holm correction covers both paired tests and both interactions. A separate Holm correction covers all ten follow-ups together.

| Replacement | Three-choice difference | Holm p | Four-choice difference | Holm p |
|---:|---:|---:|---:|---:|
| 68% | +0.02162 | .00225 | −0.00183 | 1.000 |
| 74% | +0.05366 | .00620 | −0.00586 | .05374 |
| 80% | +0.04973 | .00045 | +0.00062 | 1.000 |
| 86% | +0.07996 | < .000001 | +0.01374 | .00701 |
| 92% | +0.09229 | < .000001 | +0.08958 | < .000001 |

The adjusted follow-ups favored Wang at all five levels with three choices and at 86% and 92% with four. In four choices at 74%, the raw p value of .01791 increased to .05374 after adjustment. Differences between the outcomes of two tests do not by themselves establish a difference between levels.

![Brier loss, paired differences and additive terms by level](files/choice_patterns.svg)

The dotted lines show uniform choice. Filled markers passed the interaction and follow-up tests. The error bars are pointwise paired 95% intervals. [Paired tests](files/paired.csv) · [Repeated-measures ANOVA](files/interaction.csv) · [All ten follow-ups](files/posthoc.csv)

**Why the two four-choice results differ.** The paired test asks whether the same fitted predictions were closer to the choices of different people viewing these images. The joint interval also allows the sample of objects and model repeats to change. A consistent small difference across people can still depend on which objects they saw.

## 3 · Why the choice loss changed

An empirical prediction becomes more concentrated as more repeats select the same outcome. In three choices, the lower concentration of Wang predictions accounted for 0.0496 of the 0.0594 Brier improvement. The other 0.0098 came from placing more probability on the options people actually selected. In four choices the concentration term favored Wang by 0.0306, while the human-choice term favored the accumulator by 0.0112. These are additive score components, with no causal interpretation.

![Brier difference for every category and replacement level, departures and timeouts](files/condition_grid.svg)

- **By condition.** Wang had lower loss in 11 of 15 three-choice and 10 of 20 four-choice cells. Two four-choice cells tied. At 92%, all seven category comparisons favored Wang. These are observed signs across cells.
- **By coverage.** Wang and the accumulator timed out on 147 and 181 paths in three choices and on 256 and 329 paths in four. On images where both always responded, the three-choice difference was +0.0333 (501 images) and the four-choice difference reversed to −0.0088 (673 images). Restricting the sample changes which images remain.
- **By image assignment.** Removing the three-choice schedule with conflicting metadata left a Brier difference of +0.0600 [0.0296, 0.0808], pointwise. Residual assignment uncertainty remains. The correction for ten repeats also preserved the direction in both tasks.

[Choice loss components](files/choice_detail.csv) · [Repeat and schedule checks](files/brier_checks.csv) · [Timing on common images](files/timing_checks.csv) · [Image assignment audit](../../01_behavior/A40_fit/images.md)

## 4 · An internal correlate of decision timing

In the four-choice network, pairs of repeats viewing the same image and choosing the same option allowed us to compare early activity with the order of their decision times. The faster repeat more often showed the larger lead of the eventual winner at 101.7 ms than at input onset. Concordance rose from 53.56% to 60.18%, a change of **+6.62 percentage points [4.21, 8.92]** across 29,735 dependent pairs on 706 images. The interval varies objects and repeats.

![Concordance of early selective spikes with choice and timing](files/competition.svg)

This within-model association complements the broader spread of four-choice times. The pair labels depend on the recorded decisions. This analysis cannot identify the cause of the difference between the two models or establish a corresponding neural mechanism in humans. [Definitions and sensitivity checks](neural.md)

## 5 · How strong are the human benchmarks?

Wang followed the raw condition profiles. After removing replacement means, all six pointwise correlation ranges included zero. Its accuracy MAE was 2.36 and 1.44 percentage points lower than a reference built from the other categories at the same level, with substantial uncertainty. In both tasks, the other 19 participants matched the centered confidence profile of 16 of 20 individuals better than Wang did.

![Condition correlations and comparison with other observers](files/comparators.svg)

[Condition and individual results](behavior.md) · [Single-level benchmark](files/behavior_benchmark.csv) · [Other-observer comparisons](files/behavior_profiles.csv)

## 6 · Do early neural measurements improve prediction?

In three choices, an object-held-out predictor using visual features and sensory input reduced confidence MSE by 11.27% relative to category and replacement means. With Wang activity added the gain was 10.86%. It stayed positive in all 100 alternative object splits, but its interval after deletion and refitting was −0.42% to 22.14%. **None of the six incremental Wang effects had an interval excluding zero.**

![Predictions with early features and separate contribution from Wang activity](files/prediction.svg)

The prediction step held out objects. Upstream feature selection had used human information. The independent contribution of early spiking to human prediction remains uncertain. [Prediction methods and checks](predict.md)

## Scope for the manuscript

Lead with the two adjusted improvements and give their absolute benchmarks. Describe the interaction, same-image timing and predictive models as supplementary analyses. Keep the original three-choice confidence coverage failure and the four-choice acceptance decision visible. There was no new R10 fit, model selection or neural simulation.

[Manuscript wording](paper.md) · [Reproduction instructions](methods.md) · [Seven-stage synthesis](../../01_behavior/A43_synthesis/README.md) · [Analysis catalog](../../README.md)
