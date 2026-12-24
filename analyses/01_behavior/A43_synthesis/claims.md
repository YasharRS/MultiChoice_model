# Which findings belong in the paper?

[Overview](README.md) · [Proposed text](paper.md) · [Definitions](methods.md) · [Evidence register](analysis.md)

**Lead the paper with the multialternative behavioral fit.** The [analysis summary](manuscript_summary.md) sets out the current order. Use three-choice timing to illustrate the principal limitation. It combines an observed human effect, a model discrepancy under joint resampling and a directly verifiable constraint of the fitted circuit. The near equality of overall means makes the limitation concrete. Use confidence as a secondary test and retain the less conclusive four-choice comparisons. The seven analyses share data and do not constitute seven independent replications.

## Claims for the main text

| Claim | Quantitative evidence | How far it extends |
|---|---|---|
| **Human behavior changed consistently with degradation.** | [A36](../A36_human/README.md) found lower accuracy, later departure and lower confidence at every successive task level. Human slowing was +171.89 and +168.67 ms. | Descriptive of two screened tasks. Categories, objects and settings differ across tasks. |
| **The model reproduced the broad directions.** | [Step counts](files/direction_support.csv) were 24/24 across task averages and 79/84 within categories. Median task counts were 11/12 and 12/12 in joint resamples. | Post hoc summary. Complete agreement recurred in 18.4% and 60.6% of valid draws. Adjacent steps share observations. |
| **Early evidence for the target weakened inside R10.** | [A37](../../05_neural/A37_vision/README.md) found reduced early recruitment on 29/29 and 39/39 objects. [A38](../../05_neural/A38_transfer/README.md) and [A39](../../05_neural/A39_wang/README.md) show lower early input and spike-share advantages at 92% than at 68%. [All ten object contrasts](files/signals.csv) have upper pointwise bounds below zero. | The summaries use different clocks and strongest rivals. A negative mean margin need not imply a majority of errors. There are no human neural recordings. |
| **The three-choice model slowed too little.** | [A40](../A40_fit/README.md) and [A42](../../04_statistics/A42_stability/README.md) give a change difference of −125.64 ms [−217.02, −44.78]. [A39 replay](../../05_neural/A39_wang/reader.md) puts 70.51% of decisions at gate opening. [A41](../../05_neural/A41_origins/README.md) attributes the modeled change to waiting for a sufficient lead. | The floor alone imposes at least 20.63 ms condition MAE under this mapping. The model's fixed time offset cancels from the change. This identifies a constraint within R10 and leaves the human source of slowing unresolved. |
| **Correct responses had much less temporal spread in the model.** | [Widths](files/distributions.csv) differed by −629 ms [−785, −487] and −260 ms [−334, −193] with fixed images. | Widths are computed within a person or repeat. Repeats sample stochastic variation in a single fit. There is no fitted population of individual observers. |
| **Condition agreement overstates agreement on specific images.** | [Accuracy ranks](files/endpoints.csv) were 0.752 and 0.916 across conditions. Within-condition centering gave image correlations of −0.004 [−0.121, 0.118] and 0.265 [0.153, 0.354]. | Separate descriptive scales. [Possible assignment errors](../A40_fit/images.md) limit three-choice interpretation. No formal difference test between these correlations. |
| **The confidence mismatch depends on the question.** | Three-choice confidence fell 18.31 points less than in humans [10.05, 26.23]. The four-choice within-condition AUROC2 gap was −0.128 [−0.171, −0.076] and remained −0.103 without C1. [Outcome comparisons](../A40_fit/distributions.md) | The first is a difference in mean changes. The second concerns ranking correct choices over errors, with different eligible units. Neither tests probability calibration. |
| **Object composition matters for the estimated fit.** | [A42 sampling](../../04_statistics/A42_stability/sampling.md) identifies objects as the largest isolated source of accuracy-gap variation in all 35 cells, and participants as largest for departure in all 35. | Bootstrap frequencies describe sensitivity to this sample. They cannot estimate the probability of satisfying the protocol in a new experiment. |

## Evidence that should accompany those claims

**Show all six endpoint comparisons.** [Intervals](files/endpoints.csv) cover both tasks and three outcomes. Primary outcomes are accuracy and departure. Confidence is secondary. Four of six joint intervals included zero. For instance, the four-choice slowing difference was −46.52 ms [−118.20, 18.30]. The interval allows substantial underestimation. It cannot establish an equivalent response.

**Preserve the original acceptance decisions.** [Configuration](../A40_fit/files/configuration.csv) and [the run record](../A06_r10/analysis.md) distinguish three-choice nonacceptance from four-choice acceptance. All point MAEs fell within numerical references. In three choices, the fixed-image accuracy MAE 95th percentile was 8.54 pp against 8.14 pp. Separately, repeat ten supplied confidence scores for 94.50% of its C1-eligible images. Dropping the repeat would change the evidence base.

**Report an informative comparator.** Using the other categories' human means at the same level gave MAEs below all six references. Its three-choice departure MAE was 32.03 ms versus 48.20 for Wang. Wang's three-choice accuracy MAE was 5.12 pp versus 7.49 for this comparator. The [comparison predictors](../A40_fit/files/benchmarks.csv) use this cohort. A general performance advantage over simpler models has yet to be demonstrated.

**Keep timeouts visible.** At 92% replacement in four choices, restricting to decisions reversed the sign of the accuracy gap. [All-path and conditional accuracy](../A40_fit/files/coverage_summary.csv) answer different questions. The same distinction applies to the 1,914 and 941 wrong decisions used in error histories, which exclude 147 and 256 timeouts.

## What to place in the supplement

1. **Local discrepancies.** In the [35-condition table](files/conditions.csv), seven of 105 joint pointwise intervals excluded zero. All seven retained their signs across every half of the ten repeats and all 11 local rule changes, assessed separately. The examples were selected after inspection. There is no correction here for examining the full grid. [A40's Holm tests](../A40_fit/files/cell_intervals.csv) use different units and answer a separate question.

   | Task and measure | Conditions | Wang minus human [joint 95% interval] |
   |---|---|---:|
   | Three-choice accuracy | Cow, 80% | +18.75 [2.64, 34.86] pp |
   | Four-choice departure | Car, 68% | +65.47 [14.21, 117.46] ms |
   | Four-choice departure | Car, 74% | +67.60 [9.47, 123.74] ms |
   | Four-choice departure | Car, 80% | +60.24 [4.09, 116.80] ms |
   | Three-choice confidence | Cow, 92% | +17.25 [5.22, 27.84] points |
   | Three-choice confidence | Dog, 92% | +20.16 [7.02, 31.95] points |
   | Three-choice confidence | Horse, 92% | +14.66 [3.37, 26.17] points |

2. **Error histories.** [Three-signal agreement](files/decision_account.csv) was 85.74% and 46.01% of wrong decisions at the crossing. The ordering held across 37 alternative decision rules per task. Delaying input alone by 16.7 ms on frozen trajectories changed the values to 56.53% and 73.11%. At a common early time, the association between rival evidence and rival choice was stronger in Wang (r = 0.432 and 0.210) than in humans (0.020 and 0.066). Use these observations to motivate a test of timing. Assigning a causal origin to each error would require interventions and new simulation.
3. **Image and participant checks.** [Brier scores](../A40_fit/README.md) were worse than uniform in three choices (1.062 vs 0.667) and better in four (0.489 vs 0.750). Lower scores are better. For [individual confidence profiles](../A40_fit/participants.md), the other 19 observers had lower centered error than Wang for 16/20 people per task. Only the human reference excludes the evaluated observer.
4. **Exploratory predictive contribution.** The [A41 ridge analysis](../../05_neural/A41_origins/contributions/README.md) held out objects at the prediction step. Adding five early feature groups reduced three-choice confidence MSE by 10.86% [3.06, 18.42] beyond category and replacement means. The estimate fell to 5.50% on all screened images. The four-choice C1 estimate was −0.30% [−6.09, 4.04]. No unique Wang increment had an interval wholly above zero. Overlapping features, model selection using human data and fixed predictions in the bootstrap limit interpretation. These tests leave the necessity of recurrent activity open.

## Claims that require new evidence

| Proposed claim | What would resolve it |
|---|---|
| The circuit explains a mechanism in humans. | Independent human neural measurements and a discriminating prediction linking measured activity to behavior. |
| Recurrence or one visual layer is necessary for the behavior. | Matched alternative models and interventions with new trajectories, identical fitting access and comparable readouts. |
| The number of alternatives causes the difference between tasks. | A controlled comparison matching stimuli and other task and model settings while varying the choice set. |
| The fit predicts unseen participants or objects. | Reserve participants and object identities before selecting visual features, parameters or decision rules. Evaluate the frozen models against simple baselines on that independent sample. |
