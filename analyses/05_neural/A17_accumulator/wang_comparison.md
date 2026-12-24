# Wang versus a simple accumulator in three- and four-choice categorization

**A nonrecurrent accumulator driven by the same sensory rates from the selected Conv3 groups reproduced mean behavior with errors close to those of the Wang model.** Both models met the project's numerical criteria for accuracy and departure-time errors in both tasks. All six conditional 95% intervals for differences in error included zero. These data establish neither a clear advantage for either model nor statistical equivalence. They also leave open whether recurrent circuitry is necessary.

[Behavioral comparison](files/comparison.csv) · [Curves by degradation level](files/noise_comparison.pdf) · [Conditional intervals](files/conditional_intervals.csv)

## Behavioral means and errors

| Choices | Group | Accuracy (%) | Cursor departure (ms) | Confidence (0–100) | Accuracy MAE (pp) | Departure MAE (ms) | Confidence MAE (points) |
|---|---|---:|---:|---:|---:|---:|---:|
| 3 | Human | 58.01 | 678.49 | 66.78 | — | — | — |
| 3 | Wang R10 | 61.83 | 678.15 | 70.78 | 5.12 | **48.20** | 7.15 |
| 3 | Simple accumulator | 61.02 | 669.95 | 68.11 | **4.50** | 51.01 | **5.79** |
| 4 | Human | 83.92 | 533.56 | 76.88 | — | — | — |
| 4 | Wang R10 | 83.38 | 548.28 | 78.29 | **3.61** | 33.17 | **4.29** |
| 4 | Simple accumulator | 83.81 | 525.42 | 77.42 | 4.03 | **32.67** | 4.74 |

Each combination of category and degradation level defines a condition. The first three measures give equal weight to all 15 or 20 conditions in a task. For mean absolute error (MAE), we took the absolute model–human difference in each condition and then averaged across conditions. Accuracy errors are in percentage points (pp). Bold values mark the lower observed error for each outcome within a task. For example, the overall three-choice Wang departure time differed from the human mean by only 0.34 ms, although its MAE was 48.20 ms. Positive and negative errors can cancel in the overall mean.

Departure time (D) measures the onset of cursor movement after the mask. We converted model threshold-crossing time to D by subtracting 50 ms and adding a fixed empirical delay. The final click time played no role in this comparison.

## Design and limits of the comparison

**Shared input rates.** We read the R10 arrays without modifying them. The sensory rates in all 110 input batches matched rates reconstructed from Conv3 events. The hashes of 178 reference and input files were identical before and after the run. The accumulator used neither Wang choices nor Wang stopping times.

**Accumulation and stopping.** Starting when evidence became available at 66.7 ms, the accumulator summed sensory spikes separately for each option. At every 0.1 ms step, we sampled 360 independent sources per category in the three-choice task and 480 in the four-choice task. Each source fired with probability equal to its rate in Hz divided by 10,000. Both models received the same rates. The accumulator drew fresh spikes because the original GPU simulation did not store its sensory spike realizations. The accumulator had no internal background noise, leak or recurrent feedback.

At or after the earliest permitted time, the accumulator committed at the first step when the cumulative spike-count gap between the leader and runner-up reached the threshold. Sensory input ended at 566.7 ms, after which this gap remained fixed. In the four-choice task, the Wang circuit could continue to evolve after input ended. The comparison therefore tests two complete decision mechanisms and cannot isolate the effect of recurrence.

**Rule selection.** We tested 208 accumulator settings per task with ten development repeats per image. For each setting, we estimated the delay from the median of the timing differences across conditions. Of the candidate settings, 89 passed the coverage, response and category checks for three choices and 135 for four. We divided each accuracy and timing MAE by its respective reference margin, then selected the setting that minimized the larger of the two normalized errors. The chosen thresholds were 1,440 and 3,840 spikes for three and four choices, respectively. Both tasks allowed decisions from 133.4 ms onward. The fitted delays were 569.83 and 402.76 ms.

**Confidence calibration.** For images in the C1 confidence subset, we measured the chosen option's firing-rate lead over its strongest competitor in the 50 ms ending at the decision. Confidence required a positive lead. We applied the same sigmoid function of `log(1 + rate gap)` as for Wang, fitting coefficients to the sensory rate scale on the development data. Wang's coefficients and time offset remained fixed. In a [calibration sensitivity analysis](files/original_map_sensitivity.csv), applying Wang's output coefficients directly to sensory rates raised mean accumulator confidence to 98.58 and 96.00 in the three- and four-choice tasks. The confidence comparison depends on calibration.

**Evaluation.** After fixing the settings for both tasks, we generated ten fresh accumulator repeats for each of 540 and 720 images, respectively. The stochastic draws were new. The same images and human cohort had informed fitting, and human behavior had influenced selection of the Conv3 groups. The models also differed in tuning history and search budget. This shared-input comparison does not test generalization to new people or objects.

**Aggregation.** Within each condition, we pooled valid human trials for accuracy and time and averaged the confidence means of 20 participants. A model timeout counted as an error. Departure time used unique choices and confidence used defined C1 reports. In the four-choice task, we aligned model options and behavioral responses by category name.

## Coverage, variability and image-level behavior

| Choices | Group | Responses | Valid C1 reports | AUROC2 | Correct-trial time width (ms) | Increase in D from 68% to 92% (ms) | Image Brier score |
|---|---|---:|---:|---:|---:|---:|---:|
| 3 | Human | 10,785 | 8,350 | 0.674 | 643.0 | 171.9 | — |
| 3 | Wang | 5,253 / 5,400 | 4,004 / 4,180 | 0.638 | 13.6 | 46.2 | 1.062 |
| 3 | Simple accumulator | 5,219 / 5,400 | 4,031 / 4,180 | 0.680 | 11.2 | 36.8 | 1.121 |
| 4 | Human | 14,324 | 11,117 | 0.832 | 403.9 | 168.7 | — |
| 4 | Wang | 6,944 / 7,200 | 5,447 / 5,580 | 0.678 | 143.9 | 122.2 | 0.489 |
| 4 | Simple accumulator | 6,871 / 7,200 | 5,420 / 5,580 | 0.674 | 88.1 | 86.6 | 0.509 |

For correct trials, we calculated the difference between the 90th and 10th percentiles of departure time within each participant or model repeat, then averaged those widths. AUROC2 measures how well confidence separates correct from incorrect choices. The Brier score evaluates predictions of human choices, weighting images equally and including timeouts. Lower scores indicate better predictions.

In both tasks, Wang came closer descriptively to the observed spread of departure times, the increase in time with degradation and the distribution of choices for each image. Both models produced much narrower timing distributions than humans. At the earliest permitted instant, the accumulator made 78.75% of its valid three-choice decisions and 50.81% of its four-choice decisions. The corresponding Wang proportions were 70.51% and 0%.

All ten accumulator repeats in both tasks passed the technical checks. In each task, all 200 silent controls yielded no response and all 200 preferred-input controls produced the correct choice. We retained the documented three-choice Wang exception in repeat 10, with 395 valid confidence reports against a minimum of 398.

The [matched analysis](files/matched.csv) restricted the comparisons to image and repeat indices with valid observations for both models. This preserved the direction of all four descriptive differences in timing and confidence error. Matching repeat numbers does not imply identical random draws.

## Uncertainty in the error differences

The difference is **accumulator MAE minus Wang MAE**. Positive values favor Wang. In each of 3,000 bootstrap draws, the two models shared the same resampled participants and whole objects sampled within category. We resampled the two models' repeats independently. The intervals condition on the current settings and exclude model-selection and calibration uncertainty.

| Choices | Outcome | MAE difference | 95% percentile interval |
|---|---|---:|---|
| 3 | Accuracy (pp) | −0.63 | [−2.70, +2.01] |
| 3 | Departure time (ms) | +2.81 | [−9.03, +9.88] |
| 3 | Confidence (points) | −1.36 | [−3.26, +1.42] |
| 4 | Accuracy (pp) | +0.43 | [−1.88, +1.96] |
| 4 | Departure time (ms) | −0.50 | [−22.96, +19.92] |
| 4 | Confidence (points) | +0.45 | [−1.28, +2.59] |

For four-choice confidence, 18 draws lacked a valid confidence observation in at least one condition. The interval uses the remaining 2,982 estimable draws. All five other intervals use all 3,000 draws.

## Reproduction and checks

An independent first-crossing algorithm verified the choice, stopping time and spike-count gap for all 13,400 evaluation and control trajectories. The original checks used Python 3.12, NumPy 1.26.4 and SciPy 1.17.1 with Python assertions enabled.

Follow the [public replay instructions](https://github.com/YasharRS/MultiChoice_model/tree/cbec64d4b0b442ea38e219ec94f11bd29a358824/publication/wang_simple) to install dependencies and obtain the R10 assets. From the repository root, use a fresh output directory to repeat the rule search and verification.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -m publication.wang_simple.run --assets ../r10-assets --out ../comparison-checked --refit --verify
```

The public replay uses aggregate human targets. Recomputing human standard errors, participant-level diagnostics, image Brier scores and the bootstrap intervals requires authorized access to the screened behavioral records.
