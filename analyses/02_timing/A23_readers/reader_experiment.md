# Testing three-choice decision rules on archived Wang spikes

**Retaining the R10 decision rule and allowing the delay to movement onset to vary preserved every trial's choice and confidence score.** This timing adjustment reduced the mean absolute error (MAE) of condition means from 48.20 to 43.94 ms. When we held out groups of objects, the reduction was only 0.70 ms. These exploratory results support keeping R10 as the primary model and treating the timing adjustment as a sensitivity analysis. The original model remains unchanged.

[Comparison](files/comparison.csv) · [All 400 alternatives and the baseline](files/all_readers.csv) · [Departure-time figure](files/departure_3afc.pdf) · [Timing fits](files/robustness.csv) · [Time–confidence correlations](files/D_C_coupling.csv)

## Data and comparison criteria

- **Neural activity.** We replayed the same 50 batches of Wang spikes, comprising ten repeats of 540 image trials each, 200 silent controls and 200 preferred-input controls. We included all repeats, retained the original Conv3 groups, connections and noise, and performed no retraining or new neural simulations.
- **Baseline verification.** Replaying the [R10 protocol](https://github.com/YasharRS/MultiChoice_model/blob/0bcb76fef6322223001bf2ccdb1944cb2aa89fdb/publication/r10/3class/protocol.json) reproduced the archived choices, timeouts, prestimulus crossings, timing, confidence and C1 validity across all 5,400 image trials. Absolute tolerances were 10⁻⁷ ms for time and 10⁻⁸ points for confidence.
- **Time reference.** The behavioral target was cursor departure after the mask. We distinguished neural commitment from movement onset. With crossing time measured in milliseconds from simulation onset, predicted departure time was `D_ms = t_cross_ms − 50 + delay_ms`. The baseline delay was 598.141 ms. The final click time did not enter this comparison.
- **Human targets.** We matched 10,785 screened observations from 20 participants by image, category and degradation level. We pooled trials for human accuracy and timing and averaged participant means for confidence. MAE gave equal weight to each of the 15 category-by-degradation conditions. Timeouts counted as errors and had no departure time. We retained the same sigmoid confidence mapping and the same 418 C1-eligible images. A confidence score required the selected option to hold a unique positive lead over the trailing 50 ms.
- **Performance criteria.** We required raw accuracy, AUROC2, response count and valid confidence count to stay at or above their baseline values. Accuracy and confidence MAE across the 15 conditions could not increase. We also checked confidence MAE on trials with valid scores under both rules. These criteria compare point estimates and cannot establish statistical equivalence.

## Four combinations of decision rule and movement delay

| Measure | R10 | R10, variable delay | Sustained lead | Sustained lead, variable delay |
|---|---:|---:|---:|---:|
| Correct responses among all trials (%) | 61.83 | 61.83 | 61.94 | 61.94 |
| Accuracy MAE (percentage points) | 5.12 | 5.12 | 5.12 | 5.12 |
| Confidence MAE on each method's valid trials (0–100 points) | 7.15 | 7.15 | 7.10 | 7.10 |
| Confidence MAE on 4,004 shared valid trials (points) | 7.15 | 7.15 | 7.25 | 7.25 |
| AUROC2, mean across repeats | 0.6385 | 0.6385 | 0.6425 | 0.6425 |
| Unique responses out of 5,400 | 5,253 | 5,253 | 5,269 | 5,269 |
| Minimum valid confidence count in any repeat, out of 418 | 395 | 395 | 407 | 407 |
| Departure-time MAE (ms) | 48.20 | 43.94 | 47.09 | 43.73 |
| Increase in D from 68% to 92% replacement (ms), human mean 171.9 | 46.2 | 61.3 | 48.5 | 60.9 |
| Correct-trial 90th–10th percentile width (ms), human mean 643 | 13.6 | 54.0 | 24.1 | 52.6 |
| Departures in the densest 10 ms interval (%) | 81.8 | 20.0 | 62.5 | 22.1 |
| Neural decisions at the first permitted instant (%) | 70.5 | 70.5 | 0 | 0 |
| Departure-time MAE on held-out object groups (ms) | 56.12 | 55.42 | 55.39 | 55.18 |

Unless a row specifies shared trials, time and confidence summaries use each method's eligible observations. We computed the percentile width within each participant or repeat and averaged the widths. To find the highest concentration of departures independently of bin alignment, we slid a 10 ms interval across all valid departure times.

## Changing the neural decision rule

We evaluated 400 alternatives in six exploratory stages of 14, 96, 80, 90, 72 and 48 settings. Early stages varied the integration window, threshold, earliest decision time and dwell time. They also tested a previous decision rule, agreement between two windows and an exponentially decreasing threshold. Later stages examined a linearly decreasing threshold, window width and minimum activity. The final stage varied the duration of a continuous lead and combined it with a minimum activity requirement. Results from each stage informed the next. Some settings produced very similar outcomes.

| Example setting | Departure MAE (ms) | Raw accuracy | Confidence MAE (points) | Main observation |
|---|---:|---:|---:|---|
| Allow decisions from 90 ms | 45.86 | 59.89% | 16.01 | Substantially worse confidence fit |
| 5 Hz threshold | 50.24 | 59.93% | 8.67 | Fewer decisions |
| 12 ms dwell time | 51.44 | 61.13% | 15.61 | Larger timing error |
| Previous decision rule | 47.17 | 60.91% | 8.06 | Lower raw accuracy |
| Exponential threshold and agreement between two windows | 45.48 | 61.87% | 8.55 | Larger confidence error |
| Linear threshold and 2 ms sustained lead | 47.09 | 61.94% | 7.10 | Slightly worse confidence fit on shared trials |

Of the 400 settings, 237 passed the technical checks. Each repeat required at least 513 responses, at least 398 valid confidence reports, at most one response to 20 silent controls and at least ten preferred responses. It also required above-chance performance, recall of every category, no prestimulus crossings and coverage of all 15 conditions. We checked for instantaneous prestimulus crossings even before applying the dwell criterion. The tenth R10 repeat had only 395 valid confidence reports. Adjusting departure time alone preserves this exception.

Only two alternatives passed both the technical checks and the overall performance criteria. On trials shared with R10, their confidence MAEs increased by 0.093 and 0.106 points, respectively. None of the 400 alternatives met every criterion when the shared-trial check was included.

### Sustained-lead rule

We evaluated this rule in 0.1 ms steps from 66.7 to 566.7 ms. The leading option's rate in a 22 ms window had to exceed 2 Hz, and its lead over the runner-up had to exceed the following time-dependent threshold.

```text
gap_limit_Hz(t) = 1.6 + 2 × max(115 − t_ms, 0)
```

At every step, the same option also had to be the unique leader in the trailing 50 ms window. We registered the decision at the end of the 21st sample, after the same leader met all criteria continuously for 2 ms.

This rule changed 66 response codes. Of the 5,248 trials with a unique response under both rules, 40 changed choice. Another 97 trials gained valid confidence scores. An independent spike-counting check reproduced this rule's choices and times for all 5,800 image and control trajectories.

The earlier opening of the decision window helps explain why no decisions occurred at its first instant. Substantial clustering remained, with 3,291 of 5,269 responses at or after 107.4 ms and before 117.4 ms of simulation time.

## Modeling movement onset separately

We first held choices and confidence scores fixed. We then modeled the delay to movement onset as a function of the summed activity of the three populations in the 50 ms ending at the neural decision.

```text
D_ms = t_cross_ms − 50 + b + k × 5 / (5 + S_Hz)
```

Here, `S_Hz` is the total spike count across the three populations in the trailing 50 ms divided by `360 × 0.05 s`. We fixed the 5 Hz scale as an exploratory choice. Nonnegative least squares fitted the coefficients to means for each object and degradation level. With all data included, R10 yielded `b = 556.44 ms` and `k = 85.59 ms`. The sustained-lead rule yielded `b = 558.43 ms` and `k = 82.35 ms`.

The fitted delay decreases with activity. We added no random timing noise. At prediction time, the function uses no human responses, category labels, degradation levels or future spikes. Human departure times informed the coefficients, and the proposed delay has yet to be tested as an independent physiological mechanism.

### Robustness and generalization

- **Alternative predictor.** When we fitted the gap between the two highest population rates to the 15 condition means, the sustained-lead rule yielded an apparent timing MAE of 27.51 ms. Error rose to about 64.3 ms on held-out object groups. This fit provides little support for using that predictor as the primary timing model.
- **Grouped evaluation.** We divided the 29 objects into five folds stratified by category, keeping all views, degradation levels and repeats of each object together. We repeated the split with 20 seeds from 142 through 161. For each test fold, we fitted the delay coefficients on the other four folds and computed MAE across the 15 test-fold means. We then averaged these errors over 100 test folds. In the [timing-fit table](files/robustness.csv), the primary measure is `test_fold_MAE`. Pooling all out-of-fold predictions before calculating error yields the separate measure `pooled_cv_MAE`.
- **Dependence between splits.** R10 with variable delay had a lower mean error than baseline R10 in 18 of 20 splits. The average reduction was 0.70 ms. The splits overlap, and neuron selection, readout selection and model comparison had already used the full dataset. Only the delay coefficients were refitted within the grouped evaluation.
- **Uncertainty.** We performed 3,000 paired bootstrap draws over participants, whole objects within category and model repeats. The 95% percentile interval for the change in timing MAE, variable-delay R10 minus baseline R10, was [−6.62, +4.40] ms. The interval includes zero and conditions on the fitted coefficients, model selection and eligibility screens.
- **Image-level agreement.** After removing the category-by-degradation means, the correlation between model and individual human departure times across images fell from 0.049 to 0.037. Across 415 shared images, the [correlation of departure time with confidence](files/D_C_coupling.csv) was −0.746 in humans, −0.812 in R10 and −0.920 in R10 with variable delay. The adjustment strengthened an already stronger-than-human association. Better agreement on some condition means did not improve timing predictions for individual images.

## Interpretation

R10 remains the primary model. The sustained-lead rule and the variable movement delay are exploratory sensitivity analyses. A stronger mechanistic claim would require fixing the rule and coefficients before testing independent stimuli or participants. Fresh stochastic seeds can assess simulation stability only.

The variable delay leaves 70.5% of R10 neural decisions at the earliest permitted instant. Even the entire interval between evidence onset at 66.7 ms and the deadline at 566.7 ms spans only 500 ms. A constant delay cannot reproduce the human 643 ms width of correct-trial departure times within that range.

## Figure and reproducibility

The [departure-time figure](files/departure_3afc.pdf) and its editable SVG master were prepared at 173.8 × 73 mm. Panel A plots mean departure time against the percentage of foreground pixels replaced, with standard errors across 20 participants or ten model repeats. Panel B averages within-participant or within-repeat quantiles for correct responses. The plotted delay coefficients were fitted to the full dataset.

The original replay required the archived spikes, screened behavioral records, Python 3.12, NumPy, SciPy, Matplotlib and Arial. Python assertions were enabled, with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The public summary tables support comparisons of the reported estimates. Recomputing participant-dependent results requires authorized access to the screened records.
