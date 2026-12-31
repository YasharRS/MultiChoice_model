# Decision time, input gain and the Wang stopping rule

**31 December 2026 · Research log · Decision to retain the locked two-stage R10 model**

Keep the [active model](../../publication/current.json), its task-specific decision rules, confidence mappings and fixed time offsets. The shared variable delay improved the description of cursor departure on archived trials. Changing gain and threshold did not reliably preserve accuracy and confidence. Neither experiment replaces the published fit. The manuscript and its figures remain unchanged.

[Decision record](review.json) · [Locked results](../../publication/two_stage_r10/results/summary.csv) · [Figures](#figures) · [Implications for the paper](#implications-for-the-paper)

## What we tested

The question was whether the model could reproduce the spread of human decision times (DT) while retaining accuracy and confidence in **both** tasks. Human DT ended at the first recorded cursor exit from the central region. The model adds a task-specific time offset to neural commitment latency. The offset aligns the measurement clocks. It has no established physiological interpretation.

| Locked setting | Three choices | Four choices |
|---|---:|---:|
| Sensory input gain μ₀ | 7.269928 | 4 |
| Absolute rate threshold θ (Hz per neuron) | 0.1 | 4.8 |
| Minimum lead over the closest rival (Hz per neuron) | 1.075 | 0.525 |
| Rate window (ms) | 59.5 | 98.5 |
| Eligibility gate on the circuit clock (ms) | 114.7 | 50 |
| Same-winner dwell (ms) | 2.5 | 33 |
| Deadline on the circuit clock (ms) | 566.7 | 2999.9 |
| Fixed observation offset (ms) | 598.141 | 404.844 |

The [readout](../../publication/two_stage_r10/reader.py) uses a 50 ms time origin. A separate 50 ms trailing window supplies the confidence gap. Conv3 selection stayed fixed throughout. The original two-stage procedure scores accuracy and DT before fitting confidence on fixed choices. The quantile search below was an exploratory extension.

### Criteria for the joint comparison

1. For each task, accuracy and confidence mean absolute errors (MAEs) must not increase relative to the locked model, M0. Both the MAE of expected DT and mean MAE over delay draws must be no larger than M0. The timing-only comparison also requires identical trial outcomes, omissions, C1 eligibility and confidence. For new spike simulations we checked the errors and reported array identity separately.
2. Quantile MAE, the absolute discrepancy in overall P90−P10 width and the absolute discrepancy in the 92% minus 68% degradation effect must each decrease in each task.
3. All ten repeats must pass the technical checks, including response and confidence coverage, class recall, pre-stimulus events, background and preferred-input controls. The original primary error margins must also hold. No failed repeat was dropped.

The data comprise 20 participants per task, 10,785 and 14,324 screened human trials, and 540 and 720 images. Each ten-repeat simulation has 5,400 and 7,200 image trials respectively, plus 400 controls per task. Fresh random streams test repeatability on these same images and targets. Generalization to new observers or images remains open.

Errors weight category-by-degradation cells equally. Accuracy errors are percentage points, confidence errors are points on a 0–100 scale and times are milliseconds. Timeouts count as inaccurate and contribute no DT. Confidence uses the fixed C1 screen. Quantile MAE averages absolute errors for P10, P25, P50, P75 and P90 across all responses, correct responses and errors. We first calculated percentiles within each participant or repeat, then averaged them. Histograms instead pool trials.

## 1. Gate, readout and quantile loss

The exploratory search combined accuracy error, mean DT error, quantile error, the degradation contrast and the fraction of decisions at the earliest permitted time. We compared the original reader (M0), a revised reader (M1), the revised reader plus an independent lognormal delay (M2), and delay alone. This comparison used 128 evaluation draws.

| Task | Quantile MAE, M0 → M1 → M2 | Width, M0 → M1 → M2 | Human width | M2 checks |
|---|---:|---:|---:|---:|
| Three | 226.74 → 220.12 → 49.76 | 31.99 → 52.30 → 724.50 | 740.24 | 9/10 |
| Four | 151.74 → 135.94 → 85.73 | 128.42 → 177.77 → 521.07 | 517.44 | 10/10 |

The revised three-choice rule removed the timing floor concentration but produced two background decisions out of 20 on repeat 10, above the limit of one. A post hoc check with a 32 ms window, 66.7 ms gate and 18.5 ms dwell passed 10/10 on known controls. It needs independent confirmation. An independent delay broadened the distribution while leaving the expected degradation contrast unchanged for a given reader. Correct and error widths remained too similar. [Component comparison](evidence/readout.csv)

## 2. Joint timing fit on the locked neural paths

No common five-parameter readout passed both tasks' technical checks on either the 832,000-point grid or the 111,540-point grid. The grids overlap and do not rule out other settings. We kept both original readouts and shared four coefficients for a gap-dependent lognormal delay. A smaller positive-part lead in the last 50 ms predicts a longer mean delay. Task offsets and development centers remained task-specific. [Grid counts](evidence/reader_screen.csv) · [Shared coefficients](review.json)

| Task and rule | Accuracy MAE | Expected DT MAE | Sampled DT MAE | Confidence MAE | Quantile MAE | Width | 92% − 68% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three, M0 | 4.603 | 48.96 | 48.96 | 5.214 | 226.74 | 31.99 | 46.72 |
| Three, joint delay | 4.603 | 34.35 | 35.98 | 5.214 | 34.39 | 730.85 | 170.05 |
| Three, human | — | — | — | — | — | 740.24 | 171.89 |
| Four, M0 | 2.786 | 34.73 | 34.73 | 4.298 | 151.74 | 128.42 | 104.28 |
| Four, joint delay | 2.786 | 31.96 | 32.78 | 4.298 | 62.89 | 495.66 | 166.47 |
| Four, human | — | — | — | — | — | 517.44 | 168.67 |

**All three criteria passed on the archived paths** with 512 delay draws. The neural floor remained. The model's four-choice error width was still about 301 ms below the human value. The timing rule uses the gap that also contributes to confidence. The variability cannot be attributed uniquely to motor, sensory or neural processes. Histograms and exploratory paper previews were reviewed without replacing manuscript panels.

[Joint comparison](evidence/joint.csv) · [Outcome percentiles](evidence/quantiles.csv) · [Pooled histogram counts and peaks](evidence/histogram_summary.csv)

## 3. Fresh Wang simulations and the 5–15 Hz search

We multiplied the data stimulus rates entering the selective populations by the candidate gain divided by the locked gain **before sensory spike generation**. Background and preferred controls, visual inputs, recurrent parameters, gate, window, lead, dwell and deadlines stayed fixed. The CPU implementation used 0.1 ms integration and a different random generator from the CUDA release. Checks against an independent implementation matched 16,800 selective population counts on one stimulated image per task over 240 ms. This is a limited implementation check.

The broad scan covered 779 task-specific pairs in one repeat (bank 101). The refinement covered 456 pairs with overlap in four repeats (bank 102). Both selected the lowest allowed threshold of 5 Hz. Bank 103 tested the locked candidates on ten new repeats. Bank 104 tested the requested pairing on ten further repeats without refitting. The latter restored the original four-choice neural settings and confidence mapping. Its variable timing component still used the earlier joint formula.

| Bank and task | μ₀ / θ (Hz) | Calibration | Accuracy MAE | DT MAE | Confidence MAE | Checks | Overall |
|---|---|---|---:|---:|---:|---:|---|
| 103, three | 15 / 5 | Original sigmoid, joint center | 4.560 | 155.86 | 27.928 | 10/10 | Fail |
| 103, four | 4.5 / 5 | Original sigmoid, joint center | 3.483 | 28.92 | 4.441 | 10/10 | Fail |
| 103, three | 15 / 5 | Recalibrated on development | 4.560 | 39.05 | 4.763 | 10/10 | Pass |
| 103, four | 4.5 / 5 | Recalibrated on development | 3.483 | 28.78 | 4.293 | 10/10 | Fail |
| 104, three | 15 / 5 | Same three-choice recalibration | 5.080 | 37.82 | 4.992 | 10/10 | Fail |
| 104, four | 4 / 4.8 | Original sigmoid, joint center | 3.133 | 30.90 | 4.331 | 10/10 | Fail |

The apparent three-choice success after recalibration in bank 103 did not persist. In bank 104 both tasks passed the distribution and technical criteria, but accuracy MAE increased in both and confidence MAE increased slightly in four choices. The four-choice parameters were unchanged from the earlier joint timing model. Differences across runs also reflect simulation variability and implementation. [Bank 103](evidence/gain_search.csv) · [Fixed pair and comparators](evidence/fixed_pair.csv)

### Isolating gain and threshold with the original fixed offset

The 155.86 ms error above used a frozen **variable** delay. Holding the original three-choice offset and sigmoid fixed gives a different comparison. On the paired bank 103 paths, moving from 7.27 / 0.1 Hz to 15 / 5 Hz changed DT MAE from 48.12 to 50.41 ms and confidence MAE from 4.99 to 27.93 points. The mean positive-part chosen lead increased from 9.53 to 40.58 Hz, driving mean confidence to 95.25.

On bank 104 the 15 / 5 Hz setting with the original offset and sigmoid gave 5.080 pp accuracy MAE, 50.06 ms DT MAE, 27.76 points confidence MAE and a width of only 21.03 ms. Recalibrating the sigmoid alone reduced confidence MAE to 4.99 while leaving time and accuracy unchanged. [Fixed-offset rescoring](evidence/fixed_offset.csv)

### Separating the effects in bank 104

We replayed 62 thresholds at gains 15 and 4, reproducing all saved selected-threshold outcomes. The latency curves use the 5,086 and 6,728 trials with decisions at every threshold. Coverage uses every image trial. At the selected thresholds, 97.13% and 96.90% responded. Raising the threshold to 15 Hz reduced coverage to 94.19% and 93.44%.

The timing comparison uses all resolved responses at the selected thresholds. Adding a fixed offset leaves the neural widths of 21.03 and 128.86 ms unchanged. Adding the gap-dependent conditional mean gives 169.96 and 244.95 ms. Sampling the full variable delay gives 663.93 and 494.98 ms. Most of that spread enters after commitment. [Threshold sweep](evidence/threshold.csv) · [Delay decomposition](evidence/nondecision.csv)

## Implications for the paper

- **Low three-choice threshold.** The runner-up rate is nonnegative. A strict lead above 1.075 Hz already forces the winner above 1.075 Hz. With 360 neurons and a 59.5 ms window, the absolute and lead criteria require at least 3 spikes and a lead of 24 spikes, respectively. Any positive absolute threshold up to 1.075 Hz gives exactly the same decisions and times with the remaining settings fixed. The search favored smaller thresholds in an exact tie after the window comparison. The selected 0.1 Hz is redundant and has no independent physiological interpretation. This argument does not apply to the four-choice threshold.
- **Narrow DT distribution.** The earliest three-choice time is 114.7 + 2.5 − 50 + 598.14 = 665.34 ms. Of 5,221 decisions, 3,335 (63.88%) occurred at that floor. Among 10,785 screened human times, 7,023 (65.12%) fell below it. The fixed offset shifts the distribution without adding variability. No four-choice decision reached its own floor, so a floor effect alone cannot account for both tasks. [Floor, range and pooling checks](evidence/floor.csv)
- **Scope of the claim.** The locked objective targets condition means. Report the difference in spread and the weaker degradation effect alongside those means. Cursor exit can include preparation for movement. The data do not isolate its contribution. The Methods, Results and Discussion suggestions remain proposals for the active v3 draft. No wording or figure was approved through this review.

## Figures

These existing diagnostics are separate from the manuscript. All are 173.8 mm wide at the recorded sizes. Each PDF contains embedded Arial and vector paths. SVG labels remain editable.

| Diagnostic | PDF | SVG | Height (mm) |
|---|---|---|---:|
| Readout and independent delay | [PDF](figures/departure.pdf) | [SVG](figures/departure.svg) | 125 |
| Joint timing fit | [PDF](figures/joint.pdf) | [SVG](figures/joint.svg) | 130 |
| Pooled 50 ms histograms | [PDF](figures/DT_histogram.pdf) | [SVG](figures/DT_histogram.svg) | 123 |
| Correct and error histograms | [PDF](figures/by_outcome.pdf) | [SVG](figures/by_outcome.svg) | 136 |
| Gain and absolute threshold | [PDF](figures/gain_threshold.pdf) | [SVG](figures/gain_threshold.svg) | 117 |
| Matched threshold sweep and delay decomposition | [PDF](figures/timing.pdf) | [SVG](figures/timing.svg) | 213 |

Only aggregate evidence is included. The [review record](review.json) identifies the source revision, experiment receipts, settings and file digests. Raw trial records, private participant data and compiled programs remain outside this review.
