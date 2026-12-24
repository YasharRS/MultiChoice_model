# R10 fit definitions and reproduction

[Findings](README.md) · [Distributions](distributions.md) · [Matched images](images.md) · [Individuals](participants.md) · [Files](analysis.md)

## What was held fixed?

We evaluated the [published R10 tasks](../../../publication/r10/README.md) on their fitted images, using the original model choices, crossing times, confidence values and masks. No network, decision rule, delay or confidence function was fitted here. The two tasks have separate configurations. The [configuration table](files/configuration.csv) records the frozen parameters and formal acceptance results. Parameters in that table include fixed constants. Their presence does not imply that each was optimized or identifiable. See the [selection audit](../../06_audits/A26_selection/analysis.md), [circuit audit](../../06_audits/A27_circuit/analysis.md) and [calibration review](../../06_audits/A28_uncertainty/statistics.md).

| Setting | Three choices | Four choices |
|---|---:|---:|
| Objects / views / degraded images | 29 / 108 / 540 | 39 / 144 / 720 |
| Conditions / paths per condition | 15 / 360 | 20 / 360 |
| Trailing decision window | 20 ms | 195 ms |
| Gate / required dwell | 114.7 / 0 ms | 50 / 12 ms |
| Decision deadline | 566.7 ms | 2,999.9 ms |
| Fitted departure offset | 598.140516 ms | 404.844099 ms |
| Confidence window | 50 ms | 50 ms |
| Confidence images eligible under C1 | 418 | 558 |
| Formal acceptance in original protocol | No | Yes |

The first qualifying native decision is fixed. See [A39](../../05_neural/A39_wang/reader.md) for the independent exact readout replay. We use 20 participants per task and ten complete native repeats. Confidence remains a secondary outcome. The tenth three-choice repeat fell below its 95% C1 coverage guard. It remains in every relevant analysis. There is no change in the original run or acceptance records.

## Estimands

All tasks use category name and foreground replacement percentage to identify a condition. We check the category order against the released labels, including car and cow in the four-choice task. We match images by the released image index and preserve the same 36 views over five replacement levels within category. The input files and their limitations are described in [A36](../A36_human/README.md).

| Measure | Human value within condition | Wang value within condition |
|---|---|---|
| Accuracy | Correct percentage among pooled DT3 trials | Correct percentage over all 360 paths, including timeouts in the denominator |
| Departure | Pooled mean time from stimulus onset to first cursor departure in ms | Mean crossing time minus 50 ms plus the task offset among resolved paths |
| Confidence | Mean of the 20 participant means on DT3 and C1 trials | Pooled mean of defined mapped confidence under C1 |

Participant SEMs describe the spread of participant means divided by √20. Model SEMs use ten actual repeat means divided by √10. For a profile, we first average over categories within the participant or repeat, then compute the SEM. For a pooled center this bar summarizes unit variation and can differ from an estimated standard error of the pooled statistic. Neither a click latency nor an unresolved circuit path supplies a departure time.

We average the 15 or 20 condition estimates equally. The [cell table](files/fit_cells.csv) holds the primary values and coverage. The [long table](files/cell_intervals.csv) has 105 rows. Gap is Wang minus human in percentage points, milliseconds or confidence points. A condition’s contribution to absolute error divides its absolute gap by the sum across the task for that outcome. At each replacement level, cancellation is mean absolute category gap minus absolute mean category gap. The endpoint comparison subtracts the 68% value from the 92% value before taking the difference between sources.

**Summary statistics.** MAE and RMSE are the mean absolute gap and root mean squared gap across conditions. Bias is the mean signed gap. The descriptive R² is one minus the sum of squared gaps divided by the sum of squared deviations of human cell means from their task mean. It uses unaltered Wang predictions. Pearson and Spearman correlations compare paired condition means. They can be high in the presence of large systematic discrepancies.

**Error components.** For each outcome, let g be the matrix of signed gaps. Decompose g into its grand mean, each category mean minus the grand mean, each replacement mean minus the grand mean, and the residual interaction. These four components are orthogonal on the equally weighted grid. We checked that their mean squares sum to the total mean squared gap. The resulting percentages are descriptive. They do not quantify causal contributions.

**Simple references.** A constant prediction uses the median human cell value in the task. The omitted-cell variant removes the target cell before calculating that median. The same-level comparison averages all other categories at that level. These comparisons use the fitted sample. The [original statistical audit](../../06_audits/A28_uncertainty/statistics.md) specifies the human-variability margins and their sensitivity. We read the registered margins and check their values against the earlier replication with 200 draws. A margin applies to a task-wide mean absolute error, not to any one cell.

## Uncertainty

- **Fixed images.** The original [audit schedule](../../02_timing/A08_departure/files/metrics.json) uses 100,000 draws for three choices with seeds 2026112242 and 2026116242, and 50,000 draws for four with seeds 2026112207 and 2026112208. Whole participants and repeats are sampled independently with replacement. The same draw applies to every condition and outcome for that source. We recompute the appropriate pooled or unit-weighted means, then differences and absolute errors. The 2.5th and 97.5th percentiles form the pointwise interval. The 95th percentile reported separately is a one-sided sensitivity check.
- **Simultaneous intervals.** Within each task and outcome, we estimate the bootstrap standard deviation of each signed cell gap. On each draw we subtract the observed gaps, divide by those fixed deviations, then take the largest absolute standardized difference across the 15 or 20 conditions. Its 95th percentile times each deviation gives that condition’s half-width. This is an approximate family band for one endpoint. No claim of joint coverage across all outcomes or analyses follows.
- **Object sensitivity.** In 5,000 draws per task, seeds 675363 and 675364, we also sample objects within category with replacement. The two sources share the sampled objects and all their views and degradation levels. Human confidence means are reconstituted within observer. Cells with no eligible observations remain undefined. Four-choice confidence MAE had 4,998 complete draws. Per-cell counts can be higher. The analysis does not account for refitting, retraining or selecting a different rule.
- **Diagnostic tests.** Two-sided Welch tests compare 20 participant means with ten repeat means. The reference uses equal unit weighting, so the tested difference can vary slightly from the pooled gap. Holm adjustment covers all 30 or 40 accuracy and time tests within a task. Confidence is excluded. We verified the published number of rejections and the minimum adjusted p-value. These tests and the bootstrap bands address different families and estimands.
- **Response distributions.** We calculate total variation as half the sum of the absolute differences in response percentages, with unresolved included as an additional outcome and human mass zero there. The lower95 and upper95 columns in both coverage tables refer to total variation. Each draw recomputes the cell distances before averaging. Choice shares use the same 10,000 whole-unit draws, seeds 40003 and 40004, for pointwise differences by alternative. Ratios restricted to resolved paths retain the human denominator. The additional matched comparison restricts to images with at least one decision and then weights the image means equally within category.
- **Timing constraints.** The algebraic lower bound under the frozen mapping is gate plus dwell minus 50 ms plus offset. It gives 662.84 and 416.84 ms. The earliest observed values were 662.84 and 457.74 ms. Averaging the positive part of the lower bound minus the human mean yields a lower bound on achievable MAE under that mapping. At_floor_pct counts a decision at gate plus dwell among resolved paths in the cell. Coverage summaries average cell percentages equally. For three choices the equal-cell value is 69.85%, compared with 70.51% when pooling all resolved paths.
- **Additional levels.** See [distributions](distributions.md) for time ties, confidence and AUROC2, [images](images.md) for object-resampled rank intervals and Brier scores, and [participants](participants.md) for the leave-one-participant-out reference. The matched-image and condition-level denominators can differ. These analyses address observed behavior in the selected dataset.

## Reproduction

Use Python 3.13 with assertions enabled. Run from this directory in a full checkout. For public verification and figure generation, the repository contains all required tables. Figures use shared helpers from [A38](../../05_neural/A38_transfer/plots.py). Arial regular and bold are required for rendering.

```sh
python -m pip install -r requirements.txt
python -B verify.py --artwork
python -B plots.py --source files --out rendered
python -B report.py --source rendered --out rendered/fit.pdf
```

To recompute from source, replace INPUT with the folder containing the authorized behavioral_3class_DT3_C1.csv and behavioral_4class_DT3_C1.csv exports. Keep private records outside the repository. The frozen Wang arrays and labels come from publication/r10. Use a separate output folder.

```sh
python -B fit.py --data-dir INPUT --out rebuild
python -B choices.py --data-dir INPUT --out rebuild
python -B distributions.py --data-dir INPUT --out rebuild
python -B images.py --data-dir INPUT --out rebuild
python -B participants.py --data-dir INPUT --out rebuild
python -B plots.py --source rebuild --out rebuild
python -B report.py --source rebuild --out rebuild/fit.pdf
python -B verify.py --source rebuild --artwork
```

The second build reproduced all 27 CSVs, eight individual PDFs, eight editable SVGs and the illustrated report byte for byte in the original environment. The report contains reviewed text for these frozen results. Each vector figure has embedded Arial and measures **173.8 × 164 mm** at intended placement. The eight A4 report pages retain this figure size. Recheck labels if manuscript placement changes.
