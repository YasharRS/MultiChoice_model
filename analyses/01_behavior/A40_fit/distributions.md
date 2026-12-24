# Does Wang reproduce the distributions behind the means?

[Fit results](README.md) · [Departure percentiles](files/distributions_timing.csv) · [All 35 conditions](files/distributions_cells.csv) · [Differences and intervals](files/distributions_differences.csv)

Wang produced much narrower distributions of cursor-departure times than people did. In the four-choice task, it also produced a much smaller drop in accuracy between fast and slow decisions. In the three-choice task, very many decisions shared the earliest permitted time, limiting that comparison. In both tasks the average confidence on correct choices was close to the human value. Wang gave higher confidence to errors.

## How dispersed were departure times?

We computed the 10th, 30th, 50th, 70th and 90th percentiles within each participant or repeat, then averaged those estimates across units. A width is the difference between the 90th and 10th percentiles. The comparison uses reported cursor departure for humans and the original fitted mapping for Wang. A constant offset translates all the percentiles together and leaves the width unchanged.

| Task and response | Human width (ms) | Wang width (ms) | Wang minus human (ms), 95% interval |
|---|---:|---:|---:|
| Three choices, correct | 642.98 | 13.64 | −629.34 [−784.65, −486.86] |
| Three choices, error | 869.16 | 41.69 | −827.48 [−1,045.79, −621.62] |
| Four choices, correct | 403.91 | 143.93 | −259.98 [−333.88, −193.23] |
| Four choices, error | 904.99 | 254.73 | −650.26 [−1,009.01, −380.20] |

The model distributions include 5,253 and 6,944 recorded decisions. The 147 and 256 unresolved paths have no departure time. The human distributions include 10,785 and 14,324 DT3-retained trials. Their wider spread is visible within participants, even after separating correct responses from errors.

## Does accuracy change with departure time?

For each person or repeat within one category and replacement level, we ranked the departure times of resolved responses. All groups had at least 23 responses. Rank quintiles use 1 + floor(5 × (rank − 0.5) / count) and tied times receive their mean rank. We calculated accuracy for every populated bin. The gap subtracts the fastest from the slowest quintile in a unit and condition where both exist. We averaged those paired differences across conditions, then across contributing units. This prevents two different sets of categories from defining the two ends of a contrast. The individual [bin means](files/distributions_quintiles.csv) use each bin’s available conditions, as in [A08](../../02_timing/A08_departure/analysis.md). Subtracting those means can give a different answer. See the [paired gaps and contributing cells](files/distributions_gaps.csv).

| Task and population | Gap at 68% (pp) | Gap at 92% (pp) | Change (pp) | Paired unit–conditions across five levels |
|---|---:|---:|---:|---:|
| Three choices, human | −23.57 | −7.38 | +16.19 | 300/300 |
| Three choices, Wang | Undefined | −33.70 | Undefined | 9/150 |
| Four choices, human | −14.11 | −27.32 | −13.21 | 400/400 |
| Four choices, Wang | 0.00 | −11.00 | −11.00 | 200/200 |

**Three choices.** As shown in [A39](../../05_neural/A39_wang/reader.md), 3,704 decisions occurred at the first permitted time. Ties left the fastest bin empty in every repeat and condition at 68–86% replacement. Only nine repeats for horse at 92% contributed the intact pair. The pooled Wang midrank gap in the tables therefore describes those nine repeat–conditions only. Comparing it with the full human task confounds the time relationship with category and replacement level. For this reason the [difference table](files/distributions_differences.csv) leaves three-choice midrank differences blank, retaining the separate estimates for transparency.

A separate sensitivity analysis assigns positions inside each tie the tie block’s mean accuracy. This computes the expected bin accuracy under uniformly random ordering within ties, exactly and without drawing an arbitrary order. The recorded times never change. This convention gives every condition a pair of bins, even when the recorded times cannot distinguish the corresponding ranks. The three-choice Wang gap changed from −7.46 to −9.37 pp, a change of −1.91 pp. Relative to the human change of +16.19 pp, the difference was −18.11 [−28.00, −8.98] pp. This result depends on the convention for handling ties.

**Four choices.** With intact ties, the average gap was −20.54 pp in humans and −3.68 pp in Wang. The difference was +16.86 [12.68, 20.99] pp. Their changes between the degradation endpoints differed by +2.21 [−9.00, 13.49] pp. The expected-order check gave +2.15 [−9.06, 13.43] pp. The endpoints can move in the same direction even when the average gaps differ considerably.

The pooled four-choice result conceals category differences. At 92% replacement, the human gap for cup was −20.00 pp and Wang’s was +70.24 pp. For pear the gaps were −27.14 and −68.57 pp. We selected these two examples after inspecting all cells. The direction of the gap describes performance among responses, which excludes unresolved paths and can depend on the response rule.

## Did confidence distinguish correct responses from errors?

| Task | Population | Mean confidence on correct choices | Mean confidence on errors | Difference (points) | Overall AUROC2 | Within-condition AUROC2 |
|---|---|---:|---:|---:|---:|---:|
| Three choices | Human | 75.50 | 57.92 | 17.59 | 0.674 | 0.629 |
| Three choices | Wang | 74.65 | 67.01 | 7.64 | 0.638 | 0.621 |
| Four choices | Human | 82.28 | 51.94 | 30.34 | 0.832 | 0.796 |
| Four choices | Wang | 81.72 | 70.01 | 11.71 | 0.678 | 0.668 |

The [confidence differences](files/distributions_confidence.csv) pair correct and incorrect means within each contributing unit. The primary C1 screen left 8,350 and 11,117 human reports and 4,004 and 5,447 defined model scores. [AUROC2](files/distributions_auc.csv) is the probability that a correct response outranks an error on confidence, counting equal scores as half. It describes ranking. A gap in mean scores can differ even when rankings are similar.

For within-condition AUROC2 we first compared responses in the same unit, category and level. We averaged defined scores across conditions per unit and then averaged units. Correct responses and errors were both present in 299/300 human and 150/150 Wang unit–conditions for three choices, and 312/400 and 194/200 for four. The resulting difference was −0.008 [−0.038, 0.023] for three choices and −0.128 [−0.171, −0.076] for four. The two populations need not support every comparison equally.

Before applying C1, there were 5,132 and 6,874 defined Wang scores. The human sensitivity analysis uses all DT3-retained reports. The within-condition difference without C1 was +0.004 [−0.026, 0.034] and −0.103 [−0.146, −0.049]. Eligibility can matter considerably in individual cells. In the four-choice cow condition at 92% replacement, 51 of 80 C1-eligible model paths had defined scores. The Wang cell AUROC2 was 0.433, compared with 0.751 before the restriction. This difference compares selected subsets of observations.

## Checks and uncertainty

The analysis uses the frozen task-specific departure offset and neural latency relative to 50 ms. It checks the archived timing, C1 masks and complete repeated-image layout. The human readers reuse the [A36 timing](../A36_human/behavior.py) and [confidence](../A36_human/confidence.py) routines so that score ties retain the published interpretation. It reproduces the eight [A08 widths](../../02_timing/A08_departure/files/timing_width_summary.csv), all twelve [A09 AUROC2 estimates](../../03_confidence/A09_auroc/files/confidence_AUROC2_summary.csv), A36 human timing and confidence summaries, and [A39 counts](../../05_neural/A39_wang/files/wang_cells.csv).

We resampled 20 people and ten repeats independently with replacement 10,000 times per task, retaining all conditions of each sampled unit. The same draws apply across levels, measures and paired changes. Seeds were 40064 and 40065. Intervals are pointwise 95% percentiles conditional on these images, fits and screening rules. New intervals can differ slightly from earlier analyses with other resampling seeds. Blank values indicate unavailable comparisons or no qualifying observations. SEM columns describe variability across contributing units. In the timing table they apply to width, in the quintile table to accuracy, and in the gap and confidence tables to the respective paired differences.

Run [distributions.py](distributions.py) from this directory with the authorized DT3 exports and the dependencies specified for this analysis. The output contains aggregate values only.

```sh
python -B distributions.py --data-dir INPUT --out rebuild
```
