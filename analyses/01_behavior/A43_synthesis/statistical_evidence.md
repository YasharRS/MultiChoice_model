# Statistical evidence for the R10 behavioral fits

[All 35 conditions and local tests](files/fit_conditions.csv) · [All 40 group tests](files/fit_tests.csv) · [Verification code](behavioral_fit.py)

The original evaluation assessed mean absolute errors in accuracy and cursor-departure time. Confidence was secondary. This guide combines existing analyses of the same participants, images and ten repeats. It adds no fitted parameters, newly selected outcomes or independent dataset.

## Human data

In [the human experiment](../A36_human/stats.md), 20 people per task contributed complete category-by-replacement means. Within each task, the Greenhouse–Geisser corrected effect of replacement was significant for all three outcomes (each p < .001). Partial eta squared for accuracy, departure and confidence was .766, .422 and .829 with three choices and .835, .594 and .798 with four. Category interacted with replacement for confidence in both tasks and for accuracy in three choices at nominal .05. The human ANOVAs had no further multiplicity control. These tests characterize the human targets. They cannot validate the model.

The eight paired human contrasts share a Holm correction. At 92% versus 68% replacement, mean within-person departure increased by 171.56 and 169.63 ms, with paired t(19) = 4.33 and 5.32 and Cohen's dz = .97 and 1.19. Confidence fell by 32.37 and 19.12 points. The remaining four contrasts compare correct responses with errors. All eight adjusted p values were below .001. The paired tests weight people equally. The departure targets used in fitting pool retained trials within condition, explaining the slightly different increases of 171.89 and 168.67 ms.

## Human and Wang

- [All 35 conditions](files/fit_conditions.csv) include the 15 three-choice and 20 four-choice cells with all three outcomes. Gaps are Wang minus human. The crossed limits are pointwise 95% intervals over participants, objects and simulation repeats. Each sampled object carries its views at all levels. The 105 intervals have no family correction.
- [Local tests](../A40_fit/files/cell_intervals.csv) compare 20 participant means with ten simulation-repeat means. The two-sided Welch tests use separate Holm families of 30 and 40 across accuracy and departure, with the images fixed. Only three accuracy differences met the adjusted .05 criterion. Wang exceeded the human mean for three-choice cow at 74% and 80% (adjusted p = .0245 and .0025), and four-choice pear at 68% (p = .0407). The other tests leave equivalence unresolved.
- [Changes between the endpoints](files/endpoints.csv) show that three-choice slowing fell short by 125.64 ms (pointwise 95% interval 44.78 to 217.02) and the confidence decline fell short by 18.31 points (10.05 to 26.23). Four other intervals included zero. Report all six changes.
- [Response distributions](../A40_fit/files/coverage_summary.csv) include all named alternatives and an unresolved outcome. Average total variation was 10.44 and 9.83 percentage points. Its pointwise bounds resample people and repeats with fixed images. This distance is necessarily at least the absolute accuracy gap. Its magnitude alone is not a significance test.

### Secondary confidence comparisons

[Direct confidence tests](confidence.md) use a new, separate family of 35 two-sided Welch tests comparing participant and simulation repeat means. The [condition table for confidence](files/confidence_tests.csv) includes coverage, effect estimates, pointwise intervals, Bonferroni simultaneous intervals and Holm-adjusted p values. One comparison remained below .05. The accuracy and departure tests and all 40 group tests are unchanged.

## Wang and the simple accumulator

[Participant tests](../../04_statistics/A44_strengths/methods.md) hold stimuli and predictions fixed. The paired Brier tests and model-by-replacement interactions share a four-test Holm correction. Both interactions passed (adjusted p < .001). A separate Holm family covers ten follow-ups. Interpreting a level required both the interaction and the corresponding follow-up to pass. Lower loss favored Wang at all five three-choice levels and at 86% and 92% in four choices.

[Joint bootstrap comparisons](../../04_statistics/A44_strengths/files/primary.csv) resample participants, objects and independent model repeats in 50,000 draws per task. Two exploratory advantages survived Bonferroni adjustment across six contrasts. Three-choice Brier loss was lower by 0.0594 [0.0217, 0.0875], although both systems scored worse than uniform choice. Four-choice correct timing width was 55.86 ms closer to the human value [6.63, 74.00]. The actual widths were 403.91, 143.93 and 88.07 ms for people, Wang and the accumulator. The four-choice Brier interval included zero and the estimated advantage reversed on fully resolved images. All six [original MAE intervals](../../05_neural/A17_accumulator/files/conditional_intervals.csv) included zero.

[Within-model timing concordance](../../04_statistics/A44_strengths/neural.md) and [object-deletion refits](../../04_statistics/A44_strengths/predict.md) are exploratory. The four-choice concordance change was +6.62 percentage points [4.21, 8.92] across dependent same-image, same-choice pairs. All six incremental estimates for early Wang features had refit intervals spanning zero.

## Reading and reproducing the tables

- In `fit_conditions.csv`, each row has a unique task, category and replacement combination. Fields ending in `unit_mean_gap` use equal-unit means for the Welch comparison. Fields ending in `gap` without that qualifier use the original fit weights. The `tv_fixed` limits use fixed images. `resolved_gap_pp` excludes unresolved model paths. `accumulator_minus_wang_brier` uses an opposite sign convention to the human comparisons. Positive values favor Wang.
- In `fit_tests.csv`, the 40 rows comprise 18 human ANOVA effects, eight paired human contrasts, two overall paired Brier tests, two Brier interactions and ten paired follow-ups. For F tests, the two degrees of freedom and `p_base` incorporate the Greenhouse–Geisser correction. For t tests, `df1` gives the paired degrees of freedom. An empty adjusted field means that there was no family correction. The effect size is partial eta squared for F and Cohen's dz for paired t.
- Run `python -B behavioral_fit.py` from this directory to verify the tables against A36, A40, A43 and A44. The check rebuilds response distances from counts, compares task MAEs and recomputes all five Holm families. Use `--write` to regenerate the CSVs. Re-estimation from individual observations requires the authorized records described in the linked analyses.
