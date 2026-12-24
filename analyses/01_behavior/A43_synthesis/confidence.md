# Human and Wang confidence in 35 conditions

[All estimates and tests](files/confidence_tests.csv) · [Analysis and verification code](confidence.py) · [Original behavioral fit](../A40_fit/README.md) · [Other statistical tests](statistical_evidence.md)

## Finding

Seven of the 35 two-sided comparisons had unadjusted p < .05. One remained below .05 after Holm correction across all 35. At 92% foreground replacement in the three-choice task, the fitted Wang model assigned higher confidence to dog images than people did.

| Estimate | Three-choice dog at 92% |
|---|---:|
| Mean human confidence | 45.22 |
| Mean Wang confidence | 65.39 |
| Wang minus human, points on a 0–100 scale | +20.16 |
| Pointwise 95% Welch interval | [9.98, 30.35] |
| Welch t and degrees of freedom | 4.1425, 19.0846 |
| Two-sided raw p | .000549 |
| Holm p, 35 comparisons | .0192 |
| Bonferroni interval with 95% family coverage | [2.04, 38.29] |
| Defined human and model reports | 440 and 192 |
| Eligible images and model paths | 22 and 220 |

Differences use unrounded means. All four-choice adjusted p values exceeded .05. The 34 other tests leave equivalence unresolved. These comparisons are exploratory and do not change either task's original assessment.

## Methods and limits

Each of 20 participants and ten independent simulation repeats contributed one mean within each category and replacement level. The C1 mask was fixed before repeated evaluation. We retained only defined ratings. This gave 15 three-choice and 20 four-choice comparisons, each with complete unit means. The point estimate weights each repeat equally. The original fit pooled valid model paths within a condition, so the estimates may differ when coverage varies. For the example above the pooled Wang mean was 65.38.

We applied two-sided unequal-variance Welch tests with Welch–Satterthwaite degrees of freedom. The signed gap and its confidence interval are in confidence points. The standard error is the square root of the sum of squared observer and repeat standard errors. The Holm family includes all 35 confidence tests across both tasks. The previously reported accuracy and departure comparisons have separate, unchanged families. Pointwise intervals use the usual .05 two-sided level. We also give a separate set of Bonferroni intervals at .05/35 per contrast for readers who need simultaneous coverage. These are distinct from the Holm adjustment of p values.

The same human cohort and stimuli informed model selection and evaluation. The tests condition on the chosen model, images, eligibility rules and available responses. They distinguish sampling variation across people and simulation repeats and do not include stimulus sampling or refitting uncertainty. They assess differences in mean confidence. The [individual benchmarks](../../03_confidence/A11_groups/analysis.md) address agreement in image rankings and confidence groups.

## Reproduction

From this record, run `python -B confidence.py` with SciPy to verify the saved table using the [archived equal-unit gaps and standard errors](../A40_fit/files/cell_intervals.csv) and [report counts](../A40_fit/files/fit_cells.csv). Add `--write` to rebuild the table. The optional `--data-dir` argument takes the restricted DT3/C1 input directory and verifies all 35 tests directly from participant and repeat means using the A40 loader and SciPy. No individual reports are exported. See the [tested environment](requirements.txt).
