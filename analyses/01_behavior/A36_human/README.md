# Human behavior across 35 conditions

[Four-page report](files/human_behavior.pdf) · [35 condition estimates](files/human_cells.csv) · [All tables, figures and scripts](analysis.md) · [Catalog](../../README.md)

As more foreground pixels were replaced, participants made more errors, moved later and reported less confidence. **These three trends held at every successive level after averaging over categories in each task.** The pattern of errors and the association between timing and accuracy also varied across conditions.

This analysis covers the human reference for R10. It includes 15 three-choice and 20 four-choice conditions at 68%, 74%, 80%, 86% and 92% replacement. Each task had 20 participants and each condition had 36 images. The category and image sets differed across tasks. Differences between tasks cannot be attributed solely to the number of choices.

| Change from 68% to 92% | Three choices | Four choices |
|---|---:|---:|
| Accuracy (%) | 69.69 → 43.06 | 93.43 → 65.09 |
| Difference in percentage points (pp) | −26.63 [−31.52, −21.28] | −28.34 [−33.45, −23.73] |
| Cursor departure (ms) | 608.02 → 779.91 | 468.84 → 637.52 |
| Difference in ms | +171.89 [101.29, 251.92] | +168.67 [113.54, 234.40] |
| Confidence (0–100) | 77.51 → 45.13 | 82.82 → 63.70 |
| Difference in points | −32.37 [−37.70, −26.61] | −19.12 [−22.92, −15.10] |

Differences use unrounded estimates. Brackets give pointwise 95% percentile intervals from 10,000 resamples of participants within task, preserving each person's data across conditions. Images and screens stay fixed. Within a condition, accuracy and departure pool trials. Confidence averages eligible reports per participant and then weights people equally. Level summaries weight categories equally. [Level means](files/level_means.csv) · [Endpoint changes by category and task](files/endpoint_changes.csv)

![Accuracy, cursor departure and confidence by category and replacement](files/profiles.svg)

## 1.1 · Eligibility and measurement

Of 25,200 trials, 25,109 passed the DT3 departure screen. Of those, 19,467 passed the additional C1 confidence screen. All 105 human means and 105 participant standard errors matched the R10 reference. We retained departures under 100 ms in line with the original analysis. The prior four-choice [display audit](../../03_confidence/A16_sensitivity/files/display_timing_4choice.csv) covered 18 people with logs. We did not add a display-based exclusion. [Screening rules and order checks](quality.md) · [Trial counts](files/quality_flow.csv)

## 1.2 · Choices and errors

On the 720 three-choice cow trials at 80% replacement, participants chose cow 367 times (50.97%), dog 162 times (22.50%) and horse 191 times (26.53%). Horse accounted for 54.11% of the 353 errors. This supplies the human side of [N01](../N01_figure4_cow/analysis.md). See [A37](../../05_neural/A37_vision/bridge.md) for the comparison with Wang.

An error can be more frequent in one direction than the other. With four choices at 92%, participants called a cow a cup on 18.54% of cow trials and a cup a cow on 10.67% of cup trials. The difference of 7.87 pp [0.72, 14.76] is an illustrative contrast drawn from 45 pairs. Those intervals have no correction for multiple comparisons. The response bias curves show the percentage of trials with a given response minus the percentage with that category presented. They alone cannot establish a decision preference. [Response counts](files/choices.csv) · [Paired directions](files/asymmetry.csv) · [Response frequencies](files/response_bias.csv)

![Ten choice matrices and response proportions relative to presented frequencies](files/choices.svg)

## 1.3 · Timing and accuracy

Departure measures the first cursor exit from the central region. The final click follows movement. On average, departures on error trials were 146 ms later with three choices and 272 ms later with four. Errors also had broader departure distributions. The mean within-person 90th minus 10th percentile spanned 869 ms on errors versus 643 ms on correct trials with three choices, and 905 versus 404 ms with four. [Departure, click and movement times](files/timing.csv)

We ranked departures separately within each participant, category and replacement level. Ties share a midrank. We averaged quintile accuracies across conditions and then across participants. From the fastest to the slowest fifth, average accuracy went from 64.43% to 46.29% with three choices and 90.11% to 69.57% with four. The differences were −18.14 pp [−23.10, −13.09] and −20.54 pp [−24.50, −16.57]. Image difficulty can still vary within a condition. A causal effect of waiting cannot be inferred. [Quintiles](files/accuracy_by_time.csv) · [Within-person contrasts](files/timing_contrast.csv)

**Exploratory analysis selected after inspecting the curves.** How did the slowest-minus-fastest accuracy difference change with replacement?

| Task | Gap at 68% | Gap at 92% | Change [95% interval] | Holm p | Range after omitting each person in turn |
|---|---:|---:|---:|---:|---:|
| Three choices | −23.57 pp | −7.38 pp | +16.19 [7.86, 25.48] | 0.0042 | +13.53 to +17.54 pp |
| Four choices | −14.11 pp | −27.32 pp | −13.21 [−23.21, −3.21] | 0.0205 | −15.41 to −11.09 pp |

Each [paired test](files/timing_change.csv) compares the 92% and 68% gaps within one task. Holm adjustment covers only these two two-sided tests. It does not account for selecting this question after seeing the data. We did not test a between-task interaction. For the future R10 comparison, a useful question is whether the model captures how the slowest responses change with degradation.

## 1.4 · Confidence and accuracy

Confidence was higher on correct responses at every level. Within the same person and condition, the average probability of rating a correct choice above an error, with half credit for ties, was 0.629 and 0.796 (AUROC2). Only 299 of 300 and 312 of 400 participant–condition combinations had both outcomes. A missing estimate often reflects too few errors. Confidence discrimination and probability calibration answer different questions. [Estimates and interpretation](confidence.md) · [Coverage by condition](files/cell_support.csv)

**The confidence decline persists without C1, but its size depends on the screen.** With DT3 alone, confidence fell by 30.61 points with three choices and 24.03 with four. Adding C1 changed those drops to 32.37 and 19.12. At 92% replacement only 57 of 144 four-choice images were eligible. The earlier [equipment and order audit](../../06_audits/A24_order/order.md) also identified an uncertainty about the three-choice scoring ring. [Confidence sensitivity by condition](files/confidence_sensitivity.csv)

![Departure distributions, confidence discrimination, conditional accuracy and error contrasts](files/timing_confidence.svg)

## 1.5 · Participants, session order and statistical checks

Accuracy increased by 8.03 and 4.41 pp between the first and last blocks. The increases fell to 5.21 and 2.98 pp with equal weighting of distinct presentation orders. Repeated orders limit how well these changes identify practice or fatigue. The [order audit](quality.md) covers image assignment uncertainty and variation across participants. The left panels below show condition-balanced means ±1 SEM. The right panels show medians, interquartile ranges and 10th to 90th percentiles of participant means.

![Block changes and distributions of participant means](files/blocks.svg)

The [statistical review](stats.md) reproduced 18 repeated-measures ANOVA effects and eight paired tests. Category interacted with replacement for confidence in both tasks and for accuracy with three choices. Neither departure interaction met the nominal threshold. Thus the most useful targets for later comparison include category-specific confidence profiles and the three-choice accuracy profile, alongside the overall trends. The observations alone cannot identify a neural mechanism.

## Reproduction and files

Run the commands from this folder with Python 3.13. Use a separate output folder. The public tables are sufficient for the figures and the four-page report. The report text describes this fixed cohort. Recheck interpretations before using it for other data. Arial regular and bold must be installed.

```sh
python -m pip install -r requirements.txt
python -B plots.py --source files --out rebuild
python -B report.py --source rebuild --out rebuild/human_behavior.pdf
```

To reproduce the aggregate tables, authorized users need the selected pre-screen CSV and the two screened exports named `behavioral_3class_DT3_C1.csv` and `behavioral_4class_DT3_C1.csv`. Replace INPUT and SELECTED.csv below with their local locations. Keep the scripts in the repository so they can check the archived references. The pinned pandas version preserves the original numeric parsing for confidence ties.

```sh
python -B quality.py --data-dir INPUT --trials SELECTED.csv --out rebuild
python -B behavior.py --data-dir INPUT --out rebuild
python -B confidence.py --data-dir INPUT --out rebuild
python -B stats.py --data-dir INPUT --out rebuild
python -B plots.py --source rebuild --out rebuild
python -B report.py --source rebuild --out rebuild/human_behavior.pdf
```

The analyses check the frozen screens, 35 human conditions, ten choice matrices, six endpoint changes, four timing widths, confidence discrimination, 24 order contrasts and the [statistical reference fields](files/validation.csv). These are reproducibility checks on the same data. No model was rerun or refitted. The public package contains only aggregate results, analysis code and documentation. See [data access](../../../research/r10_review/REPRODUCIBILITY.md).

| Figure at final size | Vector PDF | Editable SVG |
|---|---|---|
| Condition means · 173.8 × 165 mm | [PDF](files/profiles.pdf) | [SVG](files/profiles.svg) |
| Choices · 173.8 × 152 mm | [PDF](files/choices.pdf) | [SVG](files/choices.svg) |
| Timing and confidence · 173.8 × 165 mm | [PDF](files/timing_confidence.pdf) | [SVG](files/timing_confidence.svg) |
| Participants and blocks · 173.8 × 139 mm | [PDF](files/blocks.pdf) | [SVG](files/blocks.svg) |

Intervals use whole-participant resampling with fixed seeds. Timing and choice summaries use 10,000 draws, confidence discrimination and outcome contrasts use 4,000, and the session contrasts use 20,000. The intervals are conditional on observed images and schedules. They do not quantify uncertainty for new stimuli.

[Human and Wang comparisons across the same 35 conditions](../A40_fit/README.md)
