# Human behavior across 35 conditions

- ID | A36
- Status | Reported
- Context | Human reference for R10, steps 1.1–1.5

## Analysis

This analysis reconstructs human eligibility, estimates responses to each category at five replacement levels and examines choice errors, cursor departure, confidence and session order. Twenty people completed each task. All 105 means and 105 participant standard errors matched the human targets for R10.

## Finding

With replacement increasing from 68% to 92%, accuracy fell by 26.63 and 28.34 percentage points in the three- and four-choice tasks. Mean cursor departure increased by 172 and 169 ms. Confidence fell by 32.37 and 19.12 points. Within the same participant and condition, confidence discriminated correct choices from errors, and accuracy was lower in the slowest fifth of departures than in the fastest fifth.

## Exploratory result

The slowest-versus-fastest accuracy gap narrowed with degradation in the three-choice task and widened in the four-choice task. We selected the comparison after inspecting the curves. Stimuli differ between tasks, and the analysis cannot isolate the effect of the number of choices or establish a causal role for timing.

## Evidence

- [Four-page illustrated report](<files/human_behavior.pdf>)
- [Methods, findings and reproduction](<README.md>)
- [Screening, order and participant variation](<quality.md>)
- [Confidence and discrimination](<confidence.md>)
- [Repeated-measures analyses and paired contrasts](<stats.md>)
- [Condition means — PDF](<files/profiles.pdf>)
- [Condition means — SVG](<files/profiles.svg>)
- [Confusion matrices and response frequencies — PDF](<files/choices.pdf>)
- [Confusion matrices and response frequencies — SVG](<files/choices.svg>)
- [Timing, confidence and accuracy — PDF](<files/timing_confidence.pdf>)
- [Timing, confidence and accuracy — SVG](<files/timing_confidence.svg>)
- [Participant variation and block changes — PDF](<files/blocks.pdf>)
- [Participant variation and block changes — SVG](<files/blocks.svg>)
- [Eligibility and missingness](<files/quality_flow.csv>)
- [Presentation sequences](<files/quality_orders.csv>)
- [Distribution of participant means](<files/quality_participants.csv>)
- [Block estimates](<files/quality_blocks.csv>)
- [Block contrasts and order weighting](<files/quality_contrasts.csv>)
- [Estimates, support and uncertainty across 35 conditions](<files/human_cells.csv>)
- [Estimates by replacement level](<files/level_means.csv>)
- [Changes from 68% to 92%](<files/endpoint_changes.csv>)
- [Response counts and error shares](<files/choices.csv>)
- [Direction of paired errors](<files/asymmetry.csv>)
- [Response and presentation frequencies](<files/response_bias.csv>)
- [Departure percentiles, clicks and movement durations](<files/timing.csv>)
- [Accuracy by departure quintile](<files/accuracy_by_time.csv>)
- [Slowest minus fastest accuracy](<files/timing_contrast.csv>)
- [Exploratory change in the timing contrast](<files/timing_change.csv>)
- [Confidence by outcome](<files/confidence_gap.csv>)
- [Confidence before and after C1 by condition](<files/confidence_sensitivity.csv>)
- [Accuracy by confidence quintile](<files/accuracy_by_confidence.csv>)
- [Confidence discrimination](<files/auroc2.csv>)
- [Support for within-condition discrimination](<files/cell_support.csv>)
- [Repeated-measures ANOVA](<files/anova.csv>)
- [Paired tests](<files/paired.csv>)
- [Statistical checks](<files/validation.csv>)
- [Screening and order code](<quality.py>)
- [Condition estimates, choices and timing code](<behavior.py>)
- [Confidence code](<confidence.py>)
- [Statistics code](<stats.py>)
- [Figure generation code](<plots.py>)
- [Report assembly code](<report.py>)
- [Python dependencies](<requirements.txt>)
