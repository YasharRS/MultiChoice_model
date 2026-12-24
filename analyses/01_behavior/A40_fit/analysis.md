# Human and Wang fit across conditions, images and observers

- ID | A40
- Status | Reported
- Context | R10 fit across 35 conditions and matched observations

## Analysis

We reconstructed 105 paired estimates for accuracy, cursor departure and confidence from 25,109 eligible human trials and 12,600 frozen Wang paths. We also compared responses, timing distributions, confidence on errors, matched images and individual observers.

## Finding

Accuracy MAEs were 5.12 and 3.61 percentage points and departure MAEs were 48.20 and 33.17 ms. All four primary point estimates met the numerical margins. In the three-choice task the departure slowdown fell short of the human change by 125.64 ms. In four choices, confidence on errors averaged 70.01 in Wang and 51.94 in humans.

Accuracy ranks correlated at 0.752 and 0.916 across conditions. After removing condition means, the corresponding image correlations were −0.004 and 0.265.

## Limits

The three-choice upper accuracy estimate exceeded its margin and repeat ten fell below the confidence coverage guard. All repeats remain included. The three-choice image assignment has residual uncertainty. The results describe the fitted samples, with no new training, fitting or validation cohort.

## Evidence

- [Eight-page report](<files/fit.pdf>)
- [Findings and figures](<README.md>)
- [Definitions, uncertainty and reproduction](<methods.md>)
- [Distribution and confidence analysis](<distributions.md>)
- [Matched-image analysis](<images.md>)
- [Participant comparisons](<participants.md>)
- [Full 35-condition table](<files/fit_cells.csv>)
- [All 105 differences, intervals and diagnostic tests](<files/cell_intervals.csv>)
- [Fit metrics and reference margins](<files/fit_summary.csv>)
- [Frozen network, readout and calibration](<files/configuration.csv>)
- [Repeat-level coverage and fit](<files/sensitivity.csv>)
- [Five-level profiles](<files/profiles.csv>)
- [Changes by category and task](<files/changes.csv>)
- [Squared error components](<files/residual_components.csv>)
- [Simple reference predictions](<files/benchmarks.csv>)
- [Response shares by alternative](<files/choice_shares.csv>)
- [Coverage, time limits and response distributions](<files/coverage.csv>)
- [Coverage by replacement](<files/coverage_summary.csv>)
- [Departure distributions](<files/distributions_timing.csv>)
- [Time quintiles](<files/distributions_quintiles.csv>)
- [Slow versus fast responses](<files/distributions_gaps.csv>)
- [Confidence by outcome](<files/distributions_confidence.csv>)
- [Confidence discrimination](<files/distributions_auc.csv>)
- [Distributions by condition](<files/distributions_cells.csv>)
- [Distribution contrasts](<files/distributions_differences.csv>)
- [Matched-image correlations](<files/images_ranks.csv>)
- [Image coverage by condition](<files/images_cells.csv>)
- [Image selection and screen sensitivity](<files/images_sensitivity.csv>)
- [Choice probabilities by condition](<files/images_choices.csv>)
- [Choice score intervals](<files/images_choice_intervals.csv>)
- [Individual condition profiles](<files/participants_profiles.csv>)
- [Participant comparisons by condition](<files/participants_cells.csv>)
- [Individual image agreement](<files/participants_images.csv>)
- [Profiles PDF](<files/profiles.pdf>)
- [Profiles SVG](<files/profiles.svg>)
- [Condition differences PDF](<files/residuals.pdf>)
- [Condition differences SVG](<files/residuals.svg>)
- [Fit diagnostics PDF](<files/diagnostics.pdf>)
- [Fit diagnostics SVG](<files/diagnostics.svg>)
- [Choices PDF](<files/choices.pdf>)
- [Choices SVG](<files/choices.svg>)
- [Timing PDF](<files/timing.pdf>)
- [Timing SVG](<files/timing.svg>)
- [Confidence PDF](<files/confidence.pdf>)
- [Confidence SVG](<files/confidence.svg>)
- [Image comparisons PDF](<files/images.pdf>)
- [Image comparisons SVG](<files/images.svg>)
- [Individual comparisons PDF](<files/participants.pdf>)
- [Individual comparisons SVG](<files/participants.svg>)
- [Condition fit and resampling code](<fit.py>)
- [Response distributions and coverage code](<choices.py>)
- [Timing and confidence code](<distributions.py>)
- [Matched-image code](<images.py>)
- [Participant comparison code](<participants.py>)
- [Plotting code](<plots.py>)
- [Report generator](<report.py>)
- [Public verification](<verify.py>)
- [Python dependencies](<requirements.txt>)
