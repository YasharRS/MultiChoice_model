# Wang and a simple accumulator across 35 conditions

- ID | A44
- Status | Reported
- Context | R10 strengths, six joint comparisons and supplementary tests of human behavior and neural activity

## Analysis

We compared choice probabilities, slowing with degradation and the spread of correct departures under shared sensory rates. Across two tasks, 50,000 bootstrap draws per task varied objects, participants and independent model repeats. Paired tests, model by replacement ANOVA and ten follow-ups assessed choice differences on the fixed images. Supplementary analyses examined early population activity, category references, other observers and held-out object prediction.

## Finding

Two of six Bonferroni-adjusted comparisons favored Wang. Three-choice Brier loss fell by 0.0594 [0.0217, 0.0875] relative to the accumulator. Four-choice absolute error in the width of correct departure times fell by 55.86 ms [6.63, 74.00]. With predictions fixed, 20 of 20 participants per task showed lower mean loss for Wang. The adjusted differences favored Wang at all five three-choice levels and at 86% and 92% in four choices.

## Limits

Three-choice loss remained worse than uniform and both models had narrow timing distributions. Allowing objects and repeats to vary left the four-choice Brier difference uncertain. These comparisons were chosen after inspecting summaries. The models differed in fitting and readout as well as network dynamics. The results do not isolate recurrence or establish performance in independent samples.

## Evidence

- [Brier scores with adjusted follow-ups PDF](<files/brier_by_level.pdf>)
- [Editable Brier scores and paired comparisons](<files/brier_by_level.svg>)
- [Comparison figure source](<../../01_behavior/A43_synthesis/competition_figures.py>)
- [Six-page illustrated report](<files/strengths.pdf>)
- [Overview with statistical results](<README.md>)
- [Manuscript text](<paper.md>)
- [Statistical definitions and reproduction](<methods.md>)
- [Behavioral benchmarks](<behavior.md>)
- [Same-image neural competition](<neural.md>)
- [Early predictions with refitting](<predict.md>)
- [All six contrasts and adjusted intervals](<files/primary.csv>)
- [Choice, timing and coverage for all 35 conditions](<files/cells.csv>)
- [Finite repeats and schedule sensitivity](<files/brier_checks.csv>)
- [Timing on shared images](<files/timing_checks.csv>)
- [Concentration and agreement terms](<files/choice_detail.csv>)
- [Paired t tests](<files/paired.csv>)
- [Repeated-measures ANOVA](<files/interaction.csv>)
- [Holm-adjusted paired follow-ups](<files/posthoc.csv>)
- [Changes in early choice and timing concordance](<files/neural.csv>)
- [All 144 time samples](<files/neural_trace.csv>)
- [Category benchmarks and correlations](<files/behavior_benchmark.csv>)
- [Individual observer benchmarks](<files/behavior_profiles.csv>)
- [Nested prediction gains](<files/predict_summary.csv>)
- [All 105 outcome and condition predictions](<files/predict_cells.csv>)
- [Prediction robustness and controls](<files/predict_sensitivity.csv>)
- [Figure 1 · Adjusted comparisons · 173.8 × 164 mm](<files/primary_effects.pdf>)
- [Figure 1 · Editable SVG](<files/primary_effects.svg>)
- [Figure 2 · Choice probabilities · 173.8 × 164 mm](<files/choice_patterns.pdf>)
- [Figure 2 · Editable SVG](<files/choice_patterns.svg>)
- [Figure 3 · Condition contrasts · 173.8 × 164 mm](<files/condition_grid.pdf>)
- [Figure 3 · Editable SVG](<files/condition_grid.svg>)
- [Figure 4 · Early competition · 173.8 × 164 mm](<files/competition.pdf>)
- [Figure 4 · Editable SVG](<files/competition.svg>)
- [Figure 5 · Human references · 173.8 × 164 mm](<files/comparators.pdf>)
- [Figure 5 · Editable SVG](<files/comparators.svg>)
- [Figure 6 · Held-out object prediction · 173.8 × 164 mm](<files/prediction.pdf>)
- [Figure 6 · Editable SVG](<files/prediction.svg>)
- [Primary resampling analysis](<primary.py>)
- [Choice loss decomposition](<choice_detail.py>)
- [Participant tests](<classical.py>)
- [Neural comparisons](<neural.py>)
- [Behavioral comparisons](<behavior.py>)
- [Prediction and refitting](<predict.py>)
- [Plot generation](<plots.py>)
- [Report assembly](<report.py>)
- [Offline audit](<verify.py>)
- [Tested dependencies](<requirements.txt>)
