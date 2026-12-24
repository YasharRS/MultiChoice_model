# Stability of the R10 fit across samples, visual inputs and decision rules

- ID | A42
- Status | Reported
- Context | R10 sensitivity across 35 conditions and 105 behavioral comparisons

## Analysis

We evaluated every nonempty subset of ten recorded repeats, seven resampling schemes, single Conv3 site and membership deletions, changes to input timing, alternative decision criteria and reporting scales. We also tested the sensitivity of visual layer correlations to condition composition. The frozen analysis covers 25,109 eligible human trials and 12,600 model paths.

## Finding

Every repeat subset retained both primary numerical margins. Resampling participants and repeats kept both MAEs within reference in 91.82% and 97.38% of draws. Adding object variation reduced these fractions to 34.24% and 50.90%. Objects contributed the largest isolated fluctuations in accuracy gaps in every condition. Participants did so for departure time.

The three-choice slowdown deficit persisted across readers and its crossed interval excluded zero. A small shift of the decision gate changed 128 three-choice outcomes. Reducing the four-choice rate threshold by 10% changed 129 outcomes. Delaying the visual schedule by 16.7 ms while holding activity fixed reversed the task ordering of three-way agreement on errors.

## Limits

The tests describe the recorded sample and the settings examined. No retraining, refitting or new neural simulation was performed. Offline evidence and reader checks cannot identify how the circuit would respond to altered synaptic or membrane parameters. The original three-choice coverage failure remains. Pointwise comparisons and numerical references do not establish generalization or revise the original acceptance decisions.

## Evidence

- [Ten-page illustrated report](<files/stability.pdf>)
- [Results and all figures](<README.md>)
- [Definitions, assumptions and reproduction](<methods.md>)
- [All 35 conditions](<files/stability_cells.csv>)
- [Stability across outcome and task](<files/stability_summary.csv>)
- [Repeat interpretation](<repeats.md>)
- [All subset sizes and disjoint comparisons](<files/repeats_summary.csv>)
- [Repeat subset ranges by condition](<files/repeats_cells.csv>)
- [Repeat subset ranges by replacement](<files/repeats_levels.csv>)
- [Each omitted repeat and coverage](<files/repeats_drop.csv>)
- [Brier score and finite repeat correction](<files/repeats_brier.csv>)
- [Sampling interpretation](<sampling.md>)
- [All seven resampling schemes](<files/sampling_summary.csv>)
- [Joint primary comparisons](<files/sampling_joint.csv>)
- [Conditional sign stability and uncertainty](<files/sampling_cells.csv>)
- [Single omissions and equal object weights](<files/sampling_influence.csv>)
- [Removing categories and replacement levels](<files/sampling_omissions.csv>)
- [Input interpretation](<visual.md>)
- [Reconstructed schedules and dose checks](<files/visual_checks.csv>)
- [Conv3 site and membership deletions](<files/visual_deletions.csv>)
- [Sharpness, gain and delay](<files/visual_sweep.csv>)
- [Correlation stability across visual layers](<files/layer_checks.csv>)
- [Independent readout audit](<files/readout_checks.csv>)
- [Reader settings, errors and control outcomes](<files/readout_summary.csv>)
- [Reader effects in each condition](<files/readout_cells.csv>)
- [Paired changes and response support](<files/readout_support.csv>)
- [Joint effects of window, rate and gap](<files/joint_changes.csv>)
- [Offsets and confidence scaling](<files/mappings.csv>)
- [Repeat enumeration code](<repeats.py>)
- [Sampling and influence code](<sampling.py>)
- [Input sensitivity code](<visual.py>)
- [Visual layer adjustment code](<layers.py>)
- [Archived spike replay](<replay_counts.py>)
- [Independent reader reconstruction](<validate_readers.py>)
- [Scoring and reporting maps](<readouts.py>)
- [Combined condition grid](<combine.py>)
- [Figure production](<plots.py>)
- [Report assembly](<report.py>)
- [Public verification](<verify.py>)
- [Pinned dependencies](<requirements.txt>)
- [Figure 1 · Repeat subsets · 173.8 × 164 mm](<files/repeat_range.pdf>)
- [Figure 1 · Editable SVG master](<files/repeat_range.svg>)
- [Figure 2 · Sampling intervals · 173.8 × 164 mm](<files/sampling.pdf>)
- [Figure 2 · Editable SVG master](<files/sampling.svg>)
- [Figure 3 · Direction across samples · 173.8 × 164 mm](<files/sign_map.pdf>)
- [Figure 3 · Editable SVG master](<files/sign_map.svg>)
- [Figure 4 · Visual input · 173.8 × 164 mm](<files/visual.pdf>)
- [Figure 4 · Editable SVG master](<files/visual.svg>)
- [Figure 5 · Choice, time and controls · 173.8 × 164 mm](<files/readout.pdf>)
- [Figure 5 · Editable SVG master](<files/readout.svg>)
- [Figure 6 · Local shifts by condition · 173.8 × 164 mm](<files/local_map.pdf>)
- [Figure 6 · Editable SVG master](<files/local_map.svg>)
- [Figure 7 · Response coverage and deadlines · 173.8 × 164 mm](<files/selection.pdf>)
- [Figure 7 · Editable SVG master](<files/selection.svg>)
- [Figure 8 · Reporting scales · 173.8 × 164 mm](<files/mappings.pdf>)
- [Figure 8 · Editable SVG master](<files/mappings.svg>)
- [Figure 9 · Error histories · 173.8 × 164 mm](<files/histories.pdf>)
- [Figure 9 · Editable SVG master](<files/histories.svg>)
- [Figure 10 · Early visual associations · 173.8 × 164 mm](<files/layers.pdf>)
- [Figure 10 · Editable SVG master](<files/layers.svg>)
