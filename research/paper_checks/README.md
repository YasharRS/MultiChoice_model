# Supplemental checks for the fitted models

The scripts read the fixed predictions and print aggregate JSON to standard output. They do not train the models, modify archived outputs or start simulations. Run from the model repository root with Python 3.12 and the versions in [requirements-replay.txt](../../publication/r10/requirements-replay.txt). Keep assertions enabled.

## Restricted inputs

Keep participant files and trial logs outside this repository. Authorized users need the two screened behavioral tables (`behavioral_3class_DT3_C1.csv`, `behavioral_4class_DT3_C1.csv`) and, for the display analysis, the matching `display_timing_4class.npz` from the study archive. Both scripts also read `by_condition.csv` from the manuscript's accumulator data or the [comparison output](../../publication/wang_simple/README.md). The input locations below are examples.

```sh
python -B research/paper_checks/checks.py --data ../restricted/data --paper-data ../comparison --r10 publication/r10
python -B research/paper_checks/timing_sensitivity.py --data ../restricted/data --paper-data ../comparison --timing ../restricted/display_timing_4class.npz
```

The timing file stores 60 blocks by 240 trials in the order that each block first appears in the screened table. Columns correspond to the original within-block trial number. The arrays `duration_ms` and `expected_ms` hold image-to-blank onset intervals and expected frame lengths. The Boolean array `missed` marks positive image-onset missed-flip flags. Six blocks lack logs and use missing durations. The `screened_sha256` entry binds the file to the exact four-choice CSV, including row order and line endings.

## Interpretation

- `checks.py` compares human cell means with the archived Wang and accumulator values. Error vectors report accuracy in percentage points, cursor departure in milliseconds and confidence in rating points. It also checks the median constant departure time, the range of model times and sensitivity to a metadata discrepancy. Removing the C1 image restriction retains DT3 and requires defined ratings. Spearman correlations use matched images after centering by category and degradation level.
- `timing_sensitivity.py` evaluates three separate post hoc exclusions in 18 participants with logs (12,896 screened trials). Both sides of each comparison use the same participant and condition pairs for confidence. The narrower frame window leaves 359 such pairs. Reweighting restores each participant's original share of trials in each condition for accuracy and departure. Software intervals cannot establish physical stimulus duration.

The analyses describe the fitted participants and images. Without access to restricted records, use the [R10 replay](../../publication/r10/README.md) to check model outputs separately.
