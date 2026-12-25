# Replaying the decision windows

[Catalog entry](analysis.md) · [R10 release](../../../publication/r10/README.md) · [Reference replay method](../../04_statistics/A42_stability/methods.md)

Both sweeps use the same archived spikes. The first uses decision windows of 20, 50, 100 and 195 ms. The expanded sweep adds 156 and 234 ms and tests two criteria at each alternative width. The original reader is included once per task. The two sweeps overlap and do not constitute independent experiments.

## Reading the tables

- **original** uses 20 ms for three choices and 195 ms for four.
- **window** keeps the original thresholds in Hz. With a selective population of size N, window W in ms and strict threshold h in Hz, the required minimum count is floor(N × W × h / 1000) + 1.
- **equal_counts** multiplies both thresholds in Hz by the original width divided by the new width. The minimum counts for the leader and its lead remain 1 and 15 in three choices, 469 and 24 in four.
- **changed_pct** counts all changes of named response or timeout status relative to the original on that path. A time change alone does not count. Mean absolute time shifts include only paths resolved under both rules.
- **before_full_history** counts choices whose available samples, including the decision tick, span fewer ticks than the configured window. **before_nominal_ms** compares the zero-based crossing time to the nominal window length.
- Accuracy treats timeouts as errors. Departure time requires a choice. Confidence requires the fixed C1 mask and a positive lead for that choice in the 50 ms ending at its new decision time. Coverage uses the C1 image count per repeat. Mean absolute errors weight the category-by-degradation cells equally.
- Each repeat has 20 background and 20 preferred-input controls. A control pass requires at most one background choice, at least ten preferred choices, preferred accuracy above chance and at least one correct response per category. Confidence coverage is evaluated separately.

## Reproduce

Run from this directory using Python 3.10 or later with NumPy, pandas and SciPy. Use the environment for [A42](../../04_statistics/A42_stability/requirements.txt) and an authorized R10 release containing the raw batch archives under 3class/raw and 4class/raw. Replace ASSETS with that directory and OUT with a separate working directory outside the checkout. The scripts read existing aggregate human summaries from A40. The second command checks overlapping settings against the first output in OUT.

```sh
python -B replay_windows.py --assets ASSETS --out OUT
python -B count_check.py --assets ASSETS --out OUT
```

Keep assertions enabled. The replay verifies archive digests and reproduces the original decisions, times, confidence and condition means. The validation tables count a second running-clock check on selected paths and controls from every batch. This selection depends on the tested readers, so the two checks can cover different numbers of paths. The scripts keep the path-level cache in a temporary directory and write only aggregates to OUT.
