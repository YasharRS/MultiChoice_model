# How does the decision window affect choice and response coverage?

- ID | A46
- Status | Reported
- Context | Exploratory sensitivity check on the fixed R10 readouts

## Analysis

We replayed all 5,400 three-choice and 7,200 four-choice paths with different trailing decision windows. The first sweep held the absolute firing-rate threshold and required lead in Hz fixed. The second included a control that kept the minimum spike counts for both criteria fixed by rescaling the thresholds. Gate, dwell, deadline, time alignment and the separate 50 ms confidence window were unchanged.

## Finding

Swapping the 20 and 195 ms decision windows at fixed Hz changed the choice or response status on 21.41% of three-choice and 17.68% of four-choice paths. With matched count thresholds those fractions were 6.65% and 20.85%. The three-choice matched-count swap elicited 160 responses in 200 background trials. The four-choice matched-count swap increased timeouts from 256 to 1,632.

## Limits

A longer window changes both the observed history and how many spikes a fixed rate criterion requires. Some decisions occurred before the full window had elapsed. The checks describe existing fitted circuits without refitting. They cannot establish whether a common window would work after reoptimization or whether the number of alternatives caused the differences.

## Evidence

- [Methods and reproduction instructions](<README.md>)
- [Fixed-Hz sweep](<files/summary.csv>)
- [Fixed-Hz and matched-count comparison](<files/count_check.csv>)
- [Independent checks of the first sweep](<files/validation.csv>)
- [Independent checks of the expanded sweep](<files/count_validation.csv>)
- [Replay and aggregate scoring](<replay_windows.py>)
- [Matched-count control](<count_check.py>)
- [Reference decision-rule analysis](<../../04_statistics/A42_stability/analysis.md>)
