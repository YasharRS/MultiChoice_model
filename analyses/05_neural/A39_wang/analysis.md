# Wang population dynamics, competition and decision formation

- ID | A39
- Status | Reported
- Context | R10 selective activity and decision rules

## Analysis

We replayed the two frozen decision rules and tracked selective spike counts from sensory onset through choice and beyond input offset. We compared 12,600 paths across 35 conditions, including 403 timeouts. Matched repeats hold the image and scheduled input fixed.

## Finding

In the three-choice task the first permitted rate test always passed. The size of the gap determined the wait. In the four-choice task the main delay came before reaching the rate threshold. The common 50 ms population leader matched 60.73% and 43.92% of resolved choices at 101.7 ms, rising to 97.70% and 98.99% at the recorded crossings.

In 421 of 885 eligible four-choice errors, the target replaced the chosen pool as leader 100 ms later. Additional visual input favored the target on all 421 paths.

From 50 to 100 ms after commitment the share of eligible errors led by the target rose by 3.91 percentage points [1.39, 6.53] with three choices and by 10.28 [3.37, 17.19] with four. The adjusted intervals use 50,000 crossed object and repeat draws per task. No behavioral reports changed.

## Limits

Choice alignment conditions on the response. Early agreement includes errors. Activity after a choice does not revise that response. The compared input groups share few images and overlap in time with the measured activity. Selective counts cannot establish a causal role for recurrence, inhibition or a particular synaptic current.

## Examples up to commitment

The four panels show the first eligible image by source ID in repeat zero for each task and outcome (correct at 68% or incorrect at 92%, with defined confidence). They illustrate the decision and confidence windows. The sample selection does not estimate outcome frequencies. Run `python -B commitment.py --archives ARCHIVES --out rebuilt` from this directory with the released spike archives, NumPy, pandas, Matplotlib and Arial. ARCHIVES contains 3class/raw and 4class/raw. See A46 for a sensitivity analysis of the readout windows.

## Evidence

- [Activity up to commitment, 173.8 by 126 mm](<files/commitment.pdf>)
- [Editable commitment plot](<files/commitment.svg>)
- [Model examples and readouts](<files/commitment_examples.csv>)
- [Example selection and plotting](<commitment.py>)
- [Decision-window sensitivity](<../../02_timing/A46_windows/analysis.md>)
- [Paired post-choice estimates and interpretation](<postchoice_stats.md>)
- [Target changes and uncertainty](<files/postchoice_stats.csv>)
- [Paired changes and crossed bootstrap](<postchoice_stats.py>)
- [Post-choice comparisons PDF](<files/postchoice_followup.pdf>)
- [Editable post-choice comparisons](<files/postchoice_followup.svg>)
- [Comparison figure source](<../../01_behavior/A43_synthesis/competition_figures.py>)
- [Seven-page report](<files/wang.pdf>)
- [Results and interpretation](<README.md>)
- [Methods and reproduction](<methods.md>)
- [Native readout and timeouts](<reader.md>)
- [Identical-image comparisons](<repeats.md>)
- [All 35 conditions](<files/wang_cells.csv>)
- [Summary by replacement](<files/summary.csv>)
- [Spike activity before the first choice](<files/onset.csv>)
- [Target and rival populations by option](<files/options.csv>)
- [Early leader transitions](<files/transitions.csv>)
- [Change of leader and minimum run length](<files/runs.csv>)
- [Input and population leaders under five windows](<files/alignment.csv>)
- [Object resampling and omission checks](<files/object_changes.csv>)
- [Choice-aligned activity](<files/aligned.csv>)
- [Decision rules and replay counts](<files/reader_rules.csv>)
- [Readout stages in every condition](<files/reader_cells.csv>)
- [Readout summaries](<files/reader_summary.csv>)
- [Readout by outcome](<files/reader_outcomes.csv>)
- [Decision timings](<files/reader_timing.csv>)
- [Control responses](<files/reader_controls.csv>)
- [Control firing rates](<files/controls.csv>)
- [Repeat-pair denominators](<files/repeats_coverage.csv>)
- [Repeat-pair condition scores](<files/repeats_cells.csv>)
- [Repeat-pair time courses](<files/repeats_trace.csv>)
- [Post-choice transitions](<files/followup.csv>)
- [Additional input on error paths](<files/error_input.csv>)
- [Outcome-specific intervals](<files/outcomes.csv>)
- [Complete presentation](<files/presentation.csv>)
- [Post-stimulus samples](<files/persistence.csv>)
- [Retention at three gap cutoffs](<files/retention.csv>)
- [Competition PDF](<files/competition.pdf>)
- [Competition SVG](<files/competition.svg>)
- [Condition grid PDF](<files/conditions.pdf>)
- [Condition grid SVG](<files/conditions.svg>)
- [Decision formation PDF](<files/formation.pdf>)
- [Decision formation SVG](<files/formation.svg>)
- [Readout PDF](<files/readout.pdf>)
- [Readout SVG](<files/readout.svg>)
- [Matched repeats PDF](<files/repeats.pdf>)
- [Matched repeats SVG](<files/repeats.svg>)
- [After a choice PDF](<files/postchoice.pdf>)
- [After a choice SVG](<files/postchoice.svg>)
- [Persistence PDF](<files/persistence.pdf>)
- [Persistence SVG](<files/persistence.svg>)
- [Archive extraction](<extract.py>)
- [Competition and geometry](<dynamics.py>)
- [Replay and control checks](<reader.py>)
- [Repeat-pair comparisons](<repeats.py>)
- [Post-choice and retention calculations](<followup.py>)
- [Public verification](<verify.py>)
- [Plotting code](<plots.py>)
- [Report assembly](<report.py>)
- [Python dependencies](<requirements.txt>)
