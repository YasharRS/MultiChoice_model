# When does a leading population become a choice?

[Wang dynamics](README.md) · [Readout rules](files/reader_rules.csv) · [Task and level summaries](files/reader_summary.csv) · [All 35 conditions](files/reader_cells.csv)

The criterion limiting a response differed between the two fitted networks. In the three-choice task the leading pool passed the rate threshold on every path as soon as the gate opened. The size of its lead determined whether and when the reader reported a response. In the four-choice task, most of the waiting time preceded the first crossing of the absolute rate threshold.

## Reconstructing the first decision

We checked the registered SHA-256 digests of all 110 native batches, the reference and the published reader arrays. Each of 1,260 images occurred exactly once per repeat. We replayed the original integer counts at their full 0.1 ms resolution. The 12,600 paths reproduced the recorded choices, timeout flags, crossing times, neural latencies, dwell starts and reader gaps. No path had a recorded tie at decision or a qualifying rate and gap before 50 ms. Temporary ties during competition remain possible.

| Fixed rule | Three choices | Four choices |
|---|---:|---:|
| Neurons per selective pool | 360 | 480 |
| Trailing window | 20 ms | 195 ms |
| Gate on the circuit clock | 114.7 ms | 50 ms |
| Latest allowed decision | 566.7 ms | 2,999.9 ms |
| Leading rate must exceed | 0.1 Hz | 5 Hz |
| Lead over runner-up must exceed | 2 Hz | 0.25 Hz |
| Minimum leading spike count | 1 | 469 |
| Minimum count difference | 15 | 24 |
| Required uninterrupted lead satisfying both tests | 0 ms | 12 ms |

At tick *t* a window of *w* ticks includes counts from max(0, *t* + 1 − *w*) through *t*. The divisor is the full window in seconds times the pool size even before an entire window has elapsed. The gate restricts eligibility while retaining earlier counts. In the [three-choice rule](../../../publication/r10/3class/validation_analysis.py) the first joint crossing at or after the gate ends the search. In the [four-choice rule](../../../work/unit_local_joint_refit_20261121_01/code/local_readout.py) 121 consecutive samples span 12 ms. Any loss of either criterion or change of leading pool resets the clock.

The simulator stored 30,000 ticks per path for both tasks. The three-choice reader examines only the first 5,668 samples, including tick 5,667. Neither later activity nor a second crossing replaces the archived decision. The sensory schedule ends at 566.7 ms. Among 305 four-choice paths still open then, 49 produced later decisions, 38 correct and 11 incorrect. The other 256 remained unresolved. The corresponding three-choice count at 566.7 ms is 147, all at the deadline. See [cumulative timings](files/reader_timing.csv).

## How long did each stage take?

For paths with decisions, we split elapsed time after the gate into four nonoverlapping intervals. First we measured time to any leading pool passing the rate threshold. Next we measured the additional wait to the first joint crossing of rate and gap. The third interval ran from that first candidate to the beginning of the first successful run. Finally we added the required dwell. Their sum plus the gate equals the recorded crossing time on every resolved path.

| Mean circuit time in ms | Three choices, 5,253 responses | Four choices, 6,944 responses |
|---|---:|---:|
| Gate | 114.70 | 50.00 |
| Wait for rate | 0.00 | 127.85 |
| Additional wait for a joint crossing | 14.48 | 0.03 |
| Delay before the successful run after earlier failed attempts | 0.00 | 0.77 |
| Required dwell | 0.00 | 12.00 |
| Recorded crossing | 129.18 | 190.66 |

Rounded terms can differ from the sum by 0.01 ms. This accounting follows a specified order. For example, a four-choice path can meet the gap test before the leading rate becomes high enough. Its gap can still matter later in a qualifying run. These intervals do not identify independent contributions to reaction time.

In the three-choice task, 3,704 of 5,400 paths resolved at the gate, including 1,122 errors. From 68% to 92% replacement, this count fell from 928 to 421 per 1,080 paths. Among resolved paths, the mean wait for separation grew from 1.33 to 46.97 ms. In the four-choice task the mean wait for rate grew from 89.28 to 207.77 ms. The [outcome table](files/reader_outcomes.csv) also separates correct decisions and errors. These summaries pool resolved paths, so their weighting can differ from an equal-weight mean of condition means. All times use the circuit clock, before any fitted behavioral offset.

## A first lead can fail before commitment

In the four-choice task, 6,956 paths met the rate and gap tests simultaneously at least once. The first attempt failed to span 12 ms on 333 paths. The rate fell below its required minimum first on 206 paths and the gap did so first on 127. Among these 333 paths, 321 later resolved. In 207 the final choice matched the first qualifying leader. A different pool won in 114. Of these, 100 shifted from a rival to the target, three from the target to a rival and 11 between rivals.

These shifts occur **before** commitment. The comparison follows the same observed path from its first qualifying sample to its recorded response. It cannot establish that dwell improved human accuracy or that recurrence caused the change. The choice of task also changes stimuli, network parameters, pool size, window, gate, deadline and thresholds.

## Why did some paths remain open?

Each timeout enters the first unmet stage in the table. The search includes the last permitted sample.

| First unmet criterion | Three choices | Four choices |
|---|---:|---:|
| Leading rate never passed | 0 | 244 |
| Rate passed but the gap never passed at the same sample | 147 | 0 |
| Joint crossing occurred but the same leader never completed the dwell | 0 | 12 |
| Total unresolved | 147 | 256 |

The three-choice paths missed the required 15-spike difference by a median of four spikes at their closest approach. Twenty fell short by one spike. The 244 four-choice rate misses fell short of 469 spikes by a median of 78.5, with three missing by one. On the 12 paths that failed the dwell test, the longest qualifying run fell short of 12 ms by a median of 7.3 ms. None had a qualifying run in progress at the deadline. These are descriptive distances from discrete reader boundaries, with no change to spike trains or readout settings.

At 92% replacement, 115 of the three-choice timeouts and 211 of the four-choice timeouts occurred. In the four-choice cup condition at that level, 53 of 54 timeouts never passed the rate test and one failed the dwell. Of the 306 responses in this condition, 19 came after sensory delivery ended. The [condition table](files/reader_cells.csv) preserves the same breakdown for each category and level.

## Controls and table conventions

All 20 task-by-repeat groups passed the [native control criteria](../../../publication/r10/runtime/evaluation_helpers.py). Each repeat had 20 background trials and 20 preferred-input trials. The criteria allow one background response, require at least ten preferred-input responses, above-chance preferred accuracy and positive recall for each pool. Background responses occurred on 3/200 three-choice trials and 1/200 four-choice trials. All 400 preferred-input trials ended in the designated choice. These 800 controls are separate from the 12,600 stimulus paths. Passing these checks does not alter the [previously documented confidence exception](../../../publication/r10/README.md). See [control counts by zero-based repeat](files/reader_controls.csv).

- The three mutually exclusive timeout columns are `never_rate`, `rate_no_gap` and `dwell_short`. The overlapping `never_gap` and `never_joint` columns describe the individual and joint tests through the stopping time. Each `near_*` count denotes one spike or one 0.1 ms tick short in its applicable timeout group.
- `first_eligible` counts paths with any joint crossing after gate opening, inclusive. The five `break_*` columns partition `initial_run_failed` by the first interruption. `at_floor` means a decision at gate plus required dwell. `after_input` means strictly later than 566.7 ms.
- In the outcome table, `correct`, `error` and `timeout` partition paths. The timing subsets `at_floor` and `after_input` overlap those outcome groups. Empty outcome groups are omitted. Blank estimates have no eligible observations.
- In the timing table each milestone is cumulative through the named sample. Each path contributes at most once per milestone. Deadline timeouts remain open and have no imputed response time.

## Reproduction

Use the [released native batches](../../../publication/r10/README.md) and the dependencies for this analysis. Run [reader.py](reader.py) with assertions enabled from this folder. ASSETS is the common parent containing both task folders.

```sh
python -B reader.py --assets ASSETS --out rebuild
```

For the original project archive the alternate command is `python -B reader.py --workspace PROJECT --out rebuild`, where PROJECT contains the original output directory. We reproduced all six aggregate CSV files byte for byte from the two locations. Both locations contain the same registered paths.
