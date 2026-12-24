# How much input reached Wang before a choice?

At the recorded crossing, the option with the largest integrated sensory input matched **5,115 of 5,253** three-choice decisions and **6,853 of 6,944** four-choice decisions. The mean fraction of the full expected input delivered by then was 34.38% and 42.02%, respectively. A decision can therefore occur while much of the scheduled input is still to come.

| Quantity | Three choices | Four choices |
|---|---:|---:|
| Recorded paths | 5,400 | 7,200 |
| Resolved / unresolved | 5,253 / 147 | 6,944 / 256 |
| Correct / incorrect among resolved | 3,339 / 1,914 | 6,003 / 941 |
| Median crossing time on the circuit clock | 114.7 ms | 158.2 ms |
| Mean exposure through crossing [95% interval] | 34.38% [34.20, 34.54] | 42.02% [41.84, 42.18] |
| Exposure through start of required dwell | 34.38% | 34.71% |
| Input leader matches choice at 101.7 ms [95% interval] | 75.23% [74.82, 75.64] | 58.32% [58.09, 58.54] |
| Input leader matches choice at crossing [95% interval] | 97.37% [97.00, 97.74] | 98.69% [98.56, 98.82] |
| Paired increase in agreement, percentage points [95% interval] | 22.14 [21.72, 22.52] | 40.37 [40.07, 40.64] |
| Leader matches choice at start of dwell | 97.37% | 99.22% |
| Decisions by 150 ms among resolved | 92.58% | 39.53% |

## Exposure, agreement and the timing of errors

For each path with a choice, we integrated the expected sensory rate of each option from 66.7 ms to the recorded crossing. Exposure is the sum of those integrals divided by the sum for the same image through 566.7 ms. The full-presentation denominator is retrospective. We averaged the fractions across resolved paths. Each image appears in ten repeats, but different images can have different numbers of resolved paths.

Increasing replacement from 68% to 92% changed mean exposure from 35.96% to 34.81% with three choices and from 36.09% to 52.53% with four. In the four-choice task, median crossing time increased from 144.35 to 241.40 ms and the fraction of resolved decisions reached by 150 ms fell from 58.26% to 19.85%. Comparisons across tasks also reflect different readers, images and networks.

The agreement between the integrated input leader and Wang's choice also held for errors. Among incorrect decisions, the leading option at crossing was the selected wrong category in 1,850/1,914 and 866/941 paths. The correct option had led at least once by the crossing on 585 and 366 of these error paths, respectively, counting all errors in each task. This separates a transient advantage for the target from sustained support for it.

The circuit determines the crossing time from its own activity. High agreement measured up to that time describes a coupled system and cannot establish that a fixed early observation predicts the decision equally well. In the four-choice task a winner must persist for 12 ms before the recorded crossing. Measuring agreement at the start of this interval tests sensitivity to its inclusion. The three-choice task has no required dwell. Its first allowed decision time is 114.7 ms, when 3,704 paths resolved. Across four-choice paths, 49 decisions occurred after the end of input.

## Cow at 80% replacement

For [the three-choice cow example](../A37_vision/bridge.md), 273 of 360 paths agreed with the leader at 101.7 ms. At the fixed 114.7 ms gate the count was 339, including 288 of the 290 paths deciding then. Using each path's own crossing boundary gave 355 matches. These comparisons include the same 36 images. The changing window length and the use of a path-specific stopping time preclude attributing the difference solely to accumulating more evidence.

## Boundaries, ties and denominators

- Rates correspond to expected source events. Time is measured on the simulation clock, before any fitted behavioral time offset. Each 0.1 ms rate interval contributes only if it ends by the cutoff. The cutoff tick itself is excluded. Weights for a partly observed bin use only the elapsed ticks. The common 101.7 ms cutoff is 35 ms after input onset and precedes all recorded crossings. Some four-choice dwell windows begin earlier.
- The leader is the largest integrated option dose. No input and tied top shares are separate states. A difference of at most 10⁻¹² in shares counts as a tie. Among resolved paths, 109 and 140 had no input and 91 and 254 had a tie at 101.7 ms. These paths remain in the main agreement denominator and count as no unique match. Restricting to unique leaders gave 78.21% and 61.83% agreement at 101.7 ms. At crossing every resolved path had a unique leader.
- Onset is the first positive rate bin's left boundary. The first target lead is the first tick endpoint with a positive cumulative dose and a unique target lead. Latencies for both are relative to input onset. Median lead latency includes only paths that reached a target lead by crossing. The crossing clock and total input exposure are reported separately.
- Timeouts have no inferred crossing, choice or decision-limited dose. In the tables, `paths`, `timeout` and fields ending in `_all` use all paths. Agreement, exposure and timing summaries condition on resolution. The timing table counts decisions in intervals open on the left and closed on the right. The single 0.1 ms interval through 114.7 ms isolates the gate. `still_open` counts all paths without a recorded choice by the right boundary, including eventual timeouts. It is a count of unrecorded choices by that time, even when the observation deadline has passed. Empty timing groups have no mean exposure.
- The 95% intervals use 10,000 percentile bootstrap draws of ten complete repeats with replacement per task, with seeds 38130 and 38131. We reused each draw across all conditions and both timing windows, recomputing ratios with the sampled resolved counts. The intervals summarize repeat variability conditional on fixed images, weights and readers. They do not measure uncertainty across new images or participants.

## Reproduction and checks

[exposure.py](exposure.py) uses the [verified visual inputs](../A37_vision/selectivity.py) and archived R10 choices, repeats and crossing times. Run from this directory with the two extracted task folders under ASSETS.

```sh
python -B exposure.py --assets ASSETS --out OUTPUT
```

The script verifies the 35 accuracy and timeout counts, early input coverage and [cow timing references](../A37_vision/files/cow_timing.csv). An independent check expanding each bin to 0.1 ms intervals gave the same leaders on all 12,197 resolved paths and a maximum absolute dose discrepancy below 1.1 × 10⁻¹² expected events.

[Summary](files/exposure_summary.csv) · [Correct and incorrect paths](files/exposure_outcomes.csv) · [Intervals](files/exposure_intervals.csv) · [Repeats](files/exposure_repeats.csv) · [Decision times](files/exposure_timing.csv) · [Leader changes](files/exposure_transitions.csv)
