# How sensitive is the evidence reaching Wang?

[Overview](README.md) · [Parameter changes](files/visual_sweep.csv) · [Single deletions](files/visual_deletions.csv) · [Baseline checks](files/visual_checks.csv) · [Code](visual.py)

At the recorded decision time, the integrated input leader matched the recorded choice in 97.37% of resolved three-choice paths and 98.69% of resolved four-choice paths. This agreement survived removal of any single selected Conv3 site at rates of at least 94.97% and 98.08%, respectively. Timing mattered more in the three-choice task. With the same delivery shifted 16.7 ms later, the corresponding agreements were 65.92% and 95.48%.

These calculations vary what evidence would have arrived by a **fixed observation time**. Wang activity, crossing times, choices and eligibility retain the original R10 values. The measured changes describe the input and its agreement with those records. A new circuit run would be needed to measure behavioral effects.

## Single sites and memberships

A site contributes its first event to every option pool that includes it. We removed each distinct selected site in turn and recomputed all 30 bins of expected input, including the resulting change to both total events and allocation. A separate calculation removed just one connection from a site to one option pool. For an exclusive site these two edits coincide. For a shared site the first removes both memberships. The three-choice task has one shared site and the four-choice task has 28. We evaluated 143 and 826 distinct edits in total.

| At the original crossing | Three choices | Four choices |
|---|---:|---:|
| Sites / memberships | 141 / 142 | 770 / 798 |
| Sites contributing by at least one crossing | 133 | 705 |
| Median proportion of paths with changed leader state per site | 0.42% | 0.014% |
| Largest proportion from any single site | 3.86% | 0.86% |
| Paths sensitive to at least one site | 613/5,253 (11.67%) | 193/6,944 (2.78%) |
| Agreement with choice over all single-site deletions | 94.97–97.53% | 98.08–98.82% |
| Agreement with chosen rival among wrong paths | 92.53–97.23% | 90.01–92.77% |
| All three signals favor chosen rival among wrong paths | 80.20–86.78% | 44.10–48.57% |
| Count favors target and input favors chosen rival among wrong paths | 3.40–5.07% | 33.79–36.88% |

The largest change in task-wide agreement with the recorded choice was 2.40 and 0.60 percentage points. At condition level the extremes were 10.83 points for three-choice cow at 68% replacement and 6.10 points for four-choice cow at 86%. These maxima can involve different sites. The union of sensitive paths is the number for which **some** site could change the input state. A different site may be responsible on each path. No single deletion produced the entire union.

At 101.7 ms, 121/540 and 153/720 images were sensitive to at least one site. At the original input offset the corresponding totals were 83/540 and 22/720. Removing the only shared three-choice site never changed the evidence available by a recorded crossing because none of its first events had contributed by then. For four choices, removing a shared site changed agreement by at most 0.10 points. Removing only one of its two memberships changed agreement by at most 0.07 points.

## Sharpness, gain and delivery timing

Following [A38](../../05_neural/A38_transfer/methods.md), bin b has cumulative selected counts C, N new memberships summed across pools, width w in seconds and fixed gain g. We calculate

$$
p_{bj}=\frac{\exp(\beta C_{bj})}{\sum_i\exp(\beta C_{bi})},
\qquad r_{bj}=\frac{s\,g\,N_b p_{bj}}{w_b}.
$$

The original sharpness β (inverse temperature) and gain multiplier s are both one. We varied one at a time by ±10% and ±20%. These are illustrative stress tests. They are independent of the fitted parameter uncertainty. A common positive gain factor scales all expected counts together, leaving normalized shares and leaders unchanged algebraically. For example, mean dose at decision ranged from 9.71 to 14.56 events with three choices and 18.62 to 27.93 with four. This invariance of leader identity does not establish insensitivity of neural activity to gain.

| Integrated input agrees with frozen choice | Three choices | Four choices |
|---|---:|---:|
| Sharpness 0.8 | 97.07% | 98.65% |
| Sharpness 1.0, original | 97.37% | 98.69% |
| Sharpness 1.2 | 97.87% | 98.62% |
| Additional delay 1 ms | 97.09% | 98.75% |
| Additional delay 5 ms | 92.77% | 99.15% |
| Additional delay 10 ms | 84.50% | 99.18% |
| Additional delay 16.7 ms | 65.92% | 95.48% |

Each delay shifts the entire unchanged schedule later, preserving the original 16.6 or 16.7 ms bin widths. This is equivalent to looking back by that interval on the original input clock. At the longest delay, 1,666 three-choice paths changed leader state. Of these, 1,268 switched to a different unique leader, 286 became tied and 112 had no input yet. All 321 changes in four choices switched between unique leaders. Only 1 and 3 images changed leader state at the original offset. Waiting for the shifted schedule to finish would recover the original full dose exactly.

**Timing also affects the description of wrong decisions.** Using the count prefix that drove the latest delivered bin, accumulated input and the unchanged 50 ms Wang leader, the [A41 three-way agreement](../../05_neural/A41_origins/README.md) on errors changed from 85.74% and 46.01% to 56.53% and 73.11% under the 16.7 ms shift. The cross-task ordering reversed. A new schedule would generally change the spikes and decision time, so this calculation tests the alignment of measurements only. It does not estimate which delay should be used.

## Table conventions and verification

- The `early` and `full` horizons end at fixed circuit times 101.7 and 566.7 ms. Leader states, doses and target shares use each image once at those horizons. At `crossing`, each resolved path contributes its own stopping time. Comparisons to choices always use resolved paths, even at fixed times. Error percentages use only wrong resolved paths. The delay affects which count prefix has contributed to delivery, with the Conv3 activity itself unchanged.
- The `n` column gives the denominator for leader states. The `resolved` and `errors` columns give the separate agreement denominators. Task and level summaries pool the indicated units directly. Ties require a difference of at most 10⁻¹² of total dose between the top two positive-dose alternatives. Zero input has its own state. Ties and silence are unmatched. A change includes any state transition, while a flip requires two different unique leaders.
- The parameter table reports target shares among active units of observation. Paired changes restrict both estimates to observations with input under both settings. The two error-pattern columns apply only at crossing. The reference row uses `parameter=baseline`, `value=1` for unit sharpness and gain, with zero added delay.
- A deletion is visible on an observation if its first event in that image would have contributed by that observation. The conditional changed proportion pools only visible edit–observation pairs. Other ranges, medians and maxima cover all deletions of the named type. The shared subsets appear only in the task-wide rows. No interval here is a confidence interval.
- Input rates reconstruct exactly from the release and match the A38 cache. The largest absolute difference in integrated dose at the crossing is below 2 × 10⁻¹⁴ expected events. We compare the unperturbed summaries in every condition against A37, A38 and A41. Independent histogram reconstruction for an exclusive site, a shared site and a shared membership in each task uses direct per-bin overlaps to verify both leaders and target shares at all three horizons.

Run the following command with the extracted R10 task folders under ASSETS, the private [A38 arrays](../../05_neural/A38_transfer/methods.md) in VISUAL and the [A39 arrays](../../05_neural/A39_wang/methods.md) in CACHE. No participant records are required.

```sh
python -B visual.py --assets ASSETS --visual VISUAL --cache CACHE --out rebuild
```
