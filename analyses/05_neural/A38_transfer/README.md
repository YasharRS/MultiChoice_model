# From Conv3 events to Wang decisions

[Five-page report](files/transfer.pdf) · [All 35 conditions](files/transfer_cells.csv) · [Evidence and code](analysis.md) · [Analysis catalog](../../README.md)

**The sensory transform preserved the instantaneous leader in every active bin. Timing still mattered.** The final Conv3 count leader and the leader of the input integrated over the presentation differed on 22.94% of eligible three-choice images and 8.10% of four-choice images. By the time Wang chose, it had typically received only part of the scheduled sensory evidence.

The analysis uses the frozen R10 weights, memberships, gain, readout and all ten circuit repeats. It covers 540 and 720 images, each with one visual response and ten circuit paths. We used no new fitting, selection, neural simulation or random sensory input.

| Measure | Three choices | Four choices |
|---|---:|---:|
| Delivered rate values checked | 486,000 | 864,000 |
| Active image–bin combinations | 8,553 / 16,200 | 18,433 / 21,600 |
| Final count leader differs from integrated leader | 117 / 510 | 57 / 704 |
| Paths with a recorded choice | 5,253 / 5,400 | 6,944 / 7,200 |
| Mean share of total scheduled input delivered by the choice | 34.38% | 42.02% |
| Input leader matches the choice at the fixed 101.7 ms cutoff | 75.23% | 58.32% |
| Input leader matches the choice at its own crossing | 97.37% | 98.69% |
| Early rival evidence vs. rival choice, within-condition Pearson r in Wang | 0.432 | 0.210 |
| Same association in human observers | 0.020 | 0.066 |

Agreement uses resolved paths and counts no input and ties as no unique match. The last two rows compare different images under the same target, named rival and replacement level. The time of choice depends on the circuit. Agreement at that time is a description of the recorded system, with no claim of independent prediction.

## 4.1 · Reconstructing the input

**Verified.** We reconstructed the first events of all selected sites, the cumulative counts and the physical rates for each image. All 110 batch schedules matched the registered digests. See the [rate checks](files/rate_checks.csv), [equations and timing conventions](methods.md) and [option traces](files/option_bins.csv).

At 68% and 92% replacement, the mean time to the peak target rate was 44.44 and 126.07 ms after input onset with three choices, and 71.64 and 161.81 ms with four. These are means of image-specific peak times. The peak of an averaged curve can occur at a different time.

![Target and rival rates at the two degradation endpoints with onset and peak times](files/rates.svg)

The shaded region is the common 35 ms window starting at 66.7 ms. Later portions of the rate traces describe the stimulus and can occur after the recorded decision. The two rows use different rate ranges.

## 4.2 · The target and its strongest rival

**Completed.** For every image, we integrated the rates of all alternatives and compared the target with both the strongest and average rivals. The early target advantage against the strongest rival fell from 2.05 to 0.41 expected events per source with three choices and from 2.19 to −0.21 with four. These estimates weight images equally.

At 92% replacement with four choices, the target still led the average rival by 0.11 expected events. The sign changed when the comparison used the strongest rival for each image. The early input favored the target on 44 images and a rival on 72. Another 15 had a tie and 13 had no input. This distinction would be lost in a single average across alternatives.

![Target minus strongest rival and target minus mean rival across all 35 conditions](files/margins.svg)

- **Cow at 80%, three choices.** This was the initial [N01 check](../../01_behavior/N01_figure4_cow/analysis.md). The early input leader matched 273/360 choices at 101.7 ms, 339 at the fixed 114.7 ms gate and 355 at each path's own decision. Wang's accuracy exceeded the human estimate by 18.75 percentage points (conditional 95% interval 11.39 to 25.69).
- **Cup at 92%, four choices.** We selected this example after inspecting the grid. Only 5/36 images had an early cup lead. Car led on 17, cow on 11, pear on two and one image had a tie. In 168 paths that shifted from an early rival lead to a cup lead by the decision, 165 ended in a cup choice. Overall, 215/360 paths were correct, 91 chose a rival and 54 timed out. Human accuracy was 67.13% and Wang accuracy was 59.72%, a difference of −7.41 points [−15.11, 1.61]. The interval includes zero.

[Input by alternative](files/option_windows.csv) · [All windows](files/windows.csv) · [Early-to-choice transitions](files/exposure_transitions.csv)

## 4.3 · What arrived before the decision?

**Completed.** In the first 35 ms after delivery began, the target held a unique instantaneous lead for an average of 15.31 ms at 68% and 6.48 ms at 92% with three choices. The four-choice values were 14.28 and 3.52 ms. We separately analyzed the next 35 ms, five consecutive 100 ms windows and the complete 500 ms schedule. Only the first window precedes every recorded crossing.

We also stopped input integration separately at each path's recorded crossing. In the four-choice task, mean exposure at decision rose from 36.09% to 52.53% as replacement increased from 68% to 92%. The three-choice values were 35.96% and 34.81%. In this task, 3,704 paths reached a decision at the first permitted time.

![Decision timing, exposure, agreement and sensitivity to cutoff](files/exposure.svg)

One way to check dependence on timing is to set a single boundary per image using its earliest recorded decision across the ten repeats. Under this rule the leading input agreed with 94.40% and 97.74% of resolved choices. This removes variation in the cutoff among repeats of the same image. The cutoff still depends on the observed choices. At 90.9 ms, before any required dwell had elapsed, the corresponding fixed-time agreement was 58.21% and 43.95%. The intervals in B–D of the figure resample entire repeats.

[Decision timing analysis](exposure.md) · [Cutoff sensitivity](files/cutoffs.csv) · [Time intervals and paths without a choice](files/exposure_timing.csv)

## 4.4 · Concentration, silence and rank changes

**Completed.** Early responses became weaker at higher replacement, and the time spent leading declined. Over the full 500 ms, the target's mean lead time fell from 166.20 to 116.82 ms and from 396.87 to 275.70 ms. The fraction of active bins giving at least 95% of the rate to one of the wrong alternatives rose from 17.51% to 27.32% and from 2.48% to 17.85%.

![Full-presentation rates, time leading, concentration, ties and changes of leader](files/shape.svg)

A key distinction is the **current count**, the number of **new events** and the **total input delivered so far**. Cumulative counts determined instantaneous shares. New events determined the total rate available for allocation. Summing the rate over time therefore weighted the changing shares by the number of events in each bin. This explains how the final leader can differ even though the transformation preserves rank at every active step.

The full-window change in leader occurred on 117/510 and 57/704 images with unique leaders by both definitions. Among those changes, 39 and 28 went from a final count favoring the target to integrated input favoring a rival. In the reverse direction the counts were 55 and 28. The remaining 23 and one involved different rivals. The 95% object-resampling intervals for the percentage with different leaders were 18.65–27.39% and 6.30–9.83%.

[Leader changes](files/leader_changes.csv) · [Object sensitivity](files/leader_sensitivity.csv) · [Concentration and ties](files/shape.csv)

## 4.5 · Which errors did rival evidence track?

**Verified and extended.** We reproduced the original [A15](../A15_rivals/analysis.md) full-window Spearman estimates of 0.515 and 0.318 in Wang. We then compared early input with human and Wang choices on the same images. After subtracting the mean for each target, rival and level, we pooled all image–rival pairs within each task. Stronger early input to a rival correlated more closely with choosing it in Wang than in humans. This pooled finding need not hold for every ordered pair.

![Early input advantage versus choice of a particular rival in humans and Wang](files/rivals.svg)

Plots A–D show means in ten groups. E–F show the unbinned within-condition correlations in Wang, with targets in rows and rivals in columns. All human and model coefficients are in the [ordered pair table](files/rival_association.csv). The [analysis of directional errors](rivals.md) describes denominators, centering, A15 replication and sensitivity to samples and assignments.

## Interpretation for the paper

The strongest evidence for a timing account comes from comparing the same input at different boundaries. The transformation preserved the leader of cumulative counts in active bins, yet the early integrated leader and the eventual choice often differed. The error analysis suggests that the sensory input tracked the model's own image-specific choices more closely than those of people. Human choices also influenced [visual pool selection](../../06_audits/A26_selection/vision.md), and three-choice image assignment remains partly uncertain. These comparisons do not establish a human neural mechanism or show that recurrence independently improves the fit.

[Methods, file definitions and reproduction](methods.md) · [All CSV tables, vector figures and source code](analysis.md)

[Next analysis · How Wang populations compete and reach a decision](../A39_wang/README.md)
