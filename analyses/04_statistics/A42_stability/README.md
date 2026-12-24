# How stable are the R10 results?

[Ten-page illustrated report](files/stability.pdf) · [All 35 conditions](files/stability_cells.csv) · [Summary across outcomes](files/stability_summary.csv) · [Methods and reproduction](methods.md) · [Evidence register](analysis.md) · [Catalog](../../README.md)

**R10 was consistent across repetitions of the same images. The accuracy comparison depended much more on which objects were represented.** Every one of the 1,023 possible nonempty subsets of ten repeats per task kept the primary mean absolute errors (MAEs) below the original numerical references. When we resampled participants, repeats and objects together, both errors stayed inside those references in 34.24% and 50.90% of draws.

These are descriptive checks on 25,109 eligible human trials and 12,600 recorded circuit paths. They do not estimate performance on unseen images or people. We used the frozen R10 release and retained all repeats. The formal three-choice result remains unaccepted and the four-choice result remains accepted under their original protocols.

| Question | Three choices | Four choices |
|---|---:|---:|
| Observed accuracy MAE / reference (pp) | 5.12 / 8.14 | 3.61 / 6.14 |
| Observed departure MAE / reference (ms) | 48.20 / 156.62 | 33.17 / 104.54 |
| Both inside, resampling participants and repeats | 91.82% | 97.38% |
| Both inside, also resampling objects | 34.24% | 50.90% |
| Largest outcome change under one local reader adjustment | 128 / 5,400 (2.37%) | 129 / 7,200 (1.79%) |
| Smallest input agreement after any single Conv3 site removal | 94.97% | 98.08% |
| Less slowing than people from 68% to 92%, ms [95% interval] | 125.64 [44.78, 217.02] | 46.52 [−18.30, 118.20] |

An outcome can be a named choice or a timeout. The last row expresses a shortfall as human minus Wang. The remaining signed comparisons and source tables use **Wang minus human**. Accuracy gaps are percentage points (pp). The two tasks differ in stimuli and fitted configurations as well as choice count.

## 1 · Does a particular repeat drive the fit?

Across all repeat subsets, accuracy MAE ranged from 4.37 to 6.12 pp and from 3.31 to 4.39 pp. Departure MAE ranged from 46.96 to 49.49 ms and from 31.23 to 37.53 ms. All subsets showed less slowing in the model as replacement increased. Mean accuracy estimates differed by 1.05 and 0.98 points across 126 disjoint half splits. Mean departure estimates differed by 1.57 and 3.29 ms.

Repeat ten in the three-choice task had 395/418 defined C1 scores (94.50%). Leaving it out shifted MAEs by +0.09 pp, +0.02 ms and +0.03 confidence points. It remains part of every full estimate. Its coverage failure still matters for formal acceptance.

At image level every three-choice subset scored worse than uniform choice and the expected pairing with a random image from the same condition. Every four-choice subset scored better than both. The small departure from the random-pairing expectation at ten repeats was +0.0051 and −0.0293 in Brier units. See [repeat comparisons and correction for finite repeat counts](repeats.md) and the [image assignment limitations](../../01_behavior/A40_fit/images.md).

![Mean and observed range of fit errors over all subsets of each size](files/repeat_range.svg)

## 2 · What changes when people or objects change?

Among the three sources varied separately, **objects produced the largest change in accuracy gaps in all 35 conditions**. Participants produced the largest change in departure gaps in all 35. For confidence, participants led in 24 and objects in 11. Each source was compared by the root mean square change in the signed gap under resampling.

Removing any one participant, model repeat or object kept both primary point estimates inside the references. Reweighting the whole set of objects through resampling had a larger impact. Across 5,000 joint draws per task, the median accuracy MAEs were 8.95 and 6.09 pp. The corresponding 95% intervals were 5.57–13.69 and 3.88–9.19 pp. Departure MAEs stayed inside their references in 99.58% and 98.54% of draws.

The average signed accuracy profile changed little. The increase in mean absolute error arose largely because individual gaps varied across zero. Averaging the signed differences before taking absolute values gave 5.11 and 3.54 pp. Averaging the MAE calculated separately in each draw gave 9.12 and 6.21 pp. [Sampling analysis](sampling.md) · [Joint comparisons](files/sampling_joint.csv) · [Individual omissions](files/sampling_influence.csv)

![Median and pointwise intervals of normalized errors when different sources vary](files/sampling.svg)

Only seven of the 105 pointwise intervals excluded zero in the joint comparison. The only accuracy example was three-choice cow at 80%, with a gap of +18.75 pp [2.64, 34.86]. Three four-choice departure gaps for car at 68%, 74% and 80% were positive. The remaining three were positive confidence gaps in all three categories at 92% in the three-choice task. The intervals have no correction for searching across the grid.

![Percentage of resamples retaining each observed gap direction, by category and replacement](files/sign_map.svg)

## 3 · How sensitive is the visual evidence?

We removed each of 141 and 770 selected physical sites separately and also tested single pool memberships, preserving shared sites in their other pool. A single site deletion changed the integrated leader state on at most 3.86% and 0.86% of resolved paths. The largest condition-specific agreement changes were 10.83 points for three-choice cow at 68% and 6.10 for four-choice cow at 86%.

Positive common gain scales the input without changing the leader. Varying softmax sharpness by up to 20% changed agreement with the archived choices by less than half a percentage point in either task. A 16.7 ms shift of the visual schedule lowered agreement from 97.37% to 65.92% with three choices and from 98.69% to 95.48% with four. All visual checks measure the input at fixed observation times. The actual network response to a new input remains unknown. [Input sensitivity and limits](visual.md)

![Site removal effects in 35 conditions and the effects of sharpness and delay](files/visual.svg)

## 4 · Which decision parameters matter?

We replayed each task with its original rule and 37 alternatives on the archived spikes. Eleven local changes per task probe the nearby settings. Wider changes, deadlines and combinations test more specific questions. Original choices, decision times and confidence values reproduced exactly within numerical tolerance.

| Local changes, one at a time | Three choices | Four choices |
|---|---:|---:|
| Accuracy MAE range (pp) | 4.66–5.70 | 3.52–3.68 |
| Departure MAE range (ms) | 47.48–48.85 | 31.93–37.11 |
| Confidence MAE range (points) | 6.90–8.05 | 4.12–4.56 |
| Largest condition accuracy shift | 6.67 pp, cow 74% | 2.50 pp, cow 92% |
| Largest condition departure shift | 4.70 ms, cow 68% | 18.49 ms, cup 92% |
| Largest condition confidence shift | 7.44 points, cow 68% | 4.55 points, cow 92% |

Opening the three-choice gate 5 ms earlier switched 128 responses. A 10% rate change left the one-spike minimum unchanged. With four choices the rate criterion was influential. Reducing it by 10% switched 70 choices and resolved another 59 paths. Conversely, changing the four-choice gap by ±10% changed at most two outcomes, although some decision times moved.

Both primary MAEs stayed inside the numerical references under every tested reader change. Other checks failed. The lower three-choice gap and lower four-choice rate introduced extra background responses. Only seven and eight repeats, respectively, passed the response controls at those local settings. The original rule passed those controls on all ten repeats per task. Confidence coverage is a separate check. [Reader summary](files/readout_summary.csv) · [Joint changes](files/joint_changes.csv) · [Operational definitions](methods.md)

![Switches, gained and lost decisions, errors and coverage for the nine local decision changes](files/readout.svg)

The direction of the gap persisted in 91/105 comparisons across the local readers and 92/105 across all five-repeat subsets. Eighty-three comparisons kept their sign in both analyses. These two checks vary different factors separately. At four-choice cow and 92%, for example, the departure gap spanned −38.30 to +17.11 ms across halves. [Condition-level reader changes](files/readout_cells.csv)

![Largest absolute change in each estimate across all 11 local settings](files/local_map.svg)

## 5 · Why a stricter threshold can reduce average time

For four-choice cup at 92%, raising the rate threshold by 10% left 296 of the original 306 responses. The paths that still resolved took 5.57 ms longer on average. Removing the ten lost responses reduced the mean by 24.06 ms. Together these effects produced an 18.49 ms decrease. Four-choice cow at 92% showed the same reversal. The [paired time and score table](files/readout_support.csv) separates changes on the same paths from changes in which paths contribute.

Extending the three-choice deadline by 100 ms resolved only two additional paths. Cutting the four-choice deadline back to 566.7 ms removed 49 decisions. For every deadline and every reader tested, Wang slowed less than humans between the two replacement endpoints. When resampling people, objects and repeats together, the four-choice interval for the shortfall included zero.

![Time on shared and lost paths plus changes under alternative deadlines](files/selection.svg)

## 6 · Which conclusions depend on the behavioral mapping?

Moving the departure offset by a constant leaves the change between replacement levels unchanged. Changing the confidence slope by ±20% moved the number of wrong C1 responses scoring at least 80 from 208 to 485 and from 82 to 313. The original counts were 355 and 234. All tested slope and intercept variants preserved the ranking of valid scores, with pooled AUROC2 values of 0.638 and 0.679. A count above a fixed threshold is sensitive to the reporting scale. [Mapping results](files/mappings.csv)

![Offset effects on time and slope effects on confidence errors and counts](files/mappings.svg)

## 7 · Does the A41 interpretation survive?

The chosen rival led in Conv3 counts, integrated input and 50 ms activity at decision in 85.74% and 46.01% of wrong decisions. Across the local readers this ranged from 72.63% to 86.71% and from 44.59% to 46.96%. Across all 37 changes per task, the three-choice minimum of 64.43% exceeded the four-choice maximum of 63.05%.

Single-site deletions also preserved this ordering. Shifting only the input schedule by 16.7 ms reversed it to 56.53% versus 73.11%. In this last test the recorded spikes and choices stay fixed while the input clock shifts. The [A41 result](../../05_neural/A41_origins/README.md) describes the original temporal alignment. It cannot identify which circuit component caused a wrong response.

![Three-way agreement and rival input with a target count lead under reader changes and delayed delivery](files/histories.svg)

## 8 · What survives adjustment for category and replacement?

We reproduced all 128 existing [early-layer comparisons](../../05_neural/A37_vision/layers/README.md) and added 56 Conv3 comparisons. After removing average target category and replacement effects, 48 of 128 original comparisons kept the same Pearson sign when any one category or replacement level was omitted. The unadjusted count was 91.

For example, early Conv3 activation and human accuracy correlated at 0.70 and 0.87 across the full grids. Adjusting both variables gave −0.51 and +0.67. Across reduced grids the adjusted correlations ranged from −0.91 to +0.24 and +0.14 to +0.88. The adjusted three-choice relationship is especially sensitive to the stimulus mix. [Layer checks](files/layer_checks.csv)

![Unadjusted and adjusted early visual correlations with full-grid points and reduced-grid ranges](files/layers.svg)

See also the [A41 analysis of predictive contributions](../../05_neural/A41_origins/contributions/README.md) for a comparison using held-out observations.

## Implications for the manuscript

Report the repeat ranges alongside sensitivity to stimulus composition. The clearest timing mismatch is the three-choice deficit in slowing. Distinguish changes in response time on shared paths from changes in response coverage. Treat the error histories as descriptions of evidence available under the original timing convention.

The archived paths allow reader changes and visual calculations on fixed observations. They cannot determine how the circuit would respond to changes in recurrent weights, conductances, membrane time constants or sensory noise. Testing those parameters would require new matched simulations. No new neural simulation, training, parameter selection or fitting was performed.

[Next analysis · What do the seven stages support?](../../01_behavior/A43_synthesis/README.md)
