# How competition in Wang became a decision

[Paired changes at 50 and 100 ms](postchoice_stats.md) · [Seven-page illustrated report](files/wang.pdf) · [All 35 conditions](files/wang_cells.csv) · [Methods and reproduction](methods.md) · [All evidence and code](analysis.md) · [Analysis catalog](../../README.md)

**The two fitted circuits reached their decisions under different constraints.** In the three-choice network, the leading population already passed the rate threshold on every path at gate opening. Its lead over the runner-up determined the wait. In the four-choice network, the main delay was reaching the rate threshold. In both tasks the population leading at a common early time often differed from the eventual choice.

We used the frozen R10 archive for 1,260 images across ten repeats. Replaying the decision rules on selective population counts recovered every recorded decision and timeout. We ran no new simulations, parameter searches or fits.

| Measurement | Three choices | Four choices |
|---|---:|---:|
| Paths | 5,400 | 7,200 |
| Correct / incorrect / unresolved | 3,339 / 1,914 / 147 | 6,003 / 941 / 256 |
| Integrated input leader matches choice at 101.7 ms, from [A38](../A38_transfer/README.md) | 75.23% | 58.32% |
| Population leader matches choice at 101.7 ms | 60.73% | 43.92% |
| Population leader matches choice at the recorded crossing | 97.70% | 98.99% |
| Median crossing on the circuit clock | 114.7 ms | 158.2 ms |
| Same-image pairs with different choices among jointly resolved pairs | 4.07% | 2.36% |
| Target leads 100 ms after an error, all errors | 18.13% | 50.05% |

Agreement includes correct choices and errors. Ties contribute no match. We measured population leadership with a common trailing 50 ms window. The native readers use 20 and 195 ms and select the winner by construction. The crossing depends on the activity being measured. Agreement there describes a recorded event and cannot measure independent predictive accuracy.

## 1 · The first 35 ms of sensory drive

Input began at 66.7 ms. We used the same interval through 101.7 ms for every path, including timeouts. At 68% replacement, the target’s average share exceeded the strongest rival by 10.24 and 8.37 percentage points. At 92%, the target trailed by 2.02 and 5.91 points. Against the **average** rival at 92%, the corresponding differences were +5.50 and −0.12 points. The strongest rival was determined separately on every path at every sample.

![Early individual pool firing rates and target share advantages](files/competition.svg)

The three-choice effect varied across intermediate levels. The strongest-rival margin peaked at 80% replacement. From 68% to 92%, normalized entropy increased from 0.750 to 0.909 and from 0.883 to 0.979. With spike shares more evenly distributed, an early leader could have a very small lead.

Giving each object equal weight, the change in target share minus strongest rival share was −12.12 points [−21.15, −3.24] with three choices and −14.80 [−19.19, −10.24] with four. These pointwise 95% intervals resample objects within category. The direction held when omitting each object in turn. This contrast uses a fixed time and a strongest rival. The [earlier temporal cluster test](../A20_temporal/analysis.md) uses mean rivals, contiguous time samples and multiplicity correction. Its adjusted pre-choice values were 0.0569 and 0.00032.

[Onset time courses](files/onset.csv) · [Object sensitivity](files/object_changes.csv) · [Summary by replacement](files/summary.csv)

## 2 · Where early leaders and choices diverged

![Target advantage, choice agreement and timeouts for all 35 conditions](files/conditions.svg)

Every cell contains 36 images with ten repeats each. Two examples follow the [input analysis](../A38_transfer/README.md). They are descriptive.

- **Cow, three choices, 80% replacement.** The cow population led at 101.7 ms on 195 paths. Another population led on 152 and 13 had ties. On 83 of the 152 paths a rival lead preceded a correct choice. On 38 of the 195 a target lead preceded an error.
- **Cup, four choices, 92%.** The target led on 53 paths, a rival on 283 and 24 had ties. Of 174 initially rival-led paths ending in a cup choice, integrated input favored cup by the decision on 173. Across the full cell, 215 paths were correct, 91 were errors and 54 were unresolved.
- **Cow, four choices, 92%.** This cell had the largest number of timeouts, 109 of 360. The rate test accounted for 105 and the dwell test for four. We identified this example after inspecting the grid.

Across all conditions, when the two early leaders were unique and disagreed, the subsequent choice matched the **input / population / another option** on 814 / 174 / 146 paths with three choices and 1,237 / 346 / 620 with four. Incoming evidence can change after the cutoff. Early population activity also includes fluctuations before delivery.

[Option-specific rates and errors](files/options.csv) · [Transitions](files/transitions.csv) · [Reader by condition](files/reader_cells.csv) · [Window sensitivity](files/alignment.csv)

## 3 · Competition up to the crossing

With at least five consecutive 1 ms samples required to identify a run, the lead changed between qualifying runs on 2,594 of 5,396 and 3,784 of 7,183 eligible paths in the early interval. At ten samples these counts fell to 1,140 of 5,179 and 1,515 of 6,753. A brief early fluctuation can count as a change under one convention and disappear under another.

![Chosen and competing populations before correct and incorrect choices](files/formation.svg)

The chosen population led in the common 50 ms measure on 5,132 and 6,874 paths at decision. Within those subsets, the median continuous span of sampled leadership immediately before the decision was 22 ms and **at least 50 ms**, respectively. The analysis looks back 50 ms. The selected population led throughout this interval on 567 and 3,476 paths. Decision alignment selects both the endpoint and the population retrospectively.

The 5 ms drift of target share relative to mean rivals fell from 6.39 to 1.68 per second and from 5.23 to 0.04 between 68% and 92%. The early trajectory length fell from 0.461 to 0.371 and from 0.291 to 0.201. We reproduced the earlier [drift and diffusion](../A18_dynamics/analysis.md) and [geometry](../A19_geometry/analysis.md) summaries. These effective measures depend on the rate window and sampling interval.

[Leader runs](files/runs.csv) · [Aligned trajectories](files/aligned.csv) · [Early and late states by outcome](files/outcomes.csv)

## 4 · Which part of the decision rule limited the response?

![Decision frequency, elapsed time and timeout reasons](files/readout.svg)

In the three-choice task, 3,704 paths reached the first permitted tick. This is 68.59% of all paths or 70.51% of resolved paths. Every timeout lacked sufficient separation. In the four-choice task, 244 of 256 timeouts failed to pass the rate threshold. The remaining 12 failed to sustain a qualifying lead for 12 ms.

Of 333 interrupted first attempts in the four-choice task, 321 later produced a response. In 114, a different population ultimately won. These included 100 shifts from a rival to the target, three from target to rival and 11 between rivals. These events all preceded commitment.

[Full replay, gate and dwell analysis](reader.md) · [Timing by level](files/reader_timing.csv) · [Control trials](files/reader_controls.csv)

## 5 · Repeating the same image

![Choice disagreement and within-image contrasts before the decision](files/repeats.svg)

Two repeats chose different options on 953 of 23,413 and 730 of 30,967 jointly resolved pairs. Only 60 and 47 images contributed these discordant pairs. When one repeat selected A and another B, the relative spike count of A versus B tended to be higher on the A path. Scoring ties as half, the scores at 101.7 ms were 64.22% [58.39, 70.03] and 68.22% [62.99, 73.54]. Their changes from onset were +9.39 and +10.00 points. For equal choices at different times, the chosen pool tended to have a larger early lead on the faster path. These comparisons hold the scheduled visual evidence fixed. They cannot distinguish different sources of stochastic variability.

[Matched pairs and uncertainty](repeats.md) · [Coverage](files/repeats_coverage.csv) · [Scores by condition](files/repeats_cells.csv)

## 6 · Rival choices and subsequent activity

![After an error, the target can gain the lead while input continues](files/postchoice.svg)

Among **all errors**, the target led 100 ms later on 347 of 1,914 three-choice and 471 of 941 four-choice paths. To identify actual changes from the chosen pool, we restricted the comparison to errors on which that pool led at the crossing under the common 50 ms measure. This excluded 45 and 56 errors.

| Target leads 100 ms later | Three choices | Four choices |
|---|---:|---:|
| All eligible errors | 333 / 1,869 | 421 / 885 |
| Additional input favored target | 318 / 510 | 421 / 585 |
| Additional input had another leader, a tie or no events | 15 / 1,359 | 0 / 300 |
| Images contributing to both input groups | 4 / 218 | 6 / 118 |

The new evidence and measured spike windows overlap. The input groups consist mostly of different images. On four-choice errors, the 50 ms check gave 324/534 and 6/351, so the complete separation at 100 ms depends on the time chosen. In every analysis the archived choice remains unchanged. This pattern describes continued processing after a decision and cannot establish an independent corrective effect of recurrence.

[Path transitions by condition](files/followup.csv) · [Additional sensory input at 50 and 100 ms](files/error_input.csv)

## 7 · After sensory delivery stopped

![Presentation, selective population gaps after offset and final large gaps](files/persistence.svg)

Of paths with a unique leader at 566.7 ms, the same population led at the last recorded sample on 3,958/5,328 and 6,867/7,197. When the top two rates differed by more than 10 Hz at offset, the same population retained that large lead at the last sample on 3,403/3,464 and 6,492/6,492. Requiring this at **all eight sampled times** gave 3,403 and 6,448. These counts do not test continuity between samples. A strong population can encode an incorrect option.

Both archives continue until 2,999.9 ms. The three-choice decision deadline was 566.7 ms. The four-choice rule allowed 49 further decisions after input offset. Every preferred-input control chose the stimulated option, 200 per task. Three of 200 and one of 200 background controls yielded decisions. No control entered the condition analyses.

[Full presentation](files/presentation.csv) · [Outcome groups after offset](files/persistence.csv) · [Gap sensitivity](files/retention.csv) · [Control rates](files/controls.csv)

## Interpretation for the paper

The most direct evidence concerns the **sequence of events**. Early competition depended on the image and the repeat, the fixed readout constrained when a response became possible, and selective activity continued after that response. To interpret a change in leader, we need to know whether it preceded the response and whether new evidence arrived in the meantime.

Selective population counts alone cannot identify inhibitory firing, synaptic currents or the causal role of NMDA. The two tasks also differ in stimuli, fitted parameters and readout rules. These results describe the fitted networks and cannot establish a human neural mechanism, isolate the effect of choice count, or determine whether recurrence is necessary. See the [accumulator comparison](../A17_accumulator/analysis.md) and [proposed recurrence test](../../07_proposals/P03_recurrence/analysis.md).

[Next analysis · How closely did Wang reproduce human behavior?](../../01_behavior/A40_fit/README.md)

[Integrated analysis · Tracing errors from Conv3 through Wang to behavior](../A41_origins/README.md)
