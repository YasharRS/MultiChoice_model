# What do the seven R10 analyses support?

**[Start here for the manuscript](manuscript_summary.md)** · [Choice prediction, stability and continued competition](competition.md) · [Confidence tests across 35 conditions](confidence.md) · [Statistical evidence and tables for the behavioral fits](statistical_evidence.md) · [Five-page illustrated synthesis](files/synthesis.pdf) · [Proposed Results and Discussion](paper.md) · [Claims and limits](claims.md) · [All 35 conditions](files/conditions.csv) · [Methods](methods.md) · [Evidence register](analysis.md)

**The fitted model captured how behavior changed with visual degradation more consistently than how much it changed.** The clearest case was three-choice timing. The human and model mean times to start moving were only 0.34 ms apart, yet the model reproduced just 46.25 ms of the observed 171.89 ms increase. The decision rule placed a lower bound on departure time and concentrated most decisions at that bound.

This synthesis links the seven analyses of the frozen R10 release. It covers 25,109 eligible human trials, 20 participants per task, 1,260 images and 12,600 recorded paths. The tasks had different stimuli and fitted settings. All comparisons below concern these two fits.

## 1 · The behavioral effect and its magnitude

As more foreground pixels were replaced, both humans and Wang made fewer correct choices, started moving later and reported lower confidence. At the task level, the direction agreed at all 24 adjacent steps. Within categories it agreed at 79 of 84 steps. These counts share observations. Complete agreement across all 12 steps in a task recurred in only 18.4% and 60.6% of joint resamples.

![Accuracy, cursor departure and confidence in both tasks across five replacement levels](files/behavior.svg)

The table compares 92% with 68% replacement. Differences are **Wang change minus human change**. Brackets give pointwise 95% bootstrap intervals varying participants, objects and repeats together. Accuracy differences are in percentage points (pp). Confidence is on a 0–100 scale.

| Choices | Measure | Human change | Wang change | Difference [95% interval] |
|---|---|---:|---:|---:|
| 3 | Accuracy (pp) | −26.63 | −25.65 | +0.98 [−11.90, 13.35] |
| 3 | Departure (ms) | +171.89 | +46.25 | **−125.64 [−217.02, −44.78]** |
| 3 | Confidence | −32.37 | −14.06 | **+18.31 [10.05, 26.23]** |
| 4 | Accuracy (pp) | −28.34 | −34.10 | −5.76 [−15.36, 4.18] |
| 4 | Departure (ms) | +168.67 | +122.16 | −46.52 [−118.20, 18.30] |
| 4 | Confidence | −19.12 | −17.44 | +1.68 [−5.69, 8.59] |

**How averaging hides the mismatch.** At 80% replacement with three choices, Wang was 45.94 ms early for cow, 10.73 ms early for dog and 58.57 ms late for horse. The signed average was only +0.63 ms. The average absolute discrepancy was 38.41 ms. This is why the paper should show the [35 condition estimates](files/conditions.csv) alongside the [task profiles](files/profiles.csv).

## 2 · Visual evidence and population competition

On every sampled object, a smaller fraction of Conv3 sites had responded by visual bin five at 92% than at 68% replacement. In the first 35 ms of sensory delivery, the target's advantage over its strongest rival fell from 2.19 to 0.54 expected events per source in three choices and from 2.25 to −0.24 in four. Before any decision, the target's mean advantage in spike share also fell, by 12.12 and 14.80 pp.

![Conv3 recruitment, early integrated input and target advantage in selective Wang populations](files/stages.svg)

These are complementary measurements of the fitted model. Only three delivery bins had begun by the common 101.7 ms circuit checkpoint. The bin-five visual summary includes later evidence. Each measurement can identify a different strongest rival. [Object-weighted contrasts and intervals](files/signals.csv)

## 3 · Decision timing and the history of an error

In three choices, 3,704 of 5,253 resolved paths reached a decision at the first permitted tick. The earliest mapped departure was 662.84 ms, later than seven human condition means. The entire modeled increase came from waiting for a sufficient lead over the runner-up. In four choices, waiting for the firing-rate criterion accounted for 119.18 of the 122.16 ms increase.

![Readout constraints, evidence on wrong decisions and components of slowing](files/formation.svg)

On 1,641 of 1,914 wrong three-choice decisions and 433 of 941 wrong four-choice decisions, the chosen rival led in cumulative Conv3 counts, integrated input and recent spikes at the crossing. On 334 four-choice errors, the target already led in counts while the accumulated input still favored the chosen rival. A 16.7 ms shift in the input schedule with spikes held fixed reversed the ordering of three-way agreement between tasks. Keep these as timing-dependent descriptions of recorded errors. [Decision and error accounting](files/decision_account.csv)

## 4 · What changes at finer resolution?

- **Images.** Accuracy rank correlations of 0.752 and 0.916 across conditions became −0.004 and 0.265 when comparing images after subtracting condition means. These measures answer different questions about the same data.
- **Time.** The central 80% of correct departure times spanned 643 and 404 ms in people and 14 and 144 ms in Wang, averaging widths within participants or repeats. Adding a constant delay cannot widen the model distributions.
- **Confidence.** The correct–error separation was smaller by 9.95 and 18.63 points in Wang. Only the four-choice task showed a clear deficit in confidence ranking within conditions. The model assigned especially high scores to wrong choices.
- **Individuals.** In each task, 16 of 20 centered participant confidence profiles were closer to the mean of the other participants than to Wang. The model had been selected using human data.

![Agreement at the condition and image levels, correct-response widths and confidence separation](files/resolution.svg)

[Response distributions](files/distributions.csv) · [Participant profiles and exploratory prediction](files/additional_comparisons.csv)

## 5 · Which findings should lead the paper?

The three-choice slowing deficit is the clearest primary discrepancy. The smaller confidence decline in that task is secondary. These were the only two of six endpoint differences whose joint intervals excluded zero. The four-choice accuracy difference excluded zero with images fixed and included it when objects varied. None of the intervals establishes equivalence.

![Changes in behavior with images fixed and with objects resampled](files/intervals.svg)

All 1,023 nonempty repeat subsets per task stayed within both primary numerical references. Joint variation in participants, repeats and objects reduced the fraction inside both references to 34.24% and 50.90%. The three-choice run missed its original confidence coverage requirement. The four-choice run met its protocol. Neither the subset checks nor this synthesis changes those decisions.

**For the paper**, lead with the human degradation effect, show where early target evidence weakens, then use the departure floor and distribution widths to explain what a close mean fit can hide. Keep the error histories and prediction probes exploratory. The data support a description of these fitted circuits. Human neural causation, the necessity of recurrence and generalization to new stimuli remain open.

[Read the proposed text](paper.md) · [Check each claim against its source](claims.md) · [Return to the catalog](../../README.md)

[Next analysis · Where did Wang improve on a simple accumulator?](../../04_statistics/A44_strengths/README.md)
