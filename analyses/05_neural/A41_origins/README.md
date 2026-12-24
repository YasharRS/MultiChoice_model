# Tracing R10 errors from Conv3 to behavior

[Eight-page illustrated report](files/origins.pdf) · [All 35 conditions](files/integrated_cells.csv) · [Methods and reproduction](methods.md) · [Evidence register](analysis.md) · [Analysis catalog](../../README.md)

**In the three-choice task, the same wrong option usually led in Conv3 counts, integrated sensory input and recent Wang activity at decision. In four choices the signals often disagreed.** In 334 of 941 four-choice errors the latest count favored the target while the accumulated input still favored the rival that Wang chose. On the corresponding images people chose that rival only 6.0% of the time, weighting images by those errors.

This analysis joins [human behavior](../../01_behavior/A36_human/README.md), [visual responses](../A37_vision/README.md), [evidence transfer](../A38_transfer/README.md), [Wang dynamics](../A39_wang/README.md) and [behavioral fit](../../01_behavior/A40_fit/README.md). It uses 25,109 eligible human trials and the frozen R10 archive. Each of 1,260 images has one visual representation and ten circuit paths. No training, simulation, fit or decision rule was changed.

### Related analysis

[Predicting behavior from early visual and Wang activity](contributions/) compares held-out objects across the same 35 conditions. It measures the additional predictive value of each stage for accuracy, movement onset and confidence.

## 1 · What supported the chosen rival?

| At the recorded decision | Three choices | Four choices |
|---|---:|---:|
| Correct / wrong / unresolved | 3,339 / 1,914 / 147 | 6,003 / 941 / 256 |
| Wrong choices with a unique matching input leader | 1,850 (96.7%) | 866 (92.0%) |
| **All three signals favor the chosen rival** | **1,641 (85.7%)** | **433 (46.0%)** |
| Count differs or ties, input and activity agree with choice | 187 (9.8%) | 406 (43.1%) |
| Input differs or ties, activity agrees with choice | 41 (2.1%) | 46 (4.9%) |
| Activity differs or ties, native reader selects rival | 45 (2.4%) | 56 (6.0%) |

The final four rows partition wrong decisions, working backwards from the reader. Percentages exclude timeouts. The count is cumulative over selected Conv3 memberships through the latest contributing delivery bin. Input is the expected number of events delivered since 66.7 ms per option source. Activity uses the trailing 50 ms of selective spikes. The original reader uses 20 or 195 ms. At a native decision the native leader agrees by construction.

The all-three proportions had 95% object intervals of 80.9–89.5% and 36.7–54.2%. Across five spike windows from 20 to 195 ms the counts ranged from 1,619 to 1,662 and 433 to 437. At 90.7 ms only 505 and 160 eventual errors already had all three matches. At 101.7 ms the counts were 703 and 253. A snapshot at the circuit’s stopping time cannot establish when an error began.

![Leaders on wrong paths, mutually exclusive groups at decision and sensitivity to five trailing windows](files/routes.svg)

[Checkpoints](files/checkpoints.csv) · [All joint states](files/sequences.csv) · [Window sensitivity](files/window_check.csv) · [Object intervals](files/object_checks.csv)

## 2 · When the target took the count lead

Cumulative counts determine the allocation for the current bin. Earlier bins retain their weight in the accumulated input. In the following comparison the **integrated input favored the chosen rival in both groups**. Group T had the target ahead in current counts. Group R had the chosen rival ahead in counts. Other count leaders and ties are excluded here.

| Measurement | Three choices | Four choices |
|---|---:|---:|
| T paths / images | 82 / 22 | 334 / 59 |
| R paths / images | 1,662 / 196 | 437 / 58 |
| T as a fraction of wrong decisions | 4.3% | 35.5% |
| T with rival leading the 50 ms activity at decision | 81 / 82 | 315 / 334 |
| T median duration of most recent target count lead | 14.70 ms | 9.95 ms |
| T mean fraction of input delivered during that lead | 28.8% | 20.8% |
| T with target leading the full input by stimulus offset | 70 / 82 | 319 / 334 |
| Target leads activity 100 ms later, T vs R | 73.2% vs 14.6% | 79.9% vs 24.9% |
| Difference in percentage points [95% interval] | +58.6 [32.1, 79.3] | +55.0 [39.5, 68.9] |
| Same images only, T minus R [95% interval] | −9.3 [−28.2, 1.9] | +8.0 [2.2, 12.0] |

**The pooled difference depends strongly on the images.** Only 13 and 17 images had both histories across their wrong repeats. On these images the four-choice T group reached its decision 188.5 ms later on average, even after weighting images equally. In every T path with a target lead at +100 ms the new input over those 100 ms also favored the target. A later lead can reflect continuing sensory drive. It leaves the original decision unchanged and cannot identify a recurrent correction.

![New input and activity after decision with the same images compared in the bottom row](files/histories.svg)

[Full history groups](files/rival_history.csv) · [Five-ms follow-up](files/followup.csv) · [Within-image comparison](files/overlap.csv)

## 3 · Which mistakes mattered for agreement with people?

Horse was chosen on 410 three-choice cow paths. All three measurements favored horse at decision in 380. The most frequent four-choice confusion was pear to cow. Only 57 of 205 had all three signals favoring cow. Another 109 had counts favoring pear and integrated input favoring cow. Across all wrong paths, people selected Wang’s rival on average 21.1% and 9.3% of the time on the corresponding images. They selected the true target 56.2% and 70.5% of the time.

![Target rows by chosen rival columns with counts for two patterns of evidence](files/alternatives.svg)

The [condition grid](files/integrated_cells.csv) joins visual activation, evidence transfer, reader criteria, wrong options, timeouts, choice scores, timing and confidence. The examples below illustrate different ways an accuracy difference can arise. Each row covers 360 paths. Signs are Wang minus human.

| Choices, target, replacement | Wrong | All three agree | T | Timeout | Accuracy gap |
|---|---:|---:|---:|---:|---:|
| 3, cow, 80% | 109 | 99 | 1 | 0 | +18.75 pp |
| 4, pear, 86% | 100 | 48 | 33 | 0 | −9.48 pp |
| 4, cup, 92% | 91 | 32 | 36 | 54 | −7.41 pp |
| 4, cow, 92% | 58 | 52 | 1 | 109 | −3.69 pp |

In four-choice cup at 92%, the target led 100 ms later on 35 of 36 T paths. In cow at 92%, the largest loss came from missing decisions. Of 109 timeouts, 105 never passed the rate threshold and four failed to sustain a qualifying lead. All 147 three-choice timeouts failed the gap criterion. The corresponding four-choice totals were 244 rate failures and 12 dwell failures.

![Counts of wrong choices and timeouts plus signed accuracy differences in all 35 conditions](files/conditions.svg)

[Named competitors](files/rivals.csv) · [Outcome profiles](files/outcome_support.csv) · [All counts](files/origins_cells.csv) · [Native rules](../A39_wang/reader.md)

## 4 · Why similar mean accuracy can hide different choices

Each model path is compared with the response fractions of people viewing the same image. A correct Wang choice contributes the human error fraction. A wrong or missing choice loses the human target fraction. An adjustment accounts for unequal human trial counts per image. These are expected comparisons under independent pairing within image. No person was assigned to a model repeat.

| Contribution to the accuracy gap (pp) | Three choices | Four choices |
|---|---:|---:|
| Correct against human error | +24.992 | +10.836 |
| Wrong choice against human target | −19.923 | −9.218 |
| Timeout against human target | −1.243 | −2.128 |
| Human image weighting | −0.005 | −0.034 |
| **Net gap before rounding** | **+3.822** | **−0.544** |

In three choices the all-three group alone contributed −16.90 points. In four choices its contribution was −3.83, smaller than the −4.41 from input and activity agreeing after a count mismatch or tie. Cow at 80% in three choices gained 35.14 points on correct decisions against human errors and lost 16.39 on rivals. This explains how 109 wrong decisions can coexist with a large positive accuracy gap.

![Distances of target shares to accuracy, opposing contributions and net differences by replacement](files/balance.svg)

The mean absolute difference between full input target share and human accuracy was 2.49 and 0.07 points. Human performance informed visual selection, and full delivery often extends past the decision. Retaining timeouts as zero and truncating at choice gave 5.35 and 9.89 points. Replacing native spike shares with actual choices brought four-choice mean absolute distance from 20.15 to 3.61 points. These comparisons concern only the target mean within a condition.

**The full choice distribution tells a different story.** Against human responses on matched images, the Brier score increased from 0.824 to 1.062 and from 0.420 to 0.489 when replacing native activity shares with observed choice frequencies. This occurred in 31 of 35 conditions. Concentration rose more than alignment improved on average. The neural shares are uncalibrated descriptors. No alternative model was fitted or evaluated on a new sample.

![Brier scores across signals and changes in score, concentration and alignment by replacement](files/distribution.svg)

[Accuracy accounting](files/human_balance.csv) · [Target shares](files/target_shares.csv) · [Distances](files/target_distances.csv) · [Choice scores and controls](scores.md)

## 5 · Time and confidence

The three-choice minimum possible departure contributed 20.63 ms of the 48.20 ms mean absolute timing difference. Across replacement levels, waiting for a sufficient lead accounted for the entire 46.25 ms slowdown. With four choices, waiting for sufficient rate accounted for 119.18 of 122.16 ms. At 92% the four-choice difference changed from −9.14 ms when pooled to +37.62 ms on equally weighted available images within each category. Restricting to images with all ten decisions gave −26.49 ms. See [timing and early evidence](timeparts.md).

![Departure times, absolute errors and sensitivity to resolved image selection](files/timing.svg)

Scores on errors contributed +4.03 and +2.88 points to confidence gaps of +4.00 and +1.41. The integrated input favored the chosen rival in all 355 and 234 C1 errors with scores of at least 80. The target led activity at +100 ms on 15 and 197 paths. Cup alone contributed 158 of those 197. [Confidence analysis](confidence.md) covers other cutoffs, screening and unequal outcome frequencies.

![Signed confidence gaps, their components and evidence on high-scoring wrong responses](files/confidence.svg)

## Interpretation for the paper

The evidence supports two descriptive findings. The selected visual signal and the accumulated drive often support the same wrong option at decision, particularly in three choices. In four choices, the timing of input relative to the decision makes the latest count a poor substitute for the evidence already delivered. Agreement on mean accuracy can coexist with overly concentrated choices on individual images.

Task differences include stimuli, selected pools and reader parameters. These data cannot separate their causal contributions. A controlled test would vary the timing of delivery while holding total evidence fixed, or change the reader on the same recorded trajectories. This analysis uses the original decisions throughout. [Methods and limitations](methods.md) give timing conventions, sample restrictions and verification steps.

[Next analysis · How stable are the R10 results?](../../04_statistics/A42_stability/README.md)
