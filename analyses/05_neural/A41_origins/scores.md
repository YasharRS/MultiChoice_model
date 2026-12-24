# Where did the choice distributions diverge?

[Overview](README.md) · [Stage scores](files/scores_stages.csv) · [Paired score changes](files/scores_changes.csv) · [Matched time contrasts](files/scores_cutoffs.csv) · [Sensitivity](files/scores_sensitivity.csv)

In both tasks, the observed choices across ten repeats were more concentrated than the selective spike shares at decision. This increased the Brier score relative to those shares in all 15 three-choice conditions and 19 of 20 four-choice conditions. The exception was car at 80% replacement in the four-choice task. A lower Brier score means closer agreement with the distribution of human responses. The intermediate vectors describe how the network distributed activity. They are uncalibrated and have no independent status as behavioral predictions.

## Comparing the same images at the same stopping times

For each path that produced a choice, we measured every signal at its recorded crossing. We preserved the observed omission on every unresolved path at all stages. This keeps the same images, repeat weights and omission probability in each comparison.

| Signal at the recorded crossing | Three choices | Four choices |
|---|---:|---:|
| Selected Conv3 cumulative count shares | 0.706 | 0.627 |
| Softmax allocation from the same counts | 0.982 | 0.416 |
| Integrated sensory input shares | 0.889 | 0.433 |
| Selective spike shares, trailing 50 ms | 0.764 | 0.412 |
| Recorded choice frequencies | 1.062 | 0.489 |
| Uniform probability over named choices, zero omission | 0.667 | 0.750 |

The count-to-softmax change went in opposite directions in the two tasks. Sharpening the same count vector can help when the concentrated mass falls on alternatives that observers also choose frequently. In the three-choice task the increase in concentration outweighed the gain in alignment. In the four-choice task alignment increased more strongly than concentration. These comparisons are conditional on a decision time determined by Wang. The allocation represents only the final contributing bin, while the integrated input combines rates over all bins up to the crossing.

| Later score minus earlier score | Three choices [95% interval] | Four choices [95% interval] |
|---|---:|---:|
| Count shares to softmax allocation | +0.277 [0.241, 0.307] | −0.211 [−0.255, −0.165] |
| Softmax allocation to integrated input | −0.094 [−0.113, −0.074] | +0.017 [−0.006, 0.041] |
| Integrated input to selective spikes | −0.125 [−0.146, −0.102] | −0.021 [−0.033, −0.010] |
| Selective spikes to recorded choices | +0.298 [0.266, 0.330] | +0.077 [0.051, 0.102] |

At 68% and 92% replacement, the last contrast was +0.217 and +0.379 for three choices, and +0.008 and +0.169 for four. The 50 ms spike window is a common diagnostic. The actual decision rules use 20 and 195 ms windows, together with different eligibility criteria. Comparing the two representations therefore does not isolate the causal effect of a threshold or of recurrence.

## What changes with the actual decision window?

The [readout comparison](files/scores_readout.csv) keeps each recorded time, outcome availability and image weight fixed. First replace the common 50 ms shares with the normalized counts in the actual trailing 20 or 195 ms window. Then replace these shares with a unit vector for the reported choice. In both steps average over the ten repeats before scoring. The original rate, gate, gap and dwell already determined the observation time.

| Paired score change [95% object interval] | Three choices | Four choices |
|---|---:|---:|
| 50 ms shares to native shares | +0.060 [0.051, 0.069] | +0.008 [0.001, 0.015] |
| Native shares to recorded choices | +0.238 [0.213, 0.262] | +0.069 [0.037, 0.100] |
| Concentration change in second step | +0.280 | +0.380 |
| Alignment change in second step | +0.042 | +0.311 |

The native share scores were 0.824 and 0.420. The final step increased the score in 15/15 and 16/20 conditions. In four choices, switching to the longer window reduced concentration by 0.091 and reduced alignment by 0.099. These changes largely canceled. At 68% replacement the subsequent step to reported choices even reduced the four-choice score slightly. At 92% it raised it by 0.179. The differences measure how two summaries of the same recorded activity agree with the observed human responses. Changing a readout rule could also change decision times and coverage.

## What was visible before a choice?

The fixed observations include every pathway, even those that later timed out. Both cutoffs precede the earliest choice. At 90.7 ms no final four-choice dwell had started. At 101.7 ms a dwell could already be under way. The last column of this comparison uses eventual choices.

| Choices | Clock time | Counts | Allocation | Input | Spikes | Eventual choices |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 90.7 ms | 0.808 | 0.870 | 0.842 | 0.658 | 1.062 |
| 3 | 101.7 ms | 0.714 | 0.934 | 0.848 | 0.685 | 1.062 |
| 4 | 90.7 ms | 0.740 | 0.781 | 0.754 | 0.719 | 0.489 |
| 4 | 101.7 ms | 0.654 | 0.683 | 0.701 | 0.690 | 0.489 |

For a separate retrospective time comparison, we carried the same known omissions at both the fixed cutoff and each crossing. This changes the early scores. From 101.7 ms to the crossing, the three-choice spike score rose from 0.710 to 0.764, a change of +0.054 [0.032, 0.073]. The four-choice score fell from 0.724 to 0.412, a change of −0.312 [−0.351, −0.273]. The corresponding changes for integrated input were +0.017 and −0.289. These contrasts involve additional visual evidence, continuing neural activity and selection of the observation time by the network. An improvement between times cannot establish that the circuit corrected an error on its own.

## Separating concentration and alignment

For each image, let $h$ be the human proportions over $K$ named choices, $p$ the corresponding model proportions, and $m$ the model omission probability. The named probabilities sum to $1-m$. Define $d_j=p_j-(1-m)/K$. Averaging the squared distance to a one-hot human response, with omission as an extra possible outcome, gives the identity

$$
B = (1-1/K) + \sum_j d_j^2 - 2\sum_j d_j(h_j-1/K) + (1+1/K)m^2.
$$

The terms after the uniform reference are concentration, a subtracted alignment term and omission cost. Alignment depends on direction and magnitude. The terms exactly sum to each score and have no independent causal interpretation.

- **Three choices.** From spikes to choices, concentration increased by 0.362 and alignment increased by 0.064. The net score increased by 0.298.
- **Four choices.** Concentration increased by 0.289 and alignment increased by 0.212. The net increase was 0.077.

The [stage table](files/scores_stages.csv) includes the expected score after randomly permuting entire vectors within each category and replacement level. We evaluated this expectation exactly by replacing each human vector in the inner product with the average human vector over the 36 images. This retains the stage’s concentration and omission costs. For final three-choice responses, the expected score was 1.057 against 1.062 on the observed matching. With four choices, the expected score was 0.518 against 0.489. This calculation checks image-specific correspondence beyond mean category and replacement patterns.

## Construction and uncertainty

1. We read the [A38 input arrays](../A38_transfer/methods.md), [A39 counts](../A39_wang/methods.md) and [A40 human choice data](../../01_behavior/A40_fit/images.md). We checked image and trial identity, reconstructed input integrals against A39, and checked all final scores, choice concentration and random alignment summaries against A40.
2. We used the last delivery bin whose left boundary preceded the cutoff, ending the search at input offset. The full count prefix for this bin was known at its start. Count shares normalize cumulative selected memberships. A site belonging to two pools contributes to both. Allocation uses the corresponding frozen softmax and may remain defined when the current bin adds no events. Input integrates archived rates over the half-open interval from 66.7 ms to the observation time. Spike shares count each selective population in a trailing 50 ms window including the observation tick.
3. We normalized each signal within a path, then averaged the vectors over the ten repeats of an image before calculating the score. Each image carries equal weight. Ties retain their shares. When the total count or integrated dose is zero we assign equal mass to the named choices. At 90.7 ms this affected 64 and 112 images, and at 101.7 ms it affected 19 in each task. All resolved paths had a positive dose by the crossing. All paths had nonzero selective spike totals at the fixed times.
4. The sensitivity table excludes images lacking any active contributing path, restricts to images with all ten paths resolved, combines those restrictions, or excludes the three-choice schedule with conflicting metadata. Restricting to the 508 and 679 fully resolved images, the spike and choice scores at crossing were 0.742 and 1.046 with three choices, and 0.359 and 0.441 with four. Excluding the flagged schedule gave three-choice scores of 0.758 and 1.054. The table reports equal-image scores and alternate trial weights.
5. We resampled 29 or 39 objects within category 4,000 times using the A40 draws, seeds 40053 and 40054. All views and replacement levels of an object stayed together. We used the same draws for each signal and time. The paired score differences were calculated within each draw before taking the 2.5th and 97.5th percentiles. These intervals are pointwise. Human response frequencies, circuit repeats and fitted parameters stayed fixed. The primary rates and scores are conditional on the fitted sample and its recorded image assignments.

Run [scores.py](scores.py) with the authorized DT3 exports in INPUT, the local A38 task arrays in VISUAL and the local A39 task arrays in CACHE.

```sh
python -B scores.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
```
