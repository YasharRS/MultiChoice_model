# When did repeats of the same image diverge?

Ten R10 paths saw the same expected [sensory rate schedule](../A38_transfer/methods.md) for each image. Choices usually agreed. Where two paths picked different alternatives, their early population activity tended to differ in the direction of their eventual choices. The comparison holds the image and expected drive fixed. Variability can still enter through stochastic spike delivery and the circuit.

## Opportunities to observe different outcomes

| Repeat pairs | Three choices | Four choices |
|---|---:|---:|
| All pairs of paths for the same image | 24,300 | 32,400 |
| One / both paths unresolved | 451 / 436 | 562 / 871 |
| Both paths resolved | 23,413 | 30,967 |
| Different choices | 953 (4.07%) | 730 (2.36%) |
| Correct vs. error / two different errors | 731 / 222 | 700 / 30 |
| Images with different choices | 60 / 540 | 47 / 720 |
| Images with fewer than two resolved paths | 7 | 14 |
| Same choice, identical crossing tick | 15,760 | 502 |
| Same choice, different crossing ticks | 6,700 | 29,735 |

Each image contributes 45 unordered pairs before exclusions. The disagreement rates use only jointly resolved pairs. With the target category, replacement level and pair of repeats held fixed, disagreement across **different images** was much higher at 421,650/806,506 (52.28%) and 243,356/1,060,532 (22.95%). For that comparison we paired each image in the lower-numbered repeat with each of the 35 other images in the same condition in the higher-numbered repeat. Images can share an object. Both percentages pool counts across conditions. Neither disagreement rate measures accuracy.

At 68% and 92% replacement, disagreement for identical images was 2.37% and 5.20% with three choices and 1.64% and 4.49% with four. Increasing numbers of unresolved pairs at 92% change which paths enter this comparison.

## Direction and timing of competition

We reconstructed integer spike counts over a trailing 50 ms window ending at each sample from 66.7 through 101.7 ms, inclusive, at 1 ms intervals. The onset sample is a reference at the start of scheduled sensory delivery. The last sample precedes every recorded decision. Each pair enters one of two comparisons.

1. **Choice.** When one repeat selected A and another selected B, we asked whether the A minus B spike count was greater in the repeat that chose A. The sign is unchanged if we swap the names and the two repeats. The comparison does not require A or B to lead all populations at the early sample.
2. **Timing.** When the same option won at different times, we asked whether its early count minus the largest competing count was greater in the faster repeat. The strongest competitor can differ across repeats. Equal crossing ticks supply no ordering and are excluded. Many three-choice paths reached the first permitted tick together.

A positive comparison receives one point, equal neural differences receive half a point and a negative comparison receives zero. We report 100 times the mean score across eligible pairs. The 50% reference corresponds to equal numbers of positive and negative comparisons.

| Contrast | At onset | At 90.7 ms | At 101.7 ms [95% range] | Change from onset to 101.7 ms, points [95% range] |
|---|---:|---:|---:|---:|
| Choice, three | 54.83% | 57.35% | 64.22% [58.39, 70.03] | +9.39 [2.37, 15.42] |
| Choice, four | 58.22% | 66.16% | 68.22% [62.99, 73.54] | +10.00 [3.26, 17.52] |
| Timing, three | 50.98% | 51.51% | 54.96% [52.73, 56.88] | +3.99 [1.53, 6.09] |
| Timing, four | 53.56% | 57.61% | 60.18% [59.22, 61.02] | +6.62 [5.23, 7.93] |

At 101.7 ms the choice comparisons contained 595 positive, 34 tied and 324 negative pairs with three alternatives, and 489 positive, 18 tied and 223 negative pairs with four. Giving every contributing image equal weight yielded 62.95% and 68.43%. Timing comparisons drew on 219 and 706 images. The tables also give estimates excluding neural ties and the signed difference in margins expressed in Hz per neuron.

The outcomes define the pairs and the population labels retrospectively. The 50 ms windows overlap one another and can share spikes with the native readout. The 90.7 ms sample precedes the earliest four-choice winning dwell, although spikes then can still contribute to the reader. The results describe within-image covariation. They cannot establish independent prediction, distinguish specific noise sources or identify a causal role for recurrent connections.

## Uncertainty and reproduction

Repeated use of the same paths makes the pairs dependent. We sampled ten whole repeats with replacement 10,000 times in each task, keeping all images in each repeat. A pair of distinct repeat IDs received the product of their sampled multiplicities. Copies of a single repeat cannot have distinct choices or distinct times on the same image. Each draw used the same weights at all times. The central 95% ranges are pointwise percentiles for the score and its paired change from onset, conditional on these images and the frozen model. With ten repeats these ranges give a limited description of variation across simulations.

Run from this directory with the two verified task caches. The seeds are 39063 and 39064. Counts are restored from population shares and summed rates using pool sizes of 360 and 480 and a 0.05 s window. The script checks the integer reconstruction, all image and repeat slots and the fixed sampling times.

```sh
python -B repeats.py --cache CACHE --out OUTPUT
```

[Pair counts](files/repeats_coverage.csv) · [Condition scores](files/repeats_cells.csv) · [Time courses and intervals](files/repeats_trace.csv) · [Code](repeats.py)

Blank scores indicate zero eligible comparisons. Horse at 68% and dog at 74% with three choices, and cow at 68% and pear at 74% with four, had no jointly resolved pair choosing different alternatives. Small numbers of contributing images make individual condition scores especially sensitive to the observed repeats.
