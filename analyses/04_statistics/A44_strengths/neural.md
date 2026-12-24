# Does the link between early competition and decisions survive changes in objects and repeats?

[Crossed estimates](files/neural.csv) · [All 36 samples per contrast](files/neural_trace.csv) · [Code](neural.py) · [Original repeat analysis](../../05_neural/A39_wang/repeats.md)

**The clearest increase concerned the timing of four-choice decisions.** For the same image and final choice, the faster repeat more often had the larger neural lead by 101.7 ms. The score increased by 6.62 percentage points from sensory onset, with a pointwise 95% range of 4.21 to 8.92 points when varying both objects and repeats. The other three changes had ranges that included zero.

## Same image, different outcomes

Each image had ten recorded paths with the same scheduled sensory rates. We used the trailing 50 ms of selective spikes at sensory onset (66.7 ms) and 35 ms later (101.7 ms), before the earliest decision. Only pairs of resolved paths entered. We asked two questions.

- **Choice.** When one repeat chose A and another chose B, was the difference in spike counts between A and B larger in the repeat that chose A?
- **Timing.** When both chose A, was A's lead over its strongest rival larger in the faster repeat? We excluded pairs with equal crossing ticks. The strongest rival could differ between repeats.

An aligned comparison scored one, an exact neural tie scored half and the opposite ordering scored zero. Percentages average these scores over eligible pairs. A score of 50% means equal numbers of positive and negative orderings. Each pair kept the same eventual outcome labels at every sample.

| Choices | Comparison | Images / objects | Pairs | At onset | At 101.7 ms [95% range] | Change in percentage points [95% range] |
|---|---|---:|---:|---:|---:|---:|
| 3 | Choice | 60 / 26 | 953 | 54.83% | 64.22% [54.23, 73.96] | +9.39 [−3.13, 22.29] |
| 4 | Choice | 47 / 25 | 730 | 58.22% | 68.22% [57.17, 78.26] | +10.00 [−3.63, 22.63] |
| 3 | Timing | 219 / 29 | 6,700 | 50.98% | 54.96% [51.42, 58.68] | +3.99 [−0.13, 8.17] |
| 4 | Timing | 706 / 39 | 29,735 | 53.56% | 60.18% [58.28, 61.94] | +6.62 [4.21, 8.92] |

At 101.7 ms all four lower bounds exceeded 50%. The onset scores already showed some alignment. The paired changes address whether that alignment grew during the first 35 ms of sensory delivery. For choice, the two tasks had just 60 of 540 and 47 of 720 images on which different alternatives won. For timing, the three-choice reader yielded many exact crossing ties. This limits how much of the stimulus set can inform each question.

## Why the range widened

The [earlier calculation](../../05_neural/A39_wang/files/repeats_trace.csv) varied only repeats. Varying only objects also gave positive lower bounds for each change. Once both varied, three of the four lower bounds moved below zero. Deleting any one object at a time left all changes positive. Such omissions do not capture the combined uncertainty.

| Choices | Comparison | Repeat-only change range | Object-only change range | Equal image change | Equal object change | Excluding ties at either endpoint |
|---|---|---:|---:|---:|---:|---:|
| 3 | Choice | [2.37, 15.42] | [1.55, 18.10] | +7.16 | +9.71 | +9.51 |
| 4 | Choice | [3.26, 17.52] | [1.38, 18.37] | +10.37 | +12.33 | +9.45 |
| 3 | Timing | [1.53, 6.09] | [1.91, 6.36] | +5.34 | +5.05 | +4.41 |
| 4 | Timing | [5.23, 7.93] | [5.15, 8.10] | +6.21 | +6.67 | +6.68 |

All entries are percentage points. The last three columns are sensitivity estimates on the original sample. Equal image or object weighting gives each contributing image or physical object the same total weight. The tie exclusion removes any pair with a neural tie at either endpoint from both endpoint scores.

## Dependence and interpretation

We sampled whole objects with replacement within each target category, carrying all views and replacement levels together. We independently sampled ten whole repeats with replacement, using the same repeat weights for every image in the task. In each of 10,000 draws the weight of an eligible pair was the object's multiplicity times the product of the two repeat multiplicities. Duplicates of the same path cannot produce different choices or different crossing times. No pair was sampled independently. Identical weights at all 36 samples preserved pairing in the change from onset. All draws had eligible pairs for both comparisons.

The reported 2.5th and 97.5th percentiles are exploratory and pointwise. The time course does not identify an onset of statistical significance. Pairs were defined by eventual outcomes and spikes in early windows may overlap those used by the decision rule. Background activity and stochastic sensory delivery can both vary across repeats. The results describe within-image associations in the two frozen models. They cannot identify a causal role for recurrence, distinguish sources of noise or demonstrate prediction of human behavior.

## Reproduction

Use the local caches rebuilt from the [A39 release instructions](../../05_neural/A39_wang/methods.md). Run from this directory using the project environment with NumPy and pandas. CACHE contains `3class.npz` and `4class.npz`. OUTPUT is a new working directory. No human records or new simulation are needed.

```sh
python -B neural.py --cache CACHE --out OUTPUT
```

The program checks release labels, image and repeat keys, physical object membership, choices and crossing times. It checks the reconstructed integer spikes and all 144 concordance values, tie counts and repeat-only intervals against A39. It also compares batched resampling with direct pair weights on four draws per contrast. The repeat seeds are 39063 and 39064 as in A39. The object seeds are 44093 and 44094. In both tables, `lower95` and `upper95` describe the score at the indicated time (101.7 ms in the summary). The `change_` bounds describe the paired change from 66.7 ms.
