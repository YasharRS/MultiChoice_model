# Weight distributions at two checkpoints

The [training record](../A14_conv3/files/learned_updates.json) identifies the initial and selected checkpoints. The initial visual network had already been trained. The comparison covers the final training phase only. It uses the same kernels as [A37](../A37_vision/files/learning_layers.csv). No training or simulation was repeated.

## Units and calculations

Count each stored convolutional kernel once, even if the learning module references it. The unit is one coefficient indexed by output channel, input channel, row and column. Conv1 has 200 coefficients, Conv2 has 409,600 and Conv3 has 4,000,000 per task. Validate equal shapes and finite values between zero and one. Pair coefficients by index within each network. Compare the original stored values after conversion from single to double precision, before assigning bins.

- In the summary, differences are selected minus initial. The percentage change in mean is 100 times the mean difference divided by the initial mean. Standard deviations use the population denominator. Percentile estimates interpolate linearly between adjacent ordered values.
- The magnitude table separates exact zeros and seven positive ranges. Percentages use all coefficients in that layer and task at that checkpoint.
- The decades table uses bin 0 for zero. Bins 1 to 45 have lower boundary 10 raised to the bin index minus 46, and upper boundary ten times the lower boundary. Positive bins include the lower endpoint and exclude the upper endpoint except that the last bin includes one.
- The paired table counts Conv3 coefficients by initial and selected bin. Missing combinations have count zero. Coefficients in the same bin may still differ numerically.

## Interpreting the shift

| Choices | Conv3 median before | Median after | Mean before | Mean after | Increased | Decreased |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 2.096e-7 | 1.889e-5 | 0.001383 | 0.000703 | 1,505,565 | 1,014,413 |
| 4 | 5.605e-45 | 2.985e-5 | 0.003722 | 0.001738 | 2,726,924 | 773,057 |

In both tasks more coefficients increased than decreased. The total size of decreases exceeded the total size of increases, so the mean fell. Near-zero positive coefficients and exact zeros have different counts. Neither establishes whether a visual site responded to a given stimulus. [Reconstructed early responses](../A37_vision/layers/findings.md) and [prediction from early signals](../A41_origins/contributions/README.md) address separate questions.

## Checks on the aggregate tables

The six layer totals, counts of increases and decreases and checkpoint means agree with A37. Both histogram resolutions sum to each layer size, and their zero counts agree with the summary. Summing the paired table over each axis recovers the corresponding 46-bin Conv3 marginal in each task. The tables contain no trial records or individual kernel arrays.

## Reproduction

Run `python -B summarize.py --checkpoints INPUT --out rebuilt` with NumPy and authorized checkpoint directories INPUT/3class and INPUT/4class. The script verifies checkpoint hashes against A14 before reading the three kernels. It writes only the four aggregate CSV tables.
