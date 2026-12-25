# How the distribution of visual weights changed in the final learning phase

- ID | A47
- Status | Reported
- Context | R10 visual checkpoints and complementary layer analyses

## Analysis

For each task, we compared the same 4,409,800 convolutional coefficients before the final learning phase and at the selected checkpoint. A37 describes the number of changes and the shift in total weight. Here we ask how the distribution changed, distinguishing exact zeros from very small positive values.

## Finding

Conv1 and Conv2 were unchanged within each task. In Conv3 the median rose while the mean fell. Among four million weights per network, none initially equaled zero. At the selected checkpoints 682,018 (17.05%) were zero with three choices and 558,414 (13.96%) with four. The share at or above 0.1 fell from 1.185% to 0.224% in the four-choice network. The two tasks started with different distributions.

## Limits

These are paired checkpoint summaries for two trained networks. They do not measure the full training trajectory, the effect of training on behavior or the causal effect of the number of alternatives. Individual weights share training histories and are not independent experimental replicates.

## Evidence

- [Definitions, interpretation and consistency checks](<methods.md>)
- [Layer summaries and quantiles](<files/summary.csv>)
- [Magnitude groups, including exact zeros](<files/magnitude.csv>)
- [Counts by power of ten](<files/decades.csv>)
- [Paired Conv3 magnitude transitions](<files/paired_decades.csv>)
- [A37 training history and weight mass](<../A37_vision/learning.md>)
- [A37 visual feature maps](<../A37_vision/feature_maps/README.md>)
- [A37 early layer activity and decoding](<../A37_vision/layers/findings.md>)
- [A41 contributions to human behavior](<../A41_origins/contributions/README.md>)
- [Recompute aggregate distributions](<summarize.py>)
