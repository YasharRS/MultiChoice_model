# Visual encoding and learning in the selected R10 checkpoints

**The final learning phase changed Conv3 in both tasks.** The 40 most frequent winning channels accounted for about four fifths of the teaching events. The largest changes in incoming weights occurred in groups that already held most of the initial weight mass.

## Image to first event

The [gray-background encoder](../../../vision/preprocessing.py) surrounds each 256 × 256 grayscale image with six pixels of intensity 127. Two 7 × 7 difference-of-Gaussians filters with reversed standard deviations (1, 2) and (2, 1) produce ON and OFF responses. Thresholding at 50 and local normalization with parameter 8 precede latency coding. Stronger responses enter the cumulative wave earlier. The 30 bins express rank order in time. They have no intrinsic duration in milliseconds.

| Stage | Operation | Output channels × spatial dimensions per bin |
|---|---|---:|
| Encoder | Gray border, filtering and latency coding | 2 × 262 × 262 |
| Conv1 | Width 5, pad 2, threshold 5 | 4 × 262 × 262 |
| Pool1 | Width 7, stride 6 | 4 × 43 × 43 |
| Conv2 | Width 16, pad 1, threshold 5 | 400 × 30 × 30 |
| Pool2 | Width 2, stride 2 | 400 × 15 × 15 |
| Conv3 | Width 5, pad 2, fixed channel thresholds | 400 × 15 × 15 |

These dimensions follow from the [network](../../../vision/model.py). Convolutional padding adds zeros in spike space. At Conv3, each channel shares a [threshold](../../../vision/homeostatic_controls.py) across its 225 spatial sites. The threshold equals half the sum of the initial incoming weights, capped at 10 or 2. The caps applied to 30 of 400 channels with three choices and 382 of 400 with four. Recalculation from the original weights reproduced all 800 saved thresholds. Each spatial neuron contributes at most one event at its first strict crossing. The R10 first-event archives preserve these Conv3 bins. They omit the full input waves, Conv1 and Conv2 activity and unthresholded potential traces. Earlier layer dimensions describe the architecture. We made no estimate of earlier layer firing rates from the weights.

## What changed during training?

The [training rule](../../../vision/multiwinner_learning.py) selected up to eight winners per presentation with inhibition radius one. A fixed assignment of channels to teaching categories determined which winners matched the image category. Each match received reward and each mismatch received punishment. The later selection of spatial sites for the Wang circuit used a separate grouping. A channel's teaching label therefore cannot be read as its final output category.

| Measure up to the selected checkpoint | Three choices | Four choices |
|---|---:|---:|
| Selected epoch | 2 | 3 |
| Presentations with updates / total | 1,793 / 1,794 | 3,588 / 3,588 |
| Rewarded / punished winners | 4,600 / 9,725 | 5,602 / 17,162 |
| Channels with a changed Conv3 kernel | 252 / 400 | 350 / 400 |
| Winner events in the 40 most frequent channels | 79.39% | 80.78% |
| Changed Conv3 weights out of 4,000,000 | 2,519,978 | 3,499,981 |
| Mean of w(1 − w), initial → selected | 0.000985 → 0.000329 | 0.002215 → 0.000702 |
| Total incoming weight mass, relative change | −49.19% | −53.30% |

Conv1 and Conv2 had zero changed weights within each task. Every channel with a recorded winner event had a changed kernel, and all remaining kernels were unchanged. A lower mean of w(1 − w) indicates that weights moved closer to their bounds of zero and one. Weight polarization alone cannot establish better recognition. The endpoint comparison also cannot recover the total movement over intermediate training steps.

### Where did the weight changes occur?

For each teaching group, we summed absolute weight differences between the two checkpoints, then divided by the sum for the whole layer. We also compared its signed mass change with its own initial mass.

| Task and teaching group | Initial layer mass | Share of winner events | Share of absolute change | Change in own mass |
|---|---:|---:|---:|---:|
| Three choices · horse | 75.20% | 44.38% | 96.38% | −66.91% |
| Four choices · pear | 81.79% | 78.25% | 97.88% | −66.47% |

All other teaching groups gained mass. After excluding the single channel with the largest summed absolute difference in each task, the two groups still accounted for 95.73% and 97.20% of the remaining absolute change. This descriptive check highlights an imbalance already present at initialization. It cannot identify the cause of later errors.

[Layer comparisons](files/learning_layers.csv) · [Teaching groups and concentration](files/learning_channels.csv)

## Which images contributed to selection?

The [training procedure](../../../vision/multiwinner_training.py) used 299 training views and 75 validation views per category. A subset of 50 clean training views per category supplied the probe features. The final evaluation used 36 views per category at five replacement levels. Exact source-view IDs had no overlap among training, validation and final evaluation. Grouping by category and object prefix before the first hyphen, **all 29 three-choice and 39 four-choice evaluation objects appeared in both training and validation**. Different views of familiar objects limit conclusions about performance on new objects.

An archived [ridge classifier](../../../vision/research_training.py) read out Conv3 event counts for checkpoint selection. The [ranking rule](../../../vision/balanced_retraining.py) averaged validation balanced accuracy over the five nonzero replacement levels, with the lowest mean category recall breaking ties. These averages were 48.09% and 53.67%. Including clean validation views gives the separate six-level metadata scores of 49.56% and 59.33%. In the four-choice diagnostic, pear recall averaged 13.87% across the five degraded levels. These validation values describe checkpoint selection. They cannot substitute for behavioral accuracy or establish the effect of training on the final circuit.

[Source coverage and checkpoint selection](files/learning_summary.csv) · [Stored validation results](files/learning_probe.csv)

## Verification

[learning.py](learning.py) checks the [archived identities](../A14_conv3/files/learned_updates.json), extraction manifests, source splits and frozen-layer digests. The local analysis compared the three reconstructed weight tensors directly against both original trained checkpoints. All matched exactly. The code also verifies that the saved class recalls reproduce the validation means. No classifier or network was trained during this analysis.

Run from this folder with NumPy installed. ASSETS contains the released update.npy and training.json for each task. START contains the authorized original starting checkpoint for each task. Both roots use subfolders named 3class and 4class. The extra comparison with the original selected network runs when its matching .net file is present in the task's START subfolder.

```sh
python -B learning.py --assets ASSETS --checkpoints START --out OUTPUT
```
