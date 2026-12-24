# Independent audit of visual learning and sensory input

This report records the checks performed for A26 on the frozen three- and four-choice models.

**Main finding.** Human choices for individual images influenced the initial screening of Conv3 candidates before the fit to condition means. This distinction matters especially for the four-choice task. The numerical reconstruction from stored first events to the sensory rates supplied to the circuit found no material discrepancies.

## How human choices influenced candidate selection

The audit reconstructed the fraction of respondents who chose each option for each image from 10,785 and 14,324 eligible responses. The fractions matched the historical array. For each candidate neuron and each of 30 time bins, the audit calculated a weighted mean of the indicator that the neuron had already fired. The weight for an image was the human choice fraction for the option under consideration. The score for that option was the maximum, over time, of its advantage over the strongest rival. Eligibility required variation in activity across images and a score above 10⁻¹². Previous members of the same option's group also qualified.

All 630,000 scores were reproduced to within 5 × 10⁻¹⁵. The four-choice eligibility lists matched the archived lists exactly. Of 798 final memberships, 787 had a positive score and 11 qualified through the previous-membership exception.

**Three-choice search.** The final search used true image labels to identify up to 192 positively selective candidates for each category at each of nine cutoffs. It then added the previous group for that category. Those inherited groups matched the output of an earlier search that had used human choices for screening. Of 142 final memberships, 49 entered the candidate set only through the inherited lists. These included 14 for cow, 18 for dog and 17 for horse. This count identifies the route of eligibility. Determining which final memberships would change without human screening would require repeating the entire selection procedure.

**Four-choice sensitivity.** Within each category and degradation cell, the audit replaced the choice vector of each image with the unweighted mean vector for that cell. Of the final memberships, 35 lost their positive scores. After retaining the previous-membership exception, 26 were no longer eligible, comprising four for car, six for cow, four for cup and 12 for pear. This exploratory check assessed eligibility only.

**Interpretation.** Distinguish screening based on individual images from fitting human accuracy in each condition. Once the groups were fixed, the sensory input could be reconstructed without human responses, true labels or the nominal degradation level. A generalization test would need to restrict screening, construction of inherited groups and fitting to the training data.

## Numerical checks

| Measure | Three choices | Four choices |
|---|---:|---:|
| Training / validation / behavioral evaluation views | 897 / 225 / 108 | 1,196 / 300 / 144 |
| Evaluation views shared with training or validation | 0 | 0 |
| Objects shared between training and validation | 30 of 30 | 40 of 40 |
| Evaluation objects represented by other views in both sets | 29 of 29 | 39 of 39 |
| Selected epoch and balanced validation accuracy across five degradation levels | 2 and 48.089% | 3 and 53.667% |
| Conv3 convergence index before and after final learning | 0.0009846 and 0.0003294 | 0.0022149 and 0.0007017 |
| Memberships / distinct neurons | 142 / 141 | 798 / 770 |
| Mean absolute error in correct-category input share (percentage points) | 2.493 | 0.068 |
| Same error with the 30 bins reversed | 18.102 | 34.600 |
| Rate values compared across all ten repeats | 486,000 | 864,000 |

Object identity came from the portion of the view identifier before its first hyphen. The final split separated views. Earlier pretraining records, especially for four choices, are insufficient to establish whether the same separation held throughout training. In the final phase, only the Conv3 weights and the duplicate entry for those weights in the plasticity module changed. Half the sum of each channel's initial incoming weights, capped at 10 or 2 according to task, reproduced all 800 thresholds exactly. Applying the released updates recovered the final weights exactly.

**Selection and timing.** For 1,260 images, the audit reduced first events at 90,000 spatial sites to channel counts and verified every row digest. It reconstructed all 132 accepted changes and their losses in the three-choice search. The final loss was 1.295291, of which 0.034630 came from the horse penalty. For four choices, the mean squared error was 4.760205 × 10⁻⁶, the lowest of the six recorded starts, at index 3. Reversing the bins while preserving each group's event count showed that the integrated share depended on temporal order. The check did not evaluate the resulting circuit decisions.

**Input rates.** On the 0.1 ms simulation clock, each bin spanned 166 or 167 steps. A delay of 167 steps prevented access to future events. The calculation multiplied the Softmax share of the cumulative group counts by the number of new events, the conversion factor and the gain, then divided by bin duration in seconds. The three-choice conversion factor came from the earlier groups. Across 110 batches and 12,600 paths, the maximum difference from the stored rates was below 1.7 × 10⁻²⁴ Hz. Expanding the stored rates across all 30,000 steps, including silence, controls and padding, verified the digests of all 110 schedules.

## Reproducibility and limits

The independent CPU audit started with archived first events and imported no project computation modules. Full reproduction requires authorized access to the weights, screened behavioral data, archived searches and R10 batches. The audit did not repeat training, extract events again from JPEG images, replay every search trajectory or run a new GPU simulation. Agreement between stored arrays and schedules alone cannot establish how a remote server or GPU executed them.

### Evidence for the reconstruction

- The audit checked learned weights and data splits, reconstructed screening and losses, then rebuilt the sensory rates and compared them with the archived schedules. A26 records the aggregate evidence.
- The historical search combined behavior-based eligibility with prior memberships. The final search records distinguish [the two selection losses](../../../research/r10_review/conv3_selection_losses.md) and document [changes to the three-choice groups](../../../research/r10_review/conv3_group_sizes.md).
- The implementation specifies the [learning rule](../../../vision/multiwinner_learning.py#L15), [threshold calculation](../../../vision/homeostatic_controls.py#L72) and [validation criterion](../../../vision/balanced_retraining.py#L67).
- The public code covers [final selection verification](../../../publication/r10/selection/verify.py#L22), [rate conversion](../../../publication/r10/runtime/native_source/unit_causal_generator.py#L10) and [schedule verification](../../../publication/r10/runtime/native_source/decision/inputs.py#L38).

## Training provenance and stopping criteria

A follow-up checked the original version 1 reports and 12 source files per run against the archived training environment. The learning functions and SpykeTorch code matched the archived versions. The only observed change in the inspected comparison extended the task eligibility condition in the three-choice training loop to both tasks.

- **Presentation order.** The [ordering procedure](../../../vision/training.py#L50) used seed 0 and the epoch number to set the order within each category and then the order of categories. The [training loop](../../../vision/multiwinner_training.py#L139) consumed samples in that order even when preparation ran in parallel. The three degradation schedules used 42 plus the epoch number as the training seed and 42 for validation. The reports confirmed 299 presentations per category per epoch. The exact sequence of individual presentations was not independently logged.
- **Reward-modulated plasticity.** The [multiple-winner rule](../../../vision/multiwinner_learning.py#L15) and SpykeTorch used up to eight winners and an inhibition radius of one. The reward rates were (+0.0004, −0.0003) and the punishment rates were (−0.0004, +0.00005). Comparing sums of cumulative spike waves determined whether the presynaptic spike preceded or coincided with the postsynaptic spike. Weights stayed between zero and one, with the stabilizer disabled. Both multipliers started at one. At the selected and final epochs, the reward multiplier equaled 0.05 plus the fraction of incorrect winners and the punishment multiplier equaled 0.05 plus the fraction of correct winners.
- **Checkpoint selection.** The [validation procedure](../../../vision/research_training.py#L96) used a ridge classifier with penalty 10 and no intercept. The [ranking rule](../../../vision/balanced_retraining.py#L67) maximized mean balanced accuracy across the five nonzero replacement levels. Ties favored the larger minimum class recall averaged across levels. Reconstructing all epoch rankings confirmed selection of epochs 2 and 3 and stopping at epochs 7 and 8, respectively, after five epochs without improvement. The cap was 12 epochs. Despite mean balanced accuracy of 53.67%, four-choice validation recall for pear was only 13.87%. These values describe the auxiliary classifier.
- **Reproduction risk.** The [training entry point](../../../publication/r10/train.py#L35) checks the split after training. The [main loop](../../../vision/multiwinner_training.py#L195) records budget exhaustion as `partial_budget`. When the split matches, the program can print that incomplete status and still exit successfully. Both historical runs reported `complete`. A fresh run should verify completion and the presence of the selected checkpoint. The [loader](../../../vision/checkpoints.py#L27) requires the original weights and, for three choices, a completion marker that was missing from the checkpoint copy examined in the audit. This inspection did not rerun training.
