# Evaluating the fixed R10 results

The existing evidence supports a descriptive comparison of mean accuracy, cursor-departure time and confidence across five levels of image degradation. The next question is how far that agreement extends to individual images. Separate experiments would be needed to isolate the contributions of recurrence and visual learning.

The starting point is the two-choice animal versus non-animal task of [Roshan et al. (2024)](https://doi.org/10.1016/j.neunet.2024.106318). That study described 600 training and 600 test images in Section 2.1, fitted human means in Sections 2.4.1 and 3.1 and examined image-level confidence agreement in Figure 10. An image split alone leaves the question of overlap in object identity open. The current three- and four-category tasks require explicit reporting of both the image and object splits.

## 1. Compare participants and models on the same images

Within a category and degradation level, are the images that challenge a given participant also difficult for the model? Record A12 addresses this question with a leave-one-participant-out human reference.

1. Average model outcomes over ten repeats per image. Count an unresolved path as an accuracy error. For departure time, retain unique decisions only. For confidence, retain defined values on eligible C1 images. As a result, an image mean for departure time or confidence may use fewer than ten repeats.
2. For each outcome separately, keep images with values for the model and all 20 participants. Report the resulting image count for that outcome.
3. Subtract the mean of each category and degradation level separately for every participant and for the model. Calculate a Spearman correlation across images between each participant and the model. Average these correlations over the 20 participants.
4. For the human reference, correlate each participant's values with the average of the other 19 and then average those correlations.

### Within-condition image agreement

| Outcome | Three-choice images | Model and participant | Human reference | Four-choice images | Model and participant | Human reference |
|---|---:|---:|---:|---:|---:|---:|
| Choice accuracy | 525 | 0.036 | 0.206 | 648 | 0.228 | 0.286 |
| Cursor departure | 521 | 0.049 | 0.122 | 639 | 0.107 | 0.176 |
| Confidence | 405 | 0.018 | 0.252 | 516 | 0.124 | 0.324 |

The [image agreement summary](../../../research/r10_review/image_agreement_summary.csv) includes raw and condition-centered results, sample sizes and 95% intervals for the difference from the human reference. For centered estimates, the intervals include zero for departure time in both tasks and for four-choice accuracy. These per-participant comparisons answer a different question from correlating the human group mean with the model mean for each image (A10).

A complementary measure scores the full distribution of choices. Compare the Brier score for matched images with its expectation under image reassignment within the same category and degradation level (A25). After the DT3 timing screen, weighting each human response equally gave the following results. Smaller scores indicate closer agreement.

| Choices | Matched model | Expected under reassignment |
|---|---:|---:|
| 3 | 1.062 | 1.057 |
| 4 | 0.488 | 0.517 |

This comparison is descriptive. A significance test would require an explicit sampling or randomization procedure.

## 2. Evaluate the role of the decision circuit

### Sensory input at the Wang stopping time

An initial comparison used the cumulative share of sensory input for each category up to the moment Wang reached a decision. These shares formed a probability distribution. For Wang, the empirical distribution came from choice frequencies over ten repeats. Moving from input shares to Wang choices reduced condition-level accuracy error and increased the Brier score when images received equal weight (A04, A25).

| Choices | Input accuracy error (percentage points) | Wang accuracy error (percentage points) | Input Brier score | Wang Brier score |
|---|---:|---:|---:|---:|
| 3 | 5.35 | 5.12 | 0.889 | 1.062 |
| 4 | 9.89 | 3.61 | 0.433 | 0.489 |

The four-choice Brier value of 0.489 weights images equally. The 0.488 value above weights responses equally. Both input and output in the present comparison depend on when Wang stopped. This dependence limits conclusions about the need for the circuit.

### A decision model with its own stopping rule

The original proposal called for a nonrecurrent accumulator with the same time-varying category inputs. At each step, the accumulator adds evidence and checks whether the lead of the strongest option over the runner-up exceeds a threshold. On the first crossing, it records its own choice and time and derives confidence from the lead at that instant. It receives no future evidence or Wang stopping time. Use Poisson inputs at the same rates and with the same repeat count. Pair seeds where feasible for matched comparisons.

The subsequent [simple-accumulator analysis](../../../publication/wang_simple/README.md) is recorded in A17. Retain the original R10 outputs as the reference. When interpreting or extending this comparison, specify the following details.

- Document when each model can access evidence, the deadline, handling of unresolved decisions, conversion of time and scaling of confidence.
- Report the size of each search space and the data used for tuning. Unequal optimization opportunities limit the conclusion to these two implementations.
- For an independent prediction test, select visual groups and tune both models on the training split alone.
- Report errors in accuracy, departure time and confidence alongside the effect of degradation on time, the distribution of response times, AUROC2, Brier score and response coverage.

A separate experiment varying recurrence with other components held fixed would address the contribution of recurrent connections more directly (P03).

## 3. Isolate the final stage of visual learning

The [checkpoint record](../../../research/r10_review/learned_updates.json) identifies the starting and final weights for both tasks. The starting network was already trained. During the last stage, reward-modulated spike-timing-dependent plasticity (R-STDP) changed Conv3 weights. Balanced accuracy of the auxiliary classifier increased from 43.82% to 48.09% for three choices and from 44.67% to 53.67% for four. These measurements concern visual validation and epoch selection (A14, A26).

Three comparisons would support increasingly broad conclusions.

1. **Dependence of the fitted model on the final update.** Extract features before and after this stage while holding neuron groups, fixed thresholds and downstream parameters constant. The changed inputs require fresh circuit simulations with matched seeds. Existing Wang spikes provide a reference for the final network only.
2. **Effect of group selection.** Give both weight sets equal opportunities to select groups. Fixing the current groups can favor the final network because those groups were chosen using its responses.
3. **Effect of visual training as a whole.** Compare against repeated random initializations under identical selection rules. Comparing the two trained checkpoints addresses only the last learning stage (P02).

## 4. Define what the data can establish

**Feature selection.** Human choice frequencies for individual images informed four-choice screening directly and three-choice screening through inherited candidate groups. Final selection used human accuracy within category and degradation level. The three-choice search also evaluated early evidence. The [selection criteria](../../../research/r10_review/conv3_selection_losses.md) document the best of six four-choice starts and the requirement for positive input on every image.

**Behavioral evaluation.** Model selection and evaluation used the same cohort and stimuli. Ten simulations per image measure stochastic variability after fitting. Testing prediction for new participants and independently selected images requires a separate evaluation (P01).

**Visual evaluation.** The behavioral views were absent from the documented training and validation splits for the last visual learning stage. Training included other views of all 29 three-choice and all 39 four-choice evaluation objects. This design tests different views of familiar objects. Performance on unseen identities remains unknown.

**Differences between tasks.** Categories, visual checkpoints and decision parameters varied across tasks. Interpret each task separately. Isolating the effect of adding an alternative requires a design that controls those factors.

## 5. Reproduction and reporting checks

| Check | Evidence to preserve |
|---|---|
| Reproduce the release | Follow the [replay guide](../../../research/r10_review/REPRODUCIBILITY.md). Distinguish CPU replay of archived GPU outputs from fresh simulation and training. A full check with `--assets` should cover 110 batches, 12,600 paths and 48 arrays. Checksum verification alone cannot establish numerical replay. State which analyses require restricted data. |
| Document selection and measurement | Explain how human choices informed Conv3 screening. Distinguish cursor departure from the final click. Match four-choice labels by name because cow and car occur in opposite orders in the task and model. |
| Explain weighting | Historical time-offset calibration gave equal weight to participants. Final condition-level timing estimates pooled valid trials. Report which calculation produced each estimate. |
| Preserve qualifications | Retain all ten repeats. Disclose the three-choice coverage exception (395 of 418 versus the minimum of 398), the upper bound on accuracy error and the 70.51% concentration of decisions at the gate. Report the weaker discrimination of correct responses from errors by four-choice model confidence. |
| Separate evidence from hypotheses | Identify exploratory analyses separately from the fixed R10 results. The fitted means, image comparisons and timing distributions leave the independent effects of recurrent competition and final visual learning unresolved. |

The original evaluation plan used existing results. Proposed experiments are design recommendations. For completed comparisons, consult the corresponding records and [quantitative guide](analysis_writing.md).
