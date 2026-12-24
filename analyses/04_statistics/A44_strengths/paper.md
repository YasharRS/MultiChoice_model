# Choice distributions and decision timing under shared sensory input

*Draft text for the R10 manuscript. The figures refer to the [A44 report](files/strengths.pdf). This analysis follows the [original comparison of condition means](../../05_neural/A17_accumulator/wang_comparison.md).*

## Methods

We compared the fitted Wang network with a nonrecurrent accumulator that received the same category-specific Conv3 input rates. The systems sampled their own sensory spikes and had separately fitted decision rules. We analyzed 10,785 three-choice and 14,324 four-choice human trials after screening, with 20 participants per task. Each model had ten evaluation repeats for each of 540 and 720 images, respectively. Three or four categories crossed with five levels of foreground replacement yielded 35 conditions.

We selected three outcomes for follow-up after inspecting descriptive results. For each image, we estimated a distribution over named choices and a timeout from the ten repeats of each model. We averaged multiclass Brier loss against the observed responses within image and then across images. We measured slowing as the increase in mean cursor-departure time from 68% to 92% replacement, weighting categories equally. The model counterpart was the mapped time of a resolved decision. We measured spread as the 90th minus 10th percentile of correct departure times within each person or model repeat, then averaged across units.

For choice we subtracted Wang loss from accumulator loss. For each timing measure we subtracted Wang's absolute deviation from the human value from the corresponding accumulator deviation. Positive differences therefore favored Wang. In 50,000 bootstrap draws per task, we sampled whole participants and objects with replacement, sharing these samples between models. Object sampling was stratified by category and kept views and degradation levels together. We independently resampled whole repeats for each model. We used two-sided percentile intervals with a Bonferroni correction across three outcomes and two tasks (99.17% per contrast).

In supplementary analyses we held images and fitted predictions fixed. Within each task, we compared Brier scores using a two-sided paired t test over participants and tested the model × replacement interaction using repeated-measures ANOVA with a Greenhouse–Geisser correction. We applied Holm adjustment to the two paired tests and two interactions together and separately to all ten paired comparisons at individual levels. We interpreted a follow-up only when both the adjusted interaction and adjusted paired comparison met the .05 criterion.

## Results

### Choice probabilities and response variability

Two of the six comparisons favored Wang after adjustment (Fig. 1). Three-choice Brier loss was 1.0619 for Wang and 1.1213 for the accumulator, a reduction of 0.0594 (adjusted interval 0.0217 to 0.0875). Both scores exceeded the 0.6667 loss of a uniform distribution over the named options. A decomposition of the difference attributed 0.0496 to the lower concentration of Wang's predictions and 0.0098 to greater probability assigned to the observed human responses. Removing the schedule with conflicting image metadata left a reduction of 0.0600.

In four choices, the central 80% of correct departure times spanned 403.91 ms in people, 143.93 ms in Wang and 88.07 ms in the accumulator. Wang reduced the absolute error in this width by 55.86 ms (adjusted interval 6.63 to 74.00). The four-choice difference in slowing error favored Wang by 35.52 ms, with an adjusted interval from −26.41 to 72.75 ms. Uncertainty also covered zero for four-choice Brier loss and for both three-choice timing contrasts.

### The relative fit changed with degradation

With the same images and predictions, each participant's mean Brier loss was lower for Wang in both tasks (Fig. 2). Paired differences were 0.0595 in three choices, t(19) = 11.40, Cohen's d<sub>z</sub> = 2.55, and 0.0193 in four choices, t(19) = 8.96, d<sub>z</sub> = 2.00. Both Holm-adjusted p values were below .001. The model × replacement interaction was present in three choices, F(3.13, 59.56) = 8.63, partial η² = .312, and four choices, F(2.95, 55.97) = 92.49, partial η² = .830, both adjusted p < .001.

Adjusted follow-ups favored Wang at all five three-choice levels and at 86% and 92% replacement in four choices. At 92%, the observed image-weighted differences favored Wang in all seven task-specific categories (Fig. 3). Four-choice agreement was sensitive to coverage. On the 673 images for which both models responded on all repeats, the Brier difference changed from +0.0195 in the full sample to −0.0088.

### Population competition and time to commitment

An exploratory analysis compared repeats of the same image with the same eventual choice and different decision times (Fig. 4). Across 29,735 eligible four-choice pairs on 706 images, the faster repeat showed greater evidence for the eventual winner relative to its strongest rival with a concordance score of 53.56% at sensory onset and 60.18% after 35 ms. Ties contributed half credit. The increase was 6.62 percentage points (pointwise 95% interval 4.21 to 8.92) when objects and repeats varied together. The corresponding three-choice interval included zero.

## Discussion

Evaluating only condition means obscured two differences between the fitted systems. In three choices, the recurrent network placed less probability on a single outcome across repeats. This reduced the penalty for concentrated predictions on images where human choices varied. In four choices, the network captured more of the observed spread in movement onset. Its distribution remained much narrower than the human distribution. A constant timing offset cannot alter that spread.

The participant and joint analyses address different sources of uncertainty. The four-choice Brier advantage was consistent across participants viewing the recorded images, but its interval included zero when the composition of objects and model repeats also varied. The dependence on response coverage further limits a general claim of better choice prediction.

Early competition in the four-choice circuit covaried with the order of decision times. The comparison used eventual choices to define pairs and did not manipulate neural activity. In a separate object-held-out prediction analysis, none of the six estimates for the added contribution of early Wang activity excluded zero after accounting for uncertainty by refitting (Fig. 6). The findings support a specific description of how the fitted network behaves under degraded input. They leave the causal contribution of recurrence and the correspondence to human neural activity unresolved.

The models differed in decision rules, calibration and selection history. Human data informed upstream selection. The original three-choice confidence coverage requirement remained unmet. Follow-up comparisons on this sample cannot substitute for evaluation on independent participants and objects.

[Quantitative results](README.md) · [Statistical definitions](methods.md) · [All evidence](analysis.md)
