# Statistical audit of the three- and four-choice tasks

This audit reproduced the reported estimates for the same participants and images. Its main finding is that meeting a mean-error criterion does not guarantee that a model reproduces the change in departure time with image degradation. Paired values below refer to three and four choices, respectively.

## Sensitivity of the main findings

### Changes in cursor-departure time

From 68% to 92% replacement, mean departure time increased by 171.89 and 168.67 ms in humans and by 46.25 and 122.16 ms in Wang, with equal weight for categories. The difference in these increases, **human minus model**, was 125.64 ms for three choices. Resampling participants and model repeats while holding images and fits fixed gave a 95% percentile interval of 55.48 to 207.11 ms. The corresponding four-choice interval was −7.95 to 111.82 ms. In the three-choice model, 3,704 of 5,253 decisions occurred at the first eligible instant. Changes between the two endpoints of the degradation curve provide information beyond mean absolute error (MAE).

### How selective are the error criteria?

A constant prediction equal to the median human cell mean in each task yielded departure MAEs of 56.64 and 52.38 ms, below the respective margins of 156.62 and 104.54 ms. Leaving the target cell out of the median calculation increased the errors to 63.19 and 53.00 ms.

Another reference predicted each cell from the human mean for the other categories at the same degradation level. Its accuracy, departure and confidence MAEs were 7.49 percentage points (pp), 32.03 ms and 3.79 points with three choices, and 5.05 pp, 33.61 ms and 4.36 points with four. All six errors fell below their reference margins. This calculation uses human data and the degradation level, whereas the fitted model receives an image. It tests how well the numerical criteria discriminate among predictions. It provides neither a test of the mechanism nor independent validation.

### Sensitivity to the sampled objects

In 5,000 exploratory bootstrap draws, the audit resampled physical objects with replacement within each category in addition to resampling participants and simulation repeats. All views and degraded versions of each sampled object stayed together across the human and model data. The 95th percentiles of accuracy MAE increased from 8.54 and 5.65 pp to 12.80 and 8.59 pp. The corresponding percentiles for departure MAE were 109.16 and 84.83 ms. Both accuracy percentiles exceeded the original margins.

This analysis varied the composition of the same sets of 29 and 39 objects, with the models and margins fixed. It does not estimate performance on unseen objects or change the registered decision. Two of the 5,000 four-choice draws had an empty confidence cell and were omitted only for that outcome.

### Confidence discrimination and coverage

For three choices, the Spearman correlation between human and model image means after centering within category and degradation level was 0.019 with the C1 confidence mask and −0.002 without it. The human minus model difference in type-2 area under the receiver operating characteristic curve (AUROC2) shrank from 0.035 to 0.003. The corresponding four-choice differences were 0.153 and 0.126. Both analyses retained the departure-time screen.

In the four-choice task, only two of 20 cells contained both correct and incorrect responses for every participant and every model repeat. The original within-cell estimates averaged over the cells available to each unit. An alternative gave each cell equal weight and then weighted units with both outcomes equally within that cell. This gave four-choice AUROC2 of 0.795 for humans and 0.678 for the model. Model confidence coverage on C1 was lowest for four-choice cow images at 92% replacement, with 51 defined reports among 80 eligible paths.

## Decision rules and selection history

### Three-choice search

Recounting the archived search under the registered criterion yielded 2,455 eligible rules from 86,827 candidates. Of these, 65 improved the specified outcomes jointly. The audit used the technical eligibility flag recorded during the search. The winning score was 0.921772. Absolute thresholds of 0.1 and 0.35 Hz tied.

A nonnegative runner-up rate and a required lead greater than 2 Hz imply a winning rate above every absolute threshold up to 2 Hz. Collapsing this equivalence alone leaves at most 40 distinct rules among the 65. The identical results across thresholds from 0.05 to 0.2 Hz follow directly from the decision rule. To test the effect of the absolute threshold independently, a future sweep would need to include values above the required gap.

### Three-choice runs and the coverage exception

An earlier run with 142 memberships and a 600 ms recording window was first evaluated with a 2.4 Hz threshold, a 0.2 Hz gap, a 100 ms gate and a 10 ms dwell. Every repeat met the C1 coverage criterion. An exploratory application of the final rule to those same 5,400 seed–image pairs yielded only 397 valid confidence values out of 418 in repeats 3 and 7.

The final three-second run reused none of the 50 previous seeds. The input digest, memberships and shared circuit parameters matched across runs. In the final run, only repeat 10 fell short, with 395 valid confidence values against the original minimum of 398. The post hoc exception applied only to that repeat. All ten repeats remained in the estimates. The three evaluations do not represent three independent runs.

On 22 November 2026, the file modification time for the exploratory readout was 14:02 UTC. That metadata alone cannot establish an independent timestamp. The final decision rule was registered at 15:02 UTC, and the exception was accepted at 17:51 UTC.

### Four-choice development

The audit recomputed the development score for rule 17,581 from three repeats. Its largest normalized mean error was 0.587012. The development and evaluation seeds were disjoint. The audit did not repeat the full four-choice search.

The [four-choice selection procedure](../../../research/r10_review/conv3_selection_losses.md) minimized the mean squared error of the correct-category input share, used six starting points and required positive input on every image. For the timeout comparison, the policy described paired inference, but the analysis used independent resampling because the seeds differed. That choice is defensible for independent seeds. It does not establish noninferiority.

## Reproduction and scope

The audit used NumPy and SciPy to read screened behavioral records and stored decision arrays directly. The aggregate audit and history records retained input digests. Reproduction requires authorized access to the underlying records. No participant-level data are included here.

The audit reproduced the following quantities:

- All six MAEs and the corresponding human reference margins.
- The 540 means and standard errors underlying the plots and the four primary uncertainty intervals.
- The counts of cell comparisons below the significance threshold after Holm correction of Welch tests, two and one respectively.
- The departure-time widths and AUROC2 estimates.

The primary bootstrap kept images fixed and used 100,000 draws for three choices and 50,000 for four. This check addressed numerical plot data and did not assess the rendered figures.

The first 200 draws reproduced all six reference margins to within 10⁻¹². Extending the same sequence to 20,000 draws gave accuracy and timing margins of 8.07 pp and 147.68 ms in the three-choice task and 6.64 pp and 107.11 ms in the four-choice task. The primary comparison was unchanged. Six decimal places describe computational precision, not statistical stability. The additional calculations were exploratory. The resampling did not propagate uncertainty from selecting the model or screening rules.

## Independent reconstruction of timing and confidence calibration

### Timing offsets

The audit reconstructed calibration from the screened behavioral data and the historical one-repeat (R1) and three-repeat (R3) reference runs. In R1, 526 of 540 three-choice paths and 718 of 720 four-choice paths yielded unique decisions suitable for timing.

**Historical timing calibration gave equal weight to participants.** It first calculated the mean for each person in each cell and then averaged those means. This convention reproduced both offsets exactly, at 598.140516 and 404.844099 ms. Pooling trials under the later evaluation convention would have given 598.496834 and 404.228567 ms. The two human targets must therefore be distinguished when reconstructing the offsets.

### Confidence calibration

Using 1,234 and 1,670 eligible rate gaps from the three reference repeats, Powell optimization from the recorded starting point reproduced the coefficients and MAEs of 11.397032 and 5.490215 points after 171 and 123 function evaluations, respectively. Across four additional starting points, the smallest observed errors were 9.721 and 4.834 points. The three-choice slope approached zero and the four-choice intercept reached its lower bound of −12.

These results make the algorithm and initialization important for reproduction. The original solution carries no guarantee of global optimality. The sensitivity analysis used only the historical reference runs. It did not replace the final coefficients or demonstrate an improvement in R10.
