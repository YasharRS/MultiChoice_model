# Critical audit of the multi-alternative decision and confidence model

> This report describes the evidence available at the time of the audit. See the [analysis catalog](../../README.md) for the current status.

**The audit recommended major revision.** The evidence supports the claim that the model reproduces group means for the data used in development. Predicting how humans respond to each image and explaining the mechanism that determines decision time are separate claims. Each requires evidence beyond agreement in the means.

Here, *model* denotes the full sequence of transformations from visual input to behavioral report. *Circuit* denotes the recurrent Wang network. The additional checks held the original model and data fixed. All new comparisons and sensitivity analyses are **exploratory**. The registered criteria remain unchanged.

Earlier analyses had identified limits to generalization, an exception to the confidence coverage criterion, clustering of departure times and weak agreement in image-level confidence. This audit adds evidence on the use of image-specific human choices in visual screening, probabilistic choice errors, mathematical bounds on timing, changes across blocks and the effects of applying different decision rules to the same activity.

## 1. Priorities

| Priority | Finding | Recommended action and check |
|---|---|---|
| Very high | Human responses to individual images helped determine which visual units were eligible for selection. | Document every step that used human responses. Repeat screening within each training partition when testing generalization. |
| Very high | The model made large errors in the distribution of three-choice human responses to individual images. | Report a probability score and confusion matrices alongside accuracy. Specify the level at which prediction was evaluated. |
| Very high | The three-choice departure time has a hard lower bound. | Report the earliest possible departure and the slope across degradation levels alongside mean absolute error. Test nondecision time and the commitment rule separately in future models. |
| High | Participants shared stimulus orders, and performance changed across three blocks. | Report block effects and the number of distinct orders. A new counterbalanced design is needed to identify the cause. |
| High | Confidence coverage depends on degradation, and the results depend on the response eligibility rule. | Compare the fixed confidence subset with the full set before confidence screening. Include denominators. |
| High | Varying the sampled objects increases uncertainty in accuracy estimates. | Distinguish inference conditional on fixed images from sensitivity to the mix of objects. |
| Technical | Calibration history, four-choice selection and recovery instructions need clarification. | Apply the corrections in Section 9 separately and verify them in a clean environment. |

## 2. Reliability of the main estimates

The audit reread 126 response records and 42 presentation schedules covering 26,640 archived trials. Retaining 20 participants per task left 25,200 trials. Human means and standard errors were reproduced for all three outcomes across 35 category-by-degradation cells.

An independent decoder recovered commitment time, choice, omissions and confidence from 110 sets of spike trains. Choice, omission status and confidence validity agreed exactly for all 12,600 trajectories. The absolute tolerances for timing and confidence were `1e-7` ms and `1e-8` points, respectively. The largest timing discrepancy was below 5 × 10⁻¹³ ms.

[Trajectory checks](../../06_audits/A27_circuit/files/parity.csv) · [Behavioral audit](../../06_audits/A24_order/order.md) · [All 35 cells](files/cells.csv)

| Mean absolute error (MAE) | Three choices | Reference margin | Four choices | Reference margin |
|---|---:|---:|---:|---:|
| Accuracy (percentage points) | 5.122 | 8.144 | 3.607 | 6.138 |
| Cursor departure (ms) | 48.204 | 156.621 | 33.170 | 104.538 |
| Confidence (points out of 100) | 7.154 | 9.073 | 4.293 | 8.713 |

Accuracy and departure time were the primary outcomes. Confidence informed parameter selection and served as a secondary outcome in the final evaluation. Each cell contributed equally to MAE. Omissions counted as errors for accuracy. Timing required a unique decision. Confidence also required that the same option lead in the 50 ms confidence window and that the image belong to the C1 subset.

**The three-choice model fell short of one technical criterion.** Repeat 10 yielded 395 valid confidence reports from 418 eligible images, below the required minimum of 398. A post hoc exception retained all ten repeats. In each task, all 200 trials with input favoring one option yielded the correct response. With no sensory input, the model made three decisions in 200 three-choice trials and one in 200 four-choice trials. See the [independent controls](../../01_behavior/A06_r10/files/control_checks.csv).

## 3. Does the circuit explain human choices?

A model can reproduce the proportion of correct responses in each category and degradation level while making errors on different images from humans. To test agreement directly, the audit estimated the probability of each choice and of an omission from ten repeats per image. For each human response, it summed the squared differences between these probabilities and a vector with a one at the chosen option and zeros elsewhere. This **Brier score** ranges from zero to two, with lower values indicating better predictions. Images received equal weight. The score evaluates choice probabilities independently of the reported confidence rating.

| Predictor of the response distribution for each image | Three choices | Four choices |
|---|---:|---:|
| Full model, frequencies across ten repeats | 1.062 | 0.489 |
| Sensory input shares up to the model's decision time | 0.889 | 0.433 |
| Sensory input shares over the full model presentation | 0.817 | 0.321 |
| Equal probability for each option | 0.667 | 0.750 |
| Mean response of other participants to the same image | 0.558 | 0.255 |

**For three choices, the empirical model distribution had a higher Brier score than uniform probabilities.** This result concerns the distribution of human choices. It does not measure how often the model identified the correct category. Across images, the most frequent option accounted for an average of 94.6% of model responses and 60.8% of human responses. The model often converged on one choice when participants disagreed about the same image. With four choices, the corresponding shares were 94.9% and 84.7%, and the model outperformed uniform probabilities.

**Even an optimal reassignment could not close the three-choice gap.** One diagnostic allowed the model's options to be relabeled separately for each image after observing the human responses, while keeping the omission probability fixed. Enumerating all permutations for each image and checking the solution against descending ranks gave a minimum Brier score of 0.776. A second diagnostic also allowed entire model vectors to move between images, including images from different categories. Optimal one-to-one assignment lowered the minimum to 0.753, still above 0.667. The corresponding four-choice minima were 0.331 and 0.305.

Let `p` denote the model probabilities and `h` the relative frequencies of human responses. For one image the mean Brier score is `1 + ‖p‖² − 2(p·h)`. The inner product cannot exceed the largest human response share. Averaging this inequality over three-choice images gives a lower bound of 0.731. Thus, concentrated model probabilities impose a cost even under the most favorable alignment. This argument applies to the empirical ten-repeat vectors and the current grouping of human responses by image. Different image reassignments for different participants could change the human vectors themselves. The audit left the original data unchanged. See the [numerical bounds](../../06_audits/A25_brier/files/comparators.json).

Four additional checks assessed the robustness of these findings.

- Restricting the analysis to the 508 three-choice images with responses in all ten repeats gave a score of 1.046. An approximate correction for sampling variance from ten independent repeats gave an overall score of 1.056. Omissions and the limited number of repeats therefore offer only a partial explanation.
- Reconstructing the image links from the original response records and weighting each human trial equally gave scores of 1.062 and 0.488. Randomly reassigning model responses among images within the same category and degradation level would give expected scores of 1.057 and 0.517. The actual pairing showed no descriptive advantage in the three-choice task. This comparison provides no significance test. See the [trial-level check](../../06_audits/A25_brier/files/brier.csv).
- Full-window input shares often incorporate evidence arriving after the decision. To match access to evidence, the audit normalized cumulative input only up to the decision time of each trajectory, preserving the omission weight and using uniform probabilities for zero input mass. Timing in this comparison still depends on the circuit. The variance-corrected Brier differences, circuit minus input, were 0.169 and 0.053. With participants and models fixed, 10,000 draws resampling objects within category gave 95% percentile intervals of 0.149 to 0.190 and 0.032 to 0.075.
- Using the same stopping times, the input shares yielded accuracy MAEs of 5.35 and 9.89 percentage points. The circuit reduced these errors to 5.12 and 3.61. **The estimated contribution of the circuit depends on the outcome.** Group accuracy improved, especially in the four-choice task, while the model produced more concentrated image-level choices than humans. Input shares alone supply neither a decision time nor a confidence report.

Each task uses one common parameter set for all participants. The Brier analysis clarifies how far a claim about group means can extend. Generalization to individuals requires a model of individual differences and a separate evaluation. All input-based comparisons inherit the earlier visual selection procedure. See [A25 results and intervals](../../06_audits/A25_brier/files/comparators.json).

## 4. Human responses in the selection of visual evidence

The selection procedure used human accuracy by category and degradation level. The historical audit also identified an earlier stage that used the **distribution of human choices for each individual image**. A complete description of the methods should include both uses of human behavior.

For each neuron, the probability of firing by a given time was weighted by the share of responses to each option for each image. The largest advantage over the strongest competitor influenced the neuron's eligibility for the search. The audit reproduced 630,000 scores from human responses and visual events.

- For four choices, replacing the responses to each image with its cell average would have made 26 of the 798 final group memberships ineligible, even after preserving the exception for inherited members. The effect of rerunning the entire search remains unknown.
- For three choices, 49 of 142 memberships entered the candidate pool only through the inherited list. The number that would actually change after retraining is unknown.
- Once the groups were fixed, reconstructing circuit input required neither human responses nor the correct category for that trial. The dependence on human responses arose during **selection**. No training view identifier matched an evaluation view identifier. Other views of all 29 and 39 physical evaluation objects were present in training and validation.

The audit reproduced the weight changes, 800 channel thresholds, memberships, selection loss and input rates from the available records and stored first spikes. Reversing the order of the 30 time bins increased input-share error from 2.49 to 18.10 percentage points for three choices and from 0.07 to 34.60 for four. This test demonstrates that input conversion depends on temporal order. Establishing a causal effect of timing on behavioral outputs would also require simulating circuit activity with the modified inputs.

[Visual selection audit](../../06_audits/A26_selection/vision.md) · [Detailed results](../../06_audits/A26_selection/files/aggregates.json)

## 5. Bounds on timing and confidence from the model equations

In the three-choice task, the earliest eligible commitment is at 114.7 ms. The time origin is 50 ms, and the fixed offset is 598.141 ms. Even with arbitrarily strong evidence, the model cannot produce cursor departure before **662.84 ms**. Human departure was measured after masking and cursor reset. It combines decision and motor reporting time.

| Structural constraint | Three choices | Four choices |
|---|---:|---:|
| Lower bound on departure (ms) | 662.84 | 416.84 |
| Human departure times below the bound | 64.81% | 41.18% |
| Human cell means below the bound | 7 of 15 | 0 of 20 |
| Lowest possible defined confidence rating | 39.28 | 14.76 |
| Valid human ratings below that value | 18.96% | 3.88% |

For four choices, the timing bound uses only the gate and dwell requirement to determine the earliest commitment. The earliest observed model departure was 457.74 ms. The confidence bound follows from applying the sigmoid mapping to a one-spike lead in the 50 ms window. See the [numerical bounds](../../06_audits/A27_circuit/files/limits.json).

**Seven human three-choice timing means lie outside the model's attainable range, regardless of neural activity.** Averaging the positive part of the lower bound minus the human target over 15 cells gives an unavoidable MAE of at least 20.63 ms. This accounts for 42.8% of the current error, given the current rule and fixed offset.

Of 5,253 decisions, 3,704 occurred at the first eligible instant. From 68% to 92% degradation, mean human departure time increased by 171.9 ms, compared with 46.2 ms for the model. The difference in these increases was 125.6 ms, with a conditional 95% interval of 55.5 to 207.1 ms. For four choices, the difference was 46.5 ms and its interval included zero. See the [statistical audit](../../06_audits/A28_uncertainty/statistics.md).

### Varying one rule parameter at a time with activity fixed

| Three-choice rule | Accuracy MAE (percentage points) | Departure MAE (ms) | Confidence MAE (points) | Changed choice outcomes out of 5,400 | Maximum decisions in 20 no-input controls per repeat |
|---|---:|---:|---:|---:|---:|
| Reference | 5.12 | 48.20 | 7.15 | 0 | 1 |
| Threshold of 0.2 Hz | 5.12 | 48.20 | 7.15 | 0 | 1 |
| Threshold of 5 Hz | 5.28 | 50.24 | 8.67 | 459 | 0 |
| Margin of 1 Hz | 5.34 | 49.43 | 6.36 | 425 | 19 |
| Gate at 90 ms | 5.78 | 45.86 | 16.01 | 334 | 1 |
| Gate at 150 ms | 3.96 | 54.74 | 19.08 | 781 | 1 |

If the winning rate exceeds a nonnegative rival rate by more than 2 Hz, it automatically satisfies any absolute threshold at or below 2 Hz. This algebraic property explains the flat sensitivity curve from 0.05 to 0.2 Hz. At 5 Hz, timing changed on 1,889 trajectories. In the four-choice task, halving the threshold caused all 20 no-input controls in one repeat to yield decisions. The audit selected no replacement configuration. See [all conditions and their coverage](../../05_neural/A15_rivals/files/sensitivity.csv).

### Earlier and final commitment rules

Applying the earlier rule for the same 142 memberships to all 5,400 final trajectories separated the effect of rule changes from that of random seeds. Both rules use a 20 ms window. The earlier rule used a 2.4 Hz threshold, a 0.2 Hz margin, a 100 ms gate and a 10 ms dwell. The final values were 0.1 Hz, 2 Hz, 114.7 ms and zero, respectively.

| Measure on the same final three-choice activity | Earlier rule | Final rule |
|---|---:|---:|
| Accuracy MAE (percentage points) | 4.788 | 5.122 |
| Departure MAE (ms) | 47.171 | 48.204 |
| Confidence MAE (points out of 100) | 8.061 | 7.154 |
| Minimum valid confidence count in any repeat, out of 418 | 405 | 395 |
| Decisions at the first eligible instant | 39.20% | 70.51% |

Choice or omission status changed on 267 trajectories. The final rule lowered confidence MAE by about 0.91 points, increased accuracy and timing errors, and reduced confidence coverage. The earlier rule met the minimum confidence count in every repeat. This post hoc comparison changed several parameters simultaneously. Any new selection should specify the priority of outcomes and the rejection criterion before an independent run.

## 6. Human behavior across the session and confidence

**Some participants shared stimulus orders.** Among 20 participants per task, there were only ten distinct complete three-choice orders and 12 four-choice orders. In the four-choice task, all 23 pairs with a shared order also had identical mask arrays in all three blocks. The sequences of responses and times were distinct for all 20 participants. The audit found no evidence of duplicated participant responses. The available task code cannot establish why orders recurred.

Within participants and with equal weight for category-by-degradation cells, accuracy rose from block 1 to block 3 by 8.03 and 4.41 percentage points for three and four choices, respectively. Departure times fell by 116 and 161 ms. Accuracy increased for 17 and 18 participants. Differences between the images in each block, earlier exposure to other views of an object, practice and changes in strategy could all contribute. The current model does not simulate how individuals change over a session. See the [within-participant contrasts](../../06_audits/A24_order/files/order_contrasts.csv).

**Two uncertainties affect interpretation of the three-choice task.** Pixel matching was possible for 540 trials. For the other 10,260, the matching relied on worksheet order and category sequence, leaving some uncertainty about permutations within categories. The reference code also has an effective 30° offset between the color display and the criterion for recording the confidence angle. The exact code used during data collection is unknown. Representations of the confidence ring should therefore be labeled schematic. The available evidence does not justify adjusting the recorded scores on the assumption that this code ran.

For four choices, 18 of 12,960 timestamped trials deviated from a timing target by more than half a frame at one or more stages under the audit criterion. Limiting the analysis to timestamps within tolerance preserved the main conclusions for the means. See [A24 on human responses and task implementation](../../06_audits/A24_order/order.md).

**The C1 screen changes which responses contribute to the comparison.** It excludes the 22.5% of images with the highest between-participant variance in confidence. In the four-choice task, 140 of 144 images remained at 68% degradation and only 57 of 144 at 92%. At the hardest level, the screen retained 29.2% of reports for incorrect responses and 45.0% for correct responses. For four-choice cow images at this level, the model produced valid confidence on only 51 of 80 C1 trajectories. See [coverage by level](../../06_audits/A24_order/files/eligibility.csv).

| Discrimination of correct and incorrect responses by confidence (AUROC2) | Human, three choices | Model, three choices | Human, four choices | Model, four choices |
|---|---:|---:|---:|---:|
| With C1 | 0.674 | 0.638 | 0.832 | 0.678 |
| With timing screen, without C1 | 0.664 | 0.661 | 0.820 | 0.695 |
| Within category and degradation level, with C1 | 0.629 | 0.621 | 0.796 | 0.668 |

For three choices, the AUROC2 gap depends on screening. Subtracting each cell mean reduced the image-level rank correlation for confidence from 0.180 to 0.019. For four choices, the correlation fell from 0.328 to 0.200, and the discrimination gap persisted without C1. Choice performance also affects AUROC2, which limits its interpretation as a measure of metacognitive efficiency. See the [sensitivity analysis](../../02_timing/A08_departure/files/metrics.json) and [Fleming and Lau (2014)](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2014.00443/full).

## 7. How selective are the success criteria?

The audit reproduced all six original reference margins, four one-sided upper bounds and the counts of significant differences after Holm correction. Increasing the number of resamples used for the reference margins from 200 to 20,000 left the conclusions for the means unchanged. The formal rule uses point estimates. For three choices, the one-sided 95% upper bound on accuracy MAE was 8.539 percentage points, above the reference margin of 8.144. Even a constant departure time equal to the median human cell mean met both timing margins, with errors of 56.64 and 52.38 ms.

An exploratory comparison predicted each cell from the human mean of the other categories at the same degradation level. Accuracy, departure and confidence MAEs were 7.49 percentage points, 32.03 ms and 3.79 points for three choices and 5.05 percentage points, 33.61 ms and 4.36 points for four. All six errors fell within the margins. This comparison uses human data and the known degradation level. Its purpose is to assess how selective the criteria are. The input-based comparison in Section 3 is more informative about the contribution of the circuit.

| Resampling design | Three-choice accuracy error (percentage points) | Four-choice accuracy error (percentage points) |
|---|---:|---:|
| Original design with fixed objects and resampled participants and repeats | 8.54 | 5.65 |
| Exploratory design also resampling objects within category | 12.80 | 8.59 |
| Original reference margin for MAE | 8.14 | 6.14 |

The first two rows give the 95th percentile of accuracy MAE. In the new analysis, all views and degradation levels of an object stayed together. The audit varied the object mix while keeping the model fixed. Responses to these same images had already informed model selection. Taking absolute values after resampling can itself raise the estimated error. The analysis therefore measures sensitivity to object composition. It cannot formally reject the model or estimate performance on novel objects. A generalization test must repeat the entire selection procedure within each training partition. See the [5,000 new resamples](../../06_audits/A28_uncertainty/statistics.md) and [Cawley and Talbot (2010)](https://jmlr.org/papers/v11/cawley10a.html).

### History of model selection

- **Three-choice circuit.** The circuit specification and gain of 7.27 matched candidate `bo3_p006` in the staged search. The three stages evaluated 16, six and three configurations on 75, 180 and 540 images, respectively. Among the six candidates shared by the first two stages, nine of 13 untied pairs reversed order. The rank correlation was −0.368. Between the second and third stages, one of three pairs reversed order. The highest-ranked shared candidate changed at each transition. These results support the earlier warning about ranking stability and apply only to candidates that advanced. With the earlier visual groups, the same circuit yielded an accuracy MAE of 20.03 percentage points in three fresh repeats. Changes to the groups and commitment rule make it difficult to attribute the final improvement to the circuit alone.
- **Four-choice circuit.** A pilot evaluated 12 configurations on 80 images in two repeats. With threshold search, `gain4` had the lowest normalized error across the two outcomes among eligible candidates. Searching over readout rules on the same activity put `inhibition_high` first. The gain remained at 4 and the inhibitory coefficient rose by 6%. This configuration supplied the exact final circuit parameters. The choice of inhibition depended on the family of readout rules. The selection history alone cannot establish a physiological advantage for stronger inhibition.
- **Selection of groups and circuits.** For three choices, the circuit came from an earlier search with different visual groups. The newer selection objective gives weight to early availability and erroneous leads for horse images. For four choices, the objective was squared error in full-window input shares across 20 cells, with positive input required for every image and six starting points compared. Both procedures warrant explicit documentation. The two tasks differ simultaneously in images, visual weights, selection objectives and circuit parameters. See [A26](../../06_audits/A26_selection/vision.md).
- **Selection of the commitment rule.** Of 86,827 recorded three-choice rules, 2,455 were eligible and 65 met the required improvements. Collapsing algebraic equivalences between the threshold and margin leaves at most 40 distinct rules among those 65. Thresholds of 0.1 and 0.35 Hz yielded identical scores. The winning four-choice rule was selected on three earlier repeats and then applied to ten fresh repeats.
- **Earlier shortfalls in coverage.** Before the final run, applying the final rule to 5,400 earlier trajectories yielded 397 valid confidence values in each of two repeats. That analysis reused existing data. The final ten repeats shared no seeds with that earlier run. The shortfall of 395 valid reports occurred once in the final set. Any statement about a single occurrence should specify that set.
- **Timing offsets.** Equally weighting participants in the historical calibration reproduced the fixed offsets of 598.141 and 404.844 ms. Pooling trials as in the final evaluation gave 598.497 and 404.229 ms. The numerical differences are small, but the historical and final targets should be documented separately.
- **Confidence mapping.** Starting Powell optimization at the historical initial values reproduced the coefficients exactly. In diagnostic runs on the same earlier data, alternative starts reduced the errors from 11.397 to 9.721 and from 5.490 to 4.834. A near-zero slope for three choices suppressed confidence discrimination despite the lower mean error. Mean error alone is insufficient for selecting a mechanism.

## 8. Theoretical basis, equations and scientific contribution

**Vision.** Hierarchical spiking networks, spike-timing-dependent plasticity and reward modulation have precedents in [Kheradpisheh et al.](https://www.sciencedirect.com/science/article/pii/S0893608017302903) and [Mozafari et al.](https://pubmed.ncbi.nlm.nih.gov/29993898/). A decline in the average of `w(1 − w)` indicates that weights have moved closer to zero or one. This statistic alone cannot establish representation quality or generalization. The four-choice pretraining history is incomplete. The role of channel selection and the uncertainty about generalization to new objects warrant explicit treatment.

**Circuit.** Slow excitatory feedback and shared inhibition provide a plausible account of evidence accumulation and competition. [Wang (2002)](https://pubmed.ncbi.nlm.nih.gov/12467598/) and [Furman and Wang (2008)](https://www.cns.nyu.edu/wanglab/publications/pdf/furman.neuron2008.pdf) developed this family of models. Here, each neuron has its own nonlinear NMDA gate. Population sums are used only to aggregate inputs with homogeneous weights. Both network sizes satisfy the weight normalization condition. In the four-choice circuit, NMDA amplitude compensation reduces the area under the single-spike response from 73.827 to 64.272 ms. This adjustment does not fix the total charge in the recurrent network. The historical record does not explain the precise choice of 115 ms.

**Independent circuit test.** An independent Euler integrator implemented the documented equations for comparison with the Brian2 implementation. For each task, two independent replicas ran at full size, with 3,000 or 4,000 neurons, identical synthetic inputs across implementations and a short 60 ms window. The times and neuron identifiers of all 4,486 spikes agreed exactly. Across 26,400 voltage samples, the maximum difference was below 1.3 × 10⁻¹³ mV. Under these conditions, the test verified the CPU implementation of delays, dynamics, reset, refractory periods and counters. See [A27 circuit checks](../../06_audits/A27_circuit/files/circuit.json).

**Noise.** The [Brian2 PoissonGroup implementation](https://brian2.readthedocs.io/en/stable/_modules/brian2/input/poissongroup.html) determines whether an event occurs at each step by comparing a random number with the firing rate multiplied by the time step. At 2,400 Hz with a 0.1 ms step, the event probability is 0.24. At constant rate, this source has count variance equal to 0.76 times its mean. A continuous Poisson process has count variance equal to its mean. The size of this difference cannot be extrapolated to circuit output variability. A follow-up test should halve the time step while preserving physical units and delays, and compare the result with an input process allowing multiple events per step.

**Confidence and scientific contribution.** Combining a temporal representation with an attractor circuit for object recognition has a precedent in [Roshan et al. (2024)](https://pubmed.ncbi.nlm.nih.gov/38643618/). The difference in activity between two populations in [Wei and Wang (2015)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4507954/) and the gap between the two highest probabilities in [Li and Ma (2020)](https://www.nature.com/articles/s41467-020-15581-6) motivate a comparison with the strongest rival. A firing-rate gap has no automatic interpretation as a posterior probability gap.

The defensible contribution is the link between image-derived evidence and competition among three or four alternatives, evaluated jointly against three behavioral outcomes under explicit constraints. A claim that the mechanism is unique requires comparisons with entropy, evidence for the winner and a time-based model, together with model recovery on simulated data. This targeted literature review cannot establish historical priority. See the [guide to model comparison and recovery](https://elifesciences.org/articles/49547).

## 9. Code, figures and reproducibility

- **Weight recovery.** After reconstructing weights, use the extraction manifest generated alongside those weights. Parameter identifiers agree across reconstructions, while byte-level hashes and metadata can change. The extraction instructions should make this dependency explicit.
- **Training.** The training entry point prints the run status. When the budget expires and the data split matches, a partial run may return exit code zero. Tests should explicitly verify completion and the existence of the selected weights. Both historical runs examined here were complete.
- **Future task implementation.** The fixation method is recorded separately from the button-rule identifier. Aggregation should detect blocks with inconsistent mouse and EyeLink fixation protocols. A test with synthetic records should verify rejection of mismatched blocks. This issue concerns the proposed future task.
- **Version tracking.** Retain the historical model revision `c207243` alongside the reproducible revision `657f245` and the `r10-gpu-20261220` archive. Distinguish inputs that require controlled access from public materials.
- **Figures.** All 28 figures matched their recorded hashes, dimensions, embedded fonts and PDF placements. All 320 percentages in confusion matrices S5 and S6 were reproduced within the rounding tolerance of 0.05 percentage points. For the 16 examples in S12, the audit checked reference image identifiers and hashes, choice counts and mean confidence. Selected examples cannot establish prevalence. Structural checks did not reconstruct every supplementary curve from the original data. See the [figure inventory](files/figures.csv).
- **Test coverage.** The initial review passed 154 selected tests and four offline task tests. A 44-page rendering was reproduced identically. A separate integration review recorded 91 unresolved historical cases. Missing files accounted for 76. The other 15 comprised seven value errors, five assertion failures, two cases of premature iterator exhaustion and one type error. Some comparisons against earlier code versions failed. To distinguish computational changes from differences in line endings, retain the byte-level comparison, compare text versions and check outputs on a common input. This audit did not rerun that entire suite.

## 10. Scope of the conclusions and the next experiment

**Scientific conclusion.** With visual groups and settings informed by human behavior, the model reproduced mean accuracy and cursor departure time within the prespecified margins for this dataset. Fresh repeats assessed the stability of that fit under stochastic variation. For three choices, the commitment rule excluded part of the human timing range, and image-level choice distributions showed limited agreement. For four choices, a gap persisted in how well confidence distinguished correct from incorrect responses. The evidence cannot establish generalization to new individuals or objects or identify a unique mechanism.

**Proposed experiment.** Group each physical object with all its views and degradation levels. Hold out participants and objects separately, and report the four combinations of familiar or new participants and familiar or new objects. Conduct every step that uses behavior within the training partition, including candidate screening, the derivation of inherited groups, masking, calibration and decision-rule selection. If participant overlap between tasks is unknown, avoid assuming that the tasks are independent.

In each condition, compare the full model with a simple accumulator given the same temporal access to evidence, a motor model with variable nondecision time and several confidence rules. Specify the following outcomes before evaluation.

- Mean errors and Brier scores
- Effects of degradation and departure-time percentiles
- Omission rates, confidence coverage and AUROC2

If results from the current data inform the evaluation design, repartitioning these records provides internal validation only. Prospective confirmation requires data that played no role in selecting the method.

**Limits of the audit.** The audit did not repeat full training and optimization searches, re-extract all spikes from the original JPEG images, rerun CUDA simulations from scratch, inspect the acquisition hardware or test new participants. Incomplete data or provenance limit the conclusions that can be drawn at the affected stages. The audit left participant data, reference code and reference results unchanged.
