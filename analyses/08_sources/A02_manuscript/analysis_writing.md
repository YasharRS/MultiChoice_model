# Interpreting the multi-alternative decision results

How far does a model that reproduces mean accuracy and cursor-departure time also capture changes with image degradation and the distinction between correct responses and errors? The three-choice task highlights a gap between mean timing and its distribution. The four-choice task highlights a gap between the average decline in confidence and the ability of confidence to distinguish correct choices from errors.

Read the degradation curves (A01), departure-time distributions (A08), confidence discrimination (A09) and model comparison (A17) together. This guide uses the fixed R10 results and the analysis code at revision `0bcb76f`.

## 1. Agreement at the level of condition means

Each condition combines one category and one of five degradation levels. There were 15 conditions with three choices and 20 with four. The Wang model's mean absolute accuracy errors were 5.122 and 3.607 percentage points, respectively. Its mean absolute departure-time errors were 48.204 and 33.170 ms. All four point estimates met their reference margins. Confidence was a secondary outcome.

The margins reflect variability among human participants. For each outcome, the analysis took the 95th percentile of the mean absolute errors between two resampled human groups over 200 draws. Two qualifications matter for the three-choice result.

- In a supplementary check, the upper one-sided 95% bound for the accuracy error reached 8.539 percentage points, above the reference margin of 8.144.
- In repeat 10, confidence was defined for 395 of 418 eligible paths. The required minimum was 398. The decision to accept this exception came after observing the result. The analysis retained all ten repeats.

## 2. Change with degradation

For each outcome, subtract the mean at 68% pixel replacement from the mean at 92%, giving categories equal weight. This endpoint comparison complements the curves over all five levels. The difference column uses **human change minus Wang change**. Record A01 presents the reverse sign. The intervals below apply only to this difference.

| Choices | Outcome | Human change | Wang change | Accumulator change | Human minus Wang | Conditional 95% interval |
|---|---|---:|---:|---:|---:|---:|
| 3 | Accuracy (percentage points) | −26.63 | −25.65 | −26.76 | −0.98 | [−5.86, 4.61] |
| 3 | Departure (ms) | +171.89 | +46.25 | +36.85 | +125.64 | [55.48, 207.11] |
| 3 | Confidence (points) | −32.37 | −14.06 | −14.63 | −18.31 | [−23.73, −12.39] |
| 4 | Accuracy (percentage points) | −28.34 | −34.10 | −35.35 | +5.76 | [0.57, 10.40] |
| 4 | Departure (ms) | +168.67 | +122.16 | +86.64 | +46.52 | [−7.95, 111.82] |
| 4 | Confidence (points) | −19.12 | −17.44 | −4.36 | −1.68 | [−5.73, 2.40] |

This comparison is exploratory. The analysis computed differences before rounding and used independent resampling of participants and simulation repeats. It held the images, screening rules and fitted parameters fixed. The three-choice analysis used 100,000 resamples and the four-choice analysis used 50,000. These are pointwise percentile intervals without multiplicity adjustment. The intervals in A17 address a different question about differences between the two models' mean absolute errors.

### Timing

Mean three-choice departure times across conditions were 678.49 ms in humans and 678.15 ms in Wang. The 125.64 ms gap in the change with degradation shows what those similar means leave unresolved. A constant departure time fitted separately for each task also met the timing margins, with mean absolute errors of 56.64 and 52.38 ms for three and four choices.

The three-choice rule and fixed time offset place a lower bound on model departure time. The earliest possible departure is 114.7 − 50 + 598.14 = 662.84 ms. Human means were below this bound in 7 of 15 conditions. The model committed at the first permitted instant on 70.51% of unique decisions (A27). Among correct responses, the mean 10th-to-90th percentile span was 643.0 ms in humans and 13.6 ms in Wang. Changing a common offset leaves this span and the increase with degradation unchanged.

### Confidence

Four-choice confidence fell by 19.12 points in humans, 17.44 in Wang and 4.36 in the simple accumulator. The closeness of the first two changes motivates two further comparisons.

**Which images elicit higher confidence?** After subtracting the mean within each category and replacement level, the Spearman correlation between human and model image means was 0.019 across 415 three-choice images and 0.200 across 556 four-choice images. Removing the C1 confidence screen while retaining the timing screen gave −0.002 across 534 images and 0.249 across 710 images (A10, A16). The participant-level comparison in A12 uses a different set of common images.

**Does confidence distinguish correct responses from errors?** In the four-choice task, overall type 2 area under the ROC curve (AUROC2) was 0.832 in humans and 0.678 in Wang. Within category and replacement level, the corresponding estimates were 0.796 and 0.668. A condition contributed only when that participant or repeat had both correct and erroneous responses. Eligible conditions therefore varied across participants and repeats. Wang tracked the mean decline in confidence while assigning relatively high confidence to some errors.

## 3. What the comparison can explain

Human choice frequencies for individual images informed candidate screening in the visual network. The four-choice search used them directly. The three-choice search combined candidates ranked by category preference with groups inherited from an earlier search that used choice frequencies. Of 142 final three-choice memberships, 49 were available only through those inherited lists (A26). Final group selection used human accuracy within category and degradation level in both tasks. After selection, each image supplied the circuit's sensory input through the fixed visual network.

Both Wang and the simple accumulator reproduced mean accuracy and departure time within the specified margins. All six intervals for the differences between their errors included zero. The two models shared visual groups and differed in stopping rule, noise and calibration. The comparison therefore leaves the models' relative superiority, equivalence and the necessity of recurrent connections unresolved.

These results extend the two-choice framework of [Roshan et al. (2024)](https://doi.org/10.1016/j.neunet.2024.106318) to two multi-category tasks. In the fitted cohort, the three-choice Wang model captured much of the decline in accuracy and underestimated the accompanying departure delay. In four choices, the mean confidence trend matched more closely than the ability to identify errors. These observations identify separate targets for future evaluation.

## 4. Measures and reporting checks

1. **Specify the weights.** Human accuracy and departure time pool valid trials in each condition. Confidence gives each participant equal weight. The earlier time-offset calibration also weighted participants equally. With pooled timing trials, the three- and four-choice departure increases were 171.9 and 168.7 ms. The [within-participant contrasts](../../../research/r10_review/behavior_paired_tests.csv) gave 171.6 and 169.6 ms.
2. **Describe measurement uncertainty.** Pixel-level verification was possible for 540 of 10,800 three-choice trials. The remaining trials allowed a check of the category sequence. In the inspected task code, the three-choice color gradient and scoring sectors differ by 30 degrees. The version used during acquisition is uncertain. These observations do not justify changing the recorded scores or attributing weak image agreement to the angular discrepancy.
3. **Keep the scope of inference explicit.** Participants and images contributed to both selection and evaluation. Simulation repeats quantify stochastic variability after fitting. The participant groups may overlap across tasks. Categories, visual networks and decision rules also differ between tasks, which prevents attribution of the differences to the number of alternatives alone.
4. **Report both levels of agreement.** Pair the average timing fit with the response spread or degradation effect. Pair the mean confidence trend with error discrimination. Include access requirements for [the sensitivity analyses](../../../research/paper_checks/README.md), which depend on restricted behavioral records.

## 5. Which questions require a new experiment?

The existing results support a descriptive account of the fitted cohort. Additional claims require different tests.

- **Generalization (P01).** Hold out participants and object identities before neuron selection, parameter tuning and choice of screening rules. Keep all views and degradation variants of an object together. Splitting the existing data after developing the method provides internal validation.
- **The final R-STDP stage (P02).** Give the weights immediately before and after this stage equal opportunities for group selection and decision-model tuning. The starting weights already reflect earlier training.
- **Recurrence (P03).** Vary recurrent connectivity under matched input, noise, evidence access, stopping rule and tuning budget wherever possible. The current comparison evaluates two complete implementations.

## Numerical checks

The original review checked all 35 behavioral conditions against screened observations and fixed Wang outputs. It recomputed the 12 mean absolute errors for the two models from the per-condition results and matched all six intervals in the endpoint table to the recorded resampling results. The review used existing training and simulation outputs.

A small difference in four-choice human AUROC2 arose from CSV parsing. The default pandas reader yielded 0.831672 in the [confidence summary](../../../research/r10_review/confidence_AUROC2_summary.csv). Using `float_precision="round_trip"` yielded 0.831668. Both round to 0.832. Keep the parsing convention consistent when producing further tables.
