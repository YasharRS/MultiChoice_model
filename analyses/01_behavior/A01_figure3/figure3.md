# Figure 3 | How does image degradation affect human and model behavior?

**In the three-choice task, the Wang model reproduced the human decline in accuracy closely but underestimated both the delay in cursor departure and the decline in confidence.** In the four-choice task, confidence declined by similar amounts in humans and the model, while model accuracy fell more sharply. The tasks used different category sets and model parameters, so we interpret each task separately.

[Figure 3 at 173.8 × 126 mm](files/pooled_psychometric_chronometric_confidence.pdf) · [Means and standard errors](files/points.csv) · [Endpoint contrasts](files/contrasts.csv) · [Observation counts](files/support.csv)

## Changes across five levels of image degradation

We replaced 68%, 74%, 80%, 86% or 92% of the foreground pixels with gray. Across these levels, mean accuracy and confidence decreased and mean cursor-departure time increased in both humans and the model. We measured each change as the value at 92% minus the value at 68%. All signed differences use **Wang minus human**, including the difference between the two changes. Accuracy changes are in percentage points (pp), time changes in milliseconds (ms) and confidence changes in points on a 0–100 scale.

| Panel | Task and outcome | Human change | Wang change | Difference in change [conditional 95% interval] | Pattern across levels |
|---|---|---:|---:|---|---|
| A | Three choices, accuracy (pp) | −26.63 | −25.65 | +0.98 [−4.61, +5.86] | The model was more accurate at all five levels. The gap peaked at 6.52 pp at 80%. |
| B | Three choices, departure time (ms) | +171.89 | +46.25 | −125.64 [−207.11, −55.48] | Model departures were 56.15 ms later at 68%, nearly simultaneous with human departures at 80% and 69.49 ms earlier at 92%. |
| C | Three choices, confidence (points) | −32.37 | −14.06 | +18.31 [+12.39, +23.73] | The absolute gap was at most 1.06 points through 80%. Model confidence was 4.15 points higher at 86% and 17.36 points higher at 92%. |
| D | Four choices, accuracy (pp) | −28.34 | −34.10 | −5.76 [−10.40, −0.57] | Model accuracy was higher at the first three levels and lower at 86% and 92%. At 92%, 211 of 1,440 model trajectories yielded no response. |
| E | Four choices, departure time (ms) | +168.67 | +122.16 | −46.52 [−111.82, +7.95] | Model departures were later at the first four levels and 9.14 ms earlier at 92%. The interval for the difference in change includes zero. |
| F | Four choices, confidence (points) | −19.12 | −17.44 | +1.68 [−2.40, +5.73] | The absolute gap remained below two points through 86%. Model confidence was 3.58 points higher at 92%. |

## What the averages conceal

**Opposing timing errors cancel at 80% replacement.** In panel B, mean departure time was 669.47 ms in humans and 670.10 ms in the model. For cow and dog images, the model departed 45.94 and 10.73 ms earlier, respectively. For horse images it departed 58.57 ms later. The signed difference between the overall means was just 0.63 ms, yet the mean absolute difference across the three categories was 38.41 ms. Figure 3 averages over categories first. The mean absolute error (MAE) in Table 2 takes the absolute difference within each category and replacement level first, then averages equally across all 15 or 20 conditions.

**At 92% replacement, all three categories show the same direction of error.** For cow, dog and horse images, respectively, the model departed 103.69, 71.52 and 33.27 ms earlier and reported confidence 17.25, 20.16 and 14.66 points higher. These category means cannot establish whether the individual trajectories with earlier departures also had higher confidence.

**The decision rule constrains the easy end of the curve.** In the three-choice task, the earliest possible model departure after adding the fixed delay was 662.84 ms. Human means at 68% and 74% were below this limit. At 68%, 928 of 1,080 model decisions occurred at the first permitted instant. At 92%, the corresponding count was 421 of 965. Changing the fixed delay shifts the entire curve equally and leaves the increase between endpoints unchanged. A controlled comparison would be needed to separate the contributions of circuit dynamics and the stopping rule.

**The four-choice averages also mask substantial category differences.** At 92%, the model departed 48.86 ms later for car images and 99.35 ms earlier for cup images. Its confidence was 9.39 points lower for cars and 12.86 points higher for cups. Figure 8 addresses the separate question of how well confidence distinguishes correct from incorrect responses.

## Coverage and uncertainty

- **Observations.** Each task included 20 participants. With model parameters fixed, we simulated each of 540 three-choice and 720 four-choice images ten times. The error bars show standard errors across participants or simulation repeats. Overlap of these bars does not test the difference between groups.
- **Outcome definitions.** Departure time runs from the start of response tracking after the mask to the first cursor exit from the central region. Unresolved trajectories counted as errors for accuracy and contributed no departure time. At 92% replacement, valid times were available for 965 of 1,080 three-choice and 1,229 of 1,440 four-choice trajectories. Confidence was defined for 489 of 560 and 514 of 570 eligible trajectories, respectively. The [counts by level](files/support.csv) show how the contributing samples changed with degradation.
- **Exploratory sensitivity to the C1 screen.** We retained the timing screen and fixed model while removing the exclusion of images with high variability in human confidence. At 92%, the three-choice confidence gap decreased from 17.36 to 16.24 points and the four-choice gap increased from 3.58 to 7.35 points. Removing the exclusion changes the image set. The four-choice result at the hardest level is sensitive to that choice.
- **Conditional intervals.** The [percentile intervals](files/contrasts.csv) are exploratory and unadjusted for multiple comparisons. We resampled participants and simulation repeats independently, retaining all conditions for each sampled unit. We used 100,000 bootstrap draws for three choices and 50,000 for four. Images, neuronal groups, eligibility screens and fitted parameters remained fixed. The analysis evaluates fit to the same cohort used in development. The intervals exclude model-selection uncertainty.
- **Repeat coverage.** All ten repeats contributed, including the tenth three-choice repeat, in which 395 of 418 eligible images yielded valid confidence values, below the minimum of 398.

## Verification and follow-up

A NumPy check using restricted, screened records reproduced all 60 means, 60 standard errors and six MAEs in Table 2. The interval estimates used the same random seeds as the statistical audit. The linked tables contain aggregate statistics only.

Roshan et al. (2024) examined accuracy, time and confidence together in binary animal versus nonanimal categorization. The two multicategory tasks here allow us to ask how closely a model that captures the loss of accuracy also captures changes in timing and confidence.

The three-choice accuracy gap at 80% replacement warrants closer inspection in Figure 4. The model exceeded human accuracy by 18.75 pp for cow images, 0.39 pp for dog images and 0.42 pp for horse images. Comparing confusion matrices with the input evidence for competing categories could help explain why the discrepancy concentrates in one category.
