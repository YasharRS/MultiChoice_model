# Choice prediction, fit stability and competition after a choice

[Model comparisons](../../04_statistics/A44_strengths/README.md) · [Stability checks](../../04_statistics/A42_stability/README.md) · [Paired changes in leadership](../../05_neural/A39_wang/postchoice_stats.md) · [Plotting script](competition_figures.py)

These exploratory analyses use the frozen R10 fits. The behavioral comparison, the sensitivity checks and the analysis of subsequent neural activity answer different questions. None changes the fitted parameters or the original acceptance criteria.

## How did image degradation affect the difference between models?

![Brier scores and conditional paired differences](../../04_statistics/A44_strengths/files/brier_by_level.svg)

We compared within-participant differences in multiclass Brier loss across the five replacement levels, holding images and model predictions fixed. The weight of each participant and each category was equal. With three choices, the model-by-replacement interaction gave F(3.13, 59.56) = 8.63 and partial eta squared = .312. With four choices, F(2.95, 55.97) = 92.49 and partial eta squared = .830. Both adjusted p values were below .001. The [interaction table](../../04_statistics/A44_strengths/files/interaction.csv) includes the Greenhouse–Geisser correction. The two interactions and the two overall paired tests shared one Holm correction.

The lower panels show accumulator minus Wang loss, with pointwise paired 95% t intervals. A positive value favors Wang. Filled circles require both the interaction and the corresponding [follow-up](../../04_statistics/A44_strengths/files/posthoc.csv) to pass their adjusted tests. Holm correction across the ten follow-ups left all five three-choice contrasts and the last two four-choice contrasts below .05. At 74% in four choices the unadjusted interval excludes zero and the adjusted p value is .0537.

The [joint comparisons](../../04_statistics/A44_strengths/files/primary.csv) average by image and allow participants, objects and model repeats to vary. The four-choice Brier interval then includes zero. Both three-choice models had higher loss than uniform choice. See [statistical definitions](../../04_statistics/A44_strengths/methods.md) and [participant analysis](../../04_statistics/A44_strengths/classical.py).

## How sensitive was the behavioral fit to the sample?

Every one of the 1,023 nonempty subsets of ten simulation repeats gave accuracy and departure MAEs within the two original margins in each task. The subsets overlap. The table below uses a separate bootstrap with 5,000 draws per task and scheme. All entries are percentages of draws satisfying the stated point-error margins. The same weights apply across categories for each participant or repeat and across views and degradation levels for each object.

| Resampled units | Three-choice accuracy | Departure | Both | Four-choice accuracy | Departure | Both |
|---|---:|---:|---:|---:|---:|---:|
| Participants | 92.46 | 99.64 | 92.10 | 98.26 | 98.94 | 97.48 |
| Repeats | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Objects | 45.46 | 100.00 | 45.46 | 67.28 | 100.00 | 67.28 |
| Participants and repeats | 92.18 | 99.64 | 91.82 | 98.18 | 98.94 | 97.38 |
| Objects and participants | 35.30 | 99.58 | 35.16 | 52.54 | 98.56 | 52.14 |
| Objects and repeats | 44.28 | 100.00 | 44.28 | 66.02 | 100.00 | 66.02 |
| All three | 34.38 | 99.58 | 34.24 | 51.32 | 98.54 | 50.90 |

Changing the object sample primarily affected accuracy. With all three sources varying, the two errors stayed within their margins on 1,712 and 2,545 of 5,000 draws. These frequencies describe sensitivity to sample composition. They exclude coverage requirements, uncertainty bounds and model selection. They do not estimate generalization to new objects. The three-choice coverage shortfall and upper bound for accuracy still matter.

[Repeat subsets](../../04_statistics/A42_stability/files/repeats_summary.csv) · [Resampling method](../../04_statistics/A42_stability/sampling.md) · [Single outcomes](../../04_statistics/A42_stability/files/sampling_summary.csv) · [Joint counts](../../04_statistics/A42_stability/files/sampling_joint.csv) · [Resampling code](../../04_statistics/A42_stability/sampling.py)

## What happened after an incorrect choice?

![Paired follow-up after an incorrect choice](../../05_neural/A39_wang/files/postchoice_followup.svg)

The target population led more often at 100 ms than at 50 ms after commitment. The paired increases were 3.91 percentage points [1.39, 6.53] and 10.28 [3.37, 17.19]. These are Bonferroni-adjusted bootstrap intervals for the two changes. Each task used 50,000 crossed draws of source objects and simulation repeats. We did not test a difference between tasks. At 100 ms another incorrect option led on 169 of 1,869 and 16 of 885 eligible errors. Ties remain in the denominator. Changes in leadership describe neural activity under the continuing input protocol. The readout made no second choice or confidence report.

[Eligibility, counts and interpretation](../../05_neural/A39_wang/postchoice_stats.md) · [Estimates](../../05_neural/A39_wang/files/postchoice_stats.csv) · [Reproduction](../../05_neural/A39_wang/postchoice_stats.py)

## Recreate the two figures

From this directory run `python -B competition_figures.py --out rebuilt` with Arial regular and bold installed and the [tested packages](requirements.txt). The script reads the public A44 and A39 tables. The exported PDF files have embedded Arial fonts and the SVG masters retain editable text. The intended dimensions are 173.8 × 107 mm for [the Brier plot](../../04_statistics/A44_strengths/files/brier_by_level.pdf) and 173.8 × 89 mm for [the population plot](../../05_neural/A39_wang/files/postchoice_followup.pdf).
