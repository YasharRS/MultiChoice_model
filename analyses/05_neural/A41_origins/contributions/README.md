# R10 stage contributions to human behavior

[Figures](R10_contributions.pdf) · [Task summaries](summary.csv) · [All 35 conditions](by_condition.csv) · [Held-out condition means](held_condition.csv) · [Sensitivity](sensitivity.csv)

[Back to A41](../) · [Visual layer measurements](../../A37_vision/layers/) · [Human and model comparisons](../../../01_behavior/A40_fit/)

![Incremental prediction by stage for both tasks and three outcomes](01_contribution.png)

## Findings

The clearest result was confidence in the three-class task. The five early feature groups together reduced mean squared error by 10.86% relative to a category-by-noise baseline, with a pointwise 95% interval of 3.06% to 18.42%. Image-level RMSE fell from 10.19 to 9.62 confidence points. The four-class estimate was −0.30% (−6.09% to 4.04%). Each task has its own fitted network and set of objects, so the contrast cannot isolate the effect of the number of alternatives.

| Model | Outcome | Full gain | Conv1 | Conv2 | Conv3 | Wang input | Wang activity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three | Accuracy | 2.40 | 1.57 | 0.28 | 0.02 | −0.62 | −0.41 |
| Three | Movement onset | 2.12 | −0.08 | −0.20 | −0.01 | −0.09 | 0.14 |
| Three | Confidence | 10.86 | 2.52 | −0.02 | 1.91 | 0.51 | −0.41 |
| Four | Accuracy | 2.73 | −0.16 | 0.09 | −0.16 | 1.21 | 0.02 |
| Four | Movement onset | −0.35 | 0.16 | −0.30 | −0.49 | 0.23 | −0.31 |
| Four | Confidence | −0.30 | −0.06 | −0.63 | −0.72 | 1.27 | 0.04 |

The gain for an individual stage is 100 × (MSE without stage − full MSE) / baseline MSE. A positive value means the omitted stage helped. Full gain compares the full model to the baseline. The features overlap, so the columns do not add up. Negative estimates mean the more complex fit predicted worse. None of these quantities is a causal intervention on the network.

Conv1 and Conv3 gave incremental gains for three-class confidence of 2.52 (0.84 to 4.15) and 1.91 (0.53 to 3.16). Conv2 alone improved on baseline by 6.15 yet added −0.02 with the other stages included. Adding the number of encoded input sites as a shared covariate reduced the Conv1 estimate to 0.17 and Conv3 to 1.43. This suggests that input density accounts for much of the apparent Conv1 contribution. The control changes the baseline denominator. Excluding the three-class schedule with conflicting metadata gave a full gain of 10.69. Only the three-class confidence endpoint had a positive full gain interval excluding zero. These are exploratory, pointwise results.

The early Wang activity summaries showed no consistent additional predictive benefit here. The analysis excludes later competition, decisions and post-choice activity. It cannot test whether Wang dynamics are mechanistically necessary.

## Confidence and the manuscript sample

The [support comparison](confidence_support.csv) repeats the same early-feature prediction for three sets of images. The manuscript's paired-image correlation asks how well the original Wang readout agrees with human confidence. This separate ridge analysis asks whether the five early feature groups help predict human scores on held-out objects. Its prediction gains cannot be compared numerically with a correlation.

| Confidence sample | Three-class images | Gain (%) | Four-class images | Gain (%) |
| --- | ---: | ---: | ---: | ---: |
| Primary C1 | 418 | 10.86 | 558 | −0.30 |
| C1 with a defined Wang score on at least one repeat | 415 | 9.57 | 556 | −0.21 |
| All screened DT3 images | 540 | 5.50 | 720 | 1.14 |

The three-class improvement persisted across screens, with smaller gains on the broader sample. The four-class estimates were near zero and changed sign. These comparisons reuse the same sample and are exploratory. The visual groups feeding the Wang circuit were selected with human data. Holding objects out at the prediction step does not undo that selection. Use confidence_support.py after evaluate.py to rebuild the table.

## Data and design

The analysis uses the A40 human loader and the same 25,109 screened trials. Image means for accuracy (0–100) and cursor departure (ms) use 540 and 720 images. Confidence (0–100) uses the project C1 mask with 418 and 558 images, including 8,350 and 11,117 valid reports. Each eligible image counts once. The results do not estimate individual participants' behavior. No subject records or individual predictions are exported.

Both models use the same time cutoff of 101.7 ms, earlier than any resolved R10 decision. The first three visual bins have started by this time. For each layer we use cumulative active fraction, participating channel fraction and effective channel fraction at bins 1, 2 and 3. The effective fraction is the exponential Shannon entropy of channel event shares divided by the number of channels, or zero under silence. Conv1 and Conv2 use CPU reconstructions. Conv3 uses archived first spikes. These summaries discard spatial layout.

At 83.7, 90.7 and 101.7 ms the input block uses the time integral of delivered rates including fractions of bins. The Wang block uses selective population counts from the archive's trailing 50 ms windows. Each block captures total, target, strongest competitor, target margin, target share and relative margin. The true stimulus category identifies the target. Wang features average the ten repeats after computing the features. No human response, circuit choice or choice-dependent cutoff is used as a predictor.

The primary split holds out one object identity including all its views and noise levels. For each task and outcome, the baseline predicts training image means separately within each category and noise level. Within each fold both features and targets are centered on training cell means. Predictors are standardized using training residuals, near-constant columns removed and blocks divided by the square root of their retained dimension. Ridge minimizes mean squared error plus 0.1 times squared coefficient norm. Every omission and single-block model is refitted with the same folds. The primary method estimates image differences within known conditions. Grouping applies to the prediction probe. The underlying R10 parameters were already fitted on this project, so this is not an independent validation of the original R10 fit.

Intervals use 4,000 bootstrap draws of whole objects within category with predictions held fixed. They omit uncertainty from refitting, participants, and repeat variation. There is no adjustment for multiple comparisons. Individual cells have only 6–10 object identities. Interpret the heatmap descriptively.

## Reading the CSV files

- summary.csv contains the task-level full gain, each block's gain alone and conditional gain, RMSE and uncertainty. Positive RMSE reduction favors the full model.
- by_condition.csv contains one row per condition and outcome. Local gains divide by the baseline MSE for that cell. Pool squared errors across eligible images before computing task gains.
- held_condition.csv is a different test. An entire category by noise cell is omitted. An additive category and noise baseline replaces the saturated one. Objects can recur at other levels. Scores use errors in predicted image-weighted cell means. This test improved three-class confidence by 16.29%, but worsened four-class confidence by 33.42%. Other full gains were negative.
- sensitivity.csv includes main, weak and strong penalties (0.1, 0.01, 1), leave-condition-out, input density control, conflict exclusion, and standardized feature clipping at ±4. The full_visual variant adds bins 5, 10, 20 and 30, outside the early comparison window. Its four-class confidence gain was unstable (−86.65% versus +1.76% with clipping). That variant cannot support a reliable conclusion. Only primary runs include bootstrap intervals.

![Contributions of all five stages for each condition](02_conditions.png)

## Reproduction

With a full checkout and the listed Python dependencies, check.py and charts.py can check and render the published aggregate results without individual records. The complete estimation step also requires the original project data and caches. Use a writable copy for any rebuild.

Run evaluate.py, check.py and charts.py in that order from the original workspace root. predict.py contains the data assembly and estimator. Inputs are the local A40 screened data, R10 reference files, early-layer histograms, archived Conv3 first bins and A41 visual and population caches. Use the project's Python environment with NumPy, SciPy, pandas, Matplotlib, PyMuPDF and Arial. The scripts check joins, response support, held-out target isolation, removal invariance and numerical consistency. The vector pages are 173.8 × 147 mm and 173.8 × 213 mm. SVG masters retain editable text. PNG exports are 550 dpi.
