# What do early features add to human behavior predictions?

[Task effects and uncertainty](files/predict_summary.csv) · [All 35 conditions](files/predict_cells.csv) · [Controls](files/predict_sensitivity.csv) · [Code](predict.py) · [A41 predictions](../../05_neural/A41_origins/contributions/README.md)

**The most consistent improvement was in three-choice confidence.** The early visual features reduced mean squared prediction error by 11.01% relative to category and replacement means. Adding the sensory input brought this to 11.27%. Adding early Wang activity gave 10.86%. None of the six estimated increments from Wang had a pointwise refit interval excluding zero.

## Which prediction improved?

Each row compares predictions of human image means for held-out objects. All gains use the same denominator within a row, the condition-only mean squared error (MSE). The full column includes visual features, sensory input and Wang activity. The Wang increment compares the full prediction with the prediction using visual features and input. Positive values indicate lower error. Brackets are approximate 95% intervals from refitting the prediction models under object deletions.

| Choices | Outcome | Full gain (%) | Wang increment (%) |
|---|---|---:|---:|
| 3 | Accuracy | 2.40 [−3.52, 8.31] | −0.41 [−2.08, 1.25] |
| 3 | Departure | 2.12 [−2.83, 7.07] | 0.14 [−0.88, 1.17] |
| 3 | Confidence | 10.86 [−0.42, 22.14] | −0.41 [−2.01, 1.19] |
| 4 | Accuracy | 2.73 [−5.65, 11.10] | 0.02 [−0.39, 0.42] |
| 4 | Departure | −0.35 [−4.03, 3.34] | −0.31 [−0.98, 0.37] |
| 4 | Confidence | −0.30 [−8.97, 8.37] | 0.04 [−0.49, 0.57] |

For the 418 eligible three-choice confidence images, prediction RMSE was 10.19 points using condition means, 9.61 with early visual features, 9.59 after adding input and 9.62 after adding population activity. The intervals for visual gain and visual plus input gain were 0.21 to 21.80% and 0.36 to 22.19%. The three nested estimates share much of the same signal.

The full three-choice confidence gain stayed positive after each of 29 object deletions (7.07–12.89%) and in all 100 five-fold partitions (median 10.85%). The Wang increment was positive in only 11 of those partitions. Removing the schedule with conflicting image metadata gave 10.69% full gain. Including encoded site count as a shared predictor reduced the gain to 7.14%, with a new baseline denominator. Four-choice confidence showed no comparable improvement.

The [A41 fixed-prediction interval](../../05_neural/A41_origins/contributions/summary.csv) for the full three-choice confidence gain was 3.06 to 18.42%. In this check, refitting and a different uncertainty calculation yield a wider interval that includes zero. Even the critical value matters. A normal approximation to the same jackknife standard error would give 0.10 to 21.62%. These are exploratory pointwise checks. The strongest evidence concerns the pattern across splits in this sample. No claim of independent generalization follows.

## Estimation and safeguards

- Each task uses the same [A41 feature definitions](../../05_neural/A41_origins/contributions/README.md). Visual summaries use Conv1 to Conv3 through bin three. Sensory input and selective population summaries end at 83.7, 90.7 and 101.7 ms, before any recorded decision. They use the known target identity. The population features average ten recorded repeats.
- Each fold holds out every view and replacement level of a physical object, with 29 or 39 objects per task. Accuracy and departure use 540 or 720 screened image means. Confidence uses 418 or 558 C1-eligible images. The target for each image is its human mean. Each eligible image counts once.
- Fit category-by-replacement means on training images. Center the target and all features by those training means. Scale predictors by their training standard deviations, remove columns with standard deviation at most 10⁻⁹ and divide each feature block by the square root of its retained dimension. Ridge regression minimizes mean squared loss plus 0.1 times the squared coefficient norm. Fit nested predictors with identical folds and training preprocessing. Only these regressions are fitted. The R10 networks stay frozen.
- For the stratified jackknife, delete one object and multiply the remaining object weights in its category by n/(n − 1), where n counts objects in that category. Refit every remaining held-out-object fold with those weights, including training means, scales and ridge coefficients. Recompute weighted gains. For each category, sum squared deviations of the deletion gains from their category average and multiply by (n − 1)/n. Sum over categories and take the square root for the standard error. The pointwise interval uses a two-sided t critical value with object count minus category count degrees of freedom (26 or 35). This is an approximation with few clusters. It holds people, recorded features and repeat averages fixed.
- For the five-fold sensitivity check, randomize object identities to balanced folds within each category 100 times (seeds 44193 and 44194). Every object contributes once per partition as a held-out object. The split counts and quantiles describe dependence on the partition. They reuse the same sample and are neither independent tests nor coverage estimates.
- Both the visual selection and circuit fitting used project data. Holding identities out of a prediction regression cannot undo those choices. A small conditional gain could reflect redundant features or the early cutoff. It cannot establish the absence of a role for later activity or recurrent connections.

## Reading and reproducing the tables

Column names ending in `_rmse` refer to nested predictors. The order is condition, visual, input and Wang. The gains `visual`, `upstream` and `full` compare the last three predictors with the condition baseline. The increments compare each newly added block with the preceding predictor. Each gain equals 100 times the reduction in MSE divided by baseline MSE. Cell-level gains use the baseline MSE in that cell. Task-level gains pool image errors before taking ratios.

From the directory containing this record, use the public aggregates and existing analysis modules for the offline checks.

```sh
python -B predict.py --verify files
```

For a full rebuild, use the same authorized workspace root and source caches as the [A41 loader](../../05_neural/A41_origins/contributions/predict.py). Run this script from that root with an explicit output directory. Set the numerical library to one thread for reproducible timings. The code checks the A41 predictors against both archived summaries and per-image predictions reconstructed in memory. Perturbing the human values for a test object must leave predictions for that object unchanged. No individual responses or predictions are exported.

```sh
python -B repos/MultiChoice_model/analyses/04_statistics/A44_strengths/predict.py --out rebuilt
```
