# How did responses to the same cow images differ between tasks?

[Estimates](files/paired.csv) · [Coverage](files/coverage.csv) · [Catalog entry](analysis.md)

The image was held constant while the alternatives changed from cow, dog and horse to car, cow, cup and pear. In these fitted data, more response options coexisted with higher accuracy for this shared category. Both people and Wang showed this direction at each of the five replacement levels. The design does not separate choice count from rival identity, task context, participant composition or differences between the two trained networks.

## Identical images and endpoint eligibility

We intersected the registered SHA-256 digests in the two R10 extraction manifests. The 180 matches were unique and corresponded to identical source views, objects, labels and replacement levels. There were nine cow objects and 36 views at each of 68%, 74%, 80%, 86% and 92% replacement. This extends the [A37 visual comparison](../../05_neural/A37_vision/README.md) to behavior. Each task used the [A40 image means](../A40_fit/images.md) from 20 screened observers and ten R10 repeats. No individual observers or paths were paired between tasks.

- Accuracy uses all eligible choices, counting model timeouts as incorrect. The unit for accuracy differences is a percentage point.
- Departure is the interval from post-mask cursor reset to the first exit from the center. Wang uses resolved paths with the task-specific fixed time alignment. At least one resolved path in each model is required for that image.
- Confidence is on the 0 to 100 scale. The primary comparison requires C1 eligibility and a defined model rating in each task. Each image mean uses available valid ratings. The human masks were fixed before this analysis.

## Main comparisons

For each endpoint, we averaged images equally over the intersection available in both tasks. As coverage shrinks, levels need not have equal weight. A signed gap is Wang minus human within an image. The paired change is the four-choice gap minus the three-choice gap. Mean absolute error (MAE) averages absolute gaps across images. It differs from the condition-level MAE used to assess fit, where opposite errors can cancel before taking absolute values.

| Measure | Matched images | Human 3 | Human 4 | Wang 3 | Wang 4 | Gap change | MAE 3 | MAE 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy (%) | 180 | 52.20 | 78.34 | 60.78 | 80.50 | −6.42 | 44.06 | 24.95 |
| Departure (ms) | 173 | 701.15 | 567.52 | 671.40 | 590.24 | +52.47 | 97.21 | 108.01 |
| Confidence (points) | 91 | 69.99 | 77.34 | 72.22 | 76.90 | −2.66 | 16.29 | 9.63 |

Human accuracy increased by 26.14 percentage points and model accuracy by 19.72. The decrease in image-level MAE was 19.12 points before rounding. Leaving out each object in turn gave decreases from 16.32 to 20.91 points. The signed gap change varied in direction across objects. Four objects had a positive change and five a negative one. Higher human accuracy in the four-choice task also changes the range of possible errors. These comparisons do not establish that the four-choice architecture is superior.

| Replacement | Human accuracy change (pp) | Wang accuracy change (pp) | Accuracy MAE change (pp) | Departure images | Confidence images |
|---|---:|---:|---:|---:|---:|
| 68% | +28.13 | +29.44 | −31.74 | 36 | 31 |
| 74% | +29.42 | +15.83 | −21.78 | 36 | 27 |
| 80% | +31.90 | +21.39 | −30.03 | 36 | 21 |
| 86% | +25.80 | +22.22 | −6.82 | 35 | 10 |
| 92% | +15.46 | +9.72 | −5.21 | 30 | 2 |

## Sensitivity and scope

- **Image assignment.** Excluding the observer with conflicting three-choice schedule metadata, with original screening masks retained, gave an accuracy MAE change of −19.10 points. This cannot resolve possible swaps within category in other schedules.
- **Timing.** Across 173 images human and model departures were respectively 133.63 and 81.16 ms earlier with four choices. Requiring all ten paths to resolve in each task retained 158 images and narrowed the gap change from +52.47 to +18.85 ms. At 92% replacement the Wang change was +61.18 ms on 30 matched images and −60.27 ms on 22 completely resolved images. Selection of images materially affects this contrast.
- **Confidence.** Only two matched images from two objects remained at 92% replacement. The screened pooled contrast mainly reflects lower replacement levels. Without either C1 mask, still requiring defined model scores, 173 images remained. The signed gap change was −6.50 points vs −2.66 under C1. No strong claim about high replacement is warranted.
- **Dependence.** All views and replacement levels of a given object stay together in deletion checks. The object-balanced statistic first averages within each object. Positive and negative counts classify object means with a tolerance of 1e-9. Leave-one-object-out ranges recompute the image-weighted contrast after each whole-object deletion. These are sensitivity ranges, not confidence intervals. The calculations keep the fitted networks, human observations and repeat outcomes fixed.

## Reproduction

Run from this directory with Python, NumPy, pandas and SciPy as in [A40](../A40_fit/README.md). INPUT contains both authorized screened DT3/C1 CSV exports. R10 references, extraction manifests and expected choices come from the model repository. No new training, fitting or simulation is required.

    python -B paired.py --data INPUT --out rebuilt
    python -B verify.py --folder rebuilt

The script checks all 30 task-by-level-by-endpoint sets of image counts and both means against A40 before matching. The aggregate checker also runs without protected records using the committed tables.

    python -B verify.py

In paired.csv the primary rows cover the shared support for each outcome. The other scenarios either remove the conflicting schedule, restrict departure to complete paths or lift C1 only for confidence. Coverage is identical for the schedule check. A single row with replacement_pct equal to all pools the available images across levels for that scenario and endpoint.
