# A44 statistical definitions and reproduction

[Results](README.md) · [Draft text](paper.md) · [Evidence register](analysis.md)

## Design and scope

The comparison uses the [frozen R10 tasks](../../../publication/r10/README.md), the [nonrecurrent accumulator](../../../publication/wang_simple/README.md) and the [screened human cohort](../../01_behavior/A36_human/quality.md). All 20 participants per task contribute to each of the 15 or 20 conditions. We retain 25,109 DT3 trials, 36 images per cell and ten complete model repeats. The primary outcomes do not use the C1 confidence screen. The separate confidence analyses retain the specified C1 and sensitivity samples.

The [A17 intervals](../../05_neural/A17_accumulator/files/conditional_intervals.csv) concerned mean absolute errors in accuracy, departure and confidence across cells. A44 uses three other outcomes chosen after inspecting the descriptive A17 results. The six comparisons here are the focus of this follow-up. The analysis was not preregistered. Adjustment for these six contrasts does not cover prior selection or the original search for fitted configurations.

The loader checks the little-endian signed 32-bit trajectory digest for each accumulator task against the [published reference](../../../publication/wang_simple/reference.json). It removes 40 control paths per repeat after verification. The human, image and Wang labels and masks pass the A40 loaders. The original A17 response counts and all outcome estimates must agree to 10⁻⁷. There is no pairing of the two models by repeat number.

## Primary outcomes and signs

1. **Choice.** For image i, let q be the model frequencies of the named alternatives plus timeout across ten repeats. With a participant's chosen option y, loss equals 1 + Σ q² − 2q(y). Average across observed responses to that image, then across images with equal weight. A uniform distribution over k named choices with no omission has loss 1 − 1/k. The difference is Brier(accumulator) − Brier(Wang). The human column of the summary is blank because responses define the target.
2. **Slowing.** First cursor exit is compared with crossing time minus 50 ms plus the model-specific fitted offset. Each category contributes its pooled mean at 92% minus its mean at 68%. Average these differences equally over categories. Include all resolved choices, correct and wrong. Each constant offset cancels in the contrast. A timeout supplies no time.
3. **Spread.** For each participant or model repeat, pool correct departures across conditions. Subtract the 10th percentile from the 90th with linear interpolation at rank (n − 1)q. Average these widths across participants or repeats. This is within-unit spread. Model repeats and human individuals represent different sources of variability.

For each timing statistic T, the advantage is |T(accumulator) − T(human)| − |T(Wang) − T(human)|. It is recalculated in every draw, including when the order of the three values changes. Each metric keeps its native unit. An advantage above zero favors Wang.

## Joint uncertainty

We used 50,000 draws within each task with NumPy seeds 440320 and 440321. For each category, draw its observed number of physical objects with replacement, carrying all views and all five replacement versions together. The three- and four-choice sets have 29 and 39 objects. Sample 20 whole participants independently of those objects. The same object and participant weights apply to both models. Each model independently receives a sample of ten entire repeats with replacement. Frequencies, eligible counts, timing statistics and the human reference are rebuilt in each draw. Repeated rows give integer weights for interpolated quantiles, checked against literal expansion.

We retain all 50,000 valid estimates for each outcome. Pointwise limits use the 2.5th and 97.5th percentiles. The six Bonferroni intervals use quantiles 0.05/12 and 1 − 0.05/12, targeting 95% family coverage under the bootstrap approximation. A wholly positive adjusted interval supports Wang. A wholly negative interval supports the accumulator. Inclusion of zero leaves the ranking uncertain. Primary decisions use intervals. The proportion of bootstrap draws on one side of zero is not reported as a p value.

## Sensitivity checks and score decomposition

- The [finite-repeat check](files/brier_checks.csv) subtracts the image mean of (1 − Σ q²)/9 for ten repeats. Interpreting it as a correction for sampling noise requires independent, identically distributed repeats conditional on image. The companion schedule analysis drops the three-choice participant whose alternate metadata conflicted and draws 19 people. See [A40](../../01_behavior/A40_fit/images.md) for remaining assignment concerns.
- The [shared-image timing comparison](files/timing_checks.csv) uses images on which all sources have a departure for slowing, and images with a correct response in every source for spread. At least one eligible observation per source suffices. Slowing first averages eligible observations by image to give retained images equal influence within category and level. Within-unit spread uses all eligible correct observations on the selected images. These are point checks.
- The [choice decomposition](files/choice_detail.csv) separates the Brier difference into the difference in Σ q² (accumulator minus Wang) and twice the difference in average q(y) (Wang minus accumulator). This identity uses the same image weights. It is descriptive. A second analysis retains images with no timeout on any repeat of either model. Selection on resolution can change the set of difficult images.
- In the [35-cell table](files/cells.csv), human resolved counts are DT3 trial counts. Each model's resolved count plus timeouts must equal 360. The [A41 visual checks](../../05_neural/A41_origins/scores.md) compare uncalibrated signal shares at a common time. At 101.7 ms the Conv3 count-share scores were 0.714 and 0.654. These intermediate measures do not supply a fitted stopping rule or calibrated confidence.

## Participant-level tests

We score both frozen prediction vectors against each person's identical eligible responses within a task. We first average within a category and replacement level, then equally over categories at each level. This yields a 20 × 2 × 5 array. Participants are the paired units. Model probabilities, stimulus identities and fitted settings stay fixed. Thus these tests pick up participant variation conditional on the images and model outputs. They do not include the sampling uncertainty of new objects or simulated predictions.

- **Paired t tests.** Let d be each participant's accumulator loss minus Wang loss, averaged equally over levels. Report the mean, standard deviation, unadjusted two-sided 95% t interval and Cohen's d<sub>z</sub> = mean(d)/SD(d). We use a two-sided paired test with 19 degrees of freedom. With two models and the same weights this duplicates the ANOVA main model effect, so we test it once.
- **Repeated-measures ANOVA.** Test the model × replacement interaction via the one-factor repeated-measures ANOVA of the five paired differences per person. The code checks sums of squares against the full two-factor array. For centered within-person covariance S over five levels, ε = tr(S)² / (4 tr(S²)). Greenhouse–Geisser multiplies both 4 and 76 degrees of freedom by ε, keeping F unchanged. Report partial η² = SS(effect) / [SS(effect) + SS(error)]. Holm adjustment covers the two paired p values and the two Greenhouse–Geisser interaction p values.
- **Follow-ups.** Test the paired difference at every level, with Holm adjustment across all ten p values. Interpret a local difference only when the corresponding adjusted interaction and adjusted follow-up both have p < .05. The reported t intervals remain pointwise. Holm correction operates on p values. For instance, an interval at four-choice 74% can exclude zero while its corrected test fails.
- The t and F procedures assume independent participant profiles conditional on the fixed design and adequate distributional approximations for subject contrasts. The correction addresses sphericity. Fixed predictions were informed by the cohort. These exploratory results do not establish independent generalization. The six primary contrasts, four overall participant tests and ten follow-ups have separately defined error control.

## Related analyses

[Behavioral references](behavior.md) vary objects, participants and repeats over 5,000 A43 draws. [Neural pairing](neural.md) uses 10,000 joint draws of objects and whole repeats. [Predictive contribution](predict.md) uses object-held-out predictions, refitting after object deletion and across 100 alternative groupings. Those effect ranges are pointwise and use different uncertainty sources.

## Reproduce and check

Use a repository checkout with Python 3.13 and assertions enabled. Install the [tested versions](requirements.txt) in a separate environment. Arial regular and bold are required to redraw. Each standalone PDF and SVG is designed at **173.8 × 164 mm**. The six-page A4 report preserves this scale. The figures use embedded Arial in PDF, editable text in SVG, 9 pt axis titles, 8 pt ticks and 10.5 pt panel letters.

From this directory, the public audit and redraw require no individual records. The audit checks aggregate relationships and artifact properties. Recreating sampling distributions requires the authorized source records.

```sh
python -m pip install -r requirements.txt
python -B verify.py --artwork
python -B plots.py --source files --out redraw
python -B report.py --source redraw --out redraw/strengths.pdf
```

For a complete rebuild, use the workspace root that contains the checkout at `repos/MultiChoice_model`. Set INPUT to the authorized directory of the two behavioral DT3/C1 CSVs, ACC to the [A17 evaluation directory](../../../publication/wang_simple/README.md) with `3_evaluation.npz` and `4_evaluation.npz`, and CACHE to the [A39 cache directory](../../05_neural/A39_wang/methods.md). The prediction analysis also needs the [A41 feature caches and source records](predict.md). The following commands use PowerShell and an output directory outside the repository.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$dir = "repos/MultiChoice_model/analyses/04_statistics/A44_strengths"
python -B "$dir/primary.py" --data-dir INPUT --accumulator ACC --out rebuilt
python -B "$dir/classical.py" --data-dir INPUT --accumulator ACC --out rebuilt
python -B "$dir/choice_detail.py" --data-dir INPUT --accumulator ACC --out rebuilt
python -B "$dir/behavior.py" --data-dir INPUT --out rebuilt
python -B "$dir/neural.py" --cache CACHE --out rebuilt
python -B "$dir/predict.py" --out rebuilt
python -B "$dir/plots.py" --source rebuilt --out rebuilt
python -B "$dir/report.py" --source rebuilt --out rebuilt/strengths.pdf
python -B "$dir/verify.py" --source rebuilt --artwork
```

Both builds matched across 15 tables, 12 vector files and the report in the tested environment. Independent literal expansion of the observed data and ten sampled draws per task agreed with the three main statistics to within 2 × 10⁻¹³. The catalog stores the digests of the reviewed public files. Keep individual responses, simulation arrays and local paths outside the public record.
