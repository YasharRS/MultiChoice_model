# How the seven analyses were combined

[Overview](README.md) · [Claim review](claims.md) · [Catalog record](analysis.md) · [R10 release](../../../publication/r10/README.md)

## Scope and units

We used the final three- and four-choice R10 configurations and all ten stochastic circuit repeats. No new network training, fitting, neural simulation, threshold selection or human data collection entered A43. The additional analyses are a reconciliation across the seven records, a post hoc comparison of adjacent changes and a resampling check of those directions.

| Source | What enters the synthesis | Unit or timing |
|---|---|---|
| [A36 human](../A36_human/README.md) | Trial counts, accuracy, departure, confidence and participant intervals | 20 participants per task |
| [A37 vision](../../05_neural/A37_vision/README.md) | Recruitment of all and selected physical Conv3 sites | One visual response per image, through visual bin five |
| [A38 transfer](../../05_neural/A38_transfer/methods.md) | Integrated rates, rival evidence, choice agreement, exposure | Per sensory source from 66.7 ms onward |
| [A39 Wang](../../05_neural/A39_wang/methods.md) | Selective spike shares, decisions and timeout reasons | 50 ms comparison window, native rule for decisions |
| [A40 fit](../A40_fit/methods.md) | Human and model estimates, changes, references and distributional comparisons | 15 and 20 category-by-replacement conditions |
| [A41 errors](../../05_neural/A41_origins/methods.md) | Signal histories at crossing, departure components and early prediction comparisons | Wrong decisions separately from timeouts |
| [A42 sensitivity](../../04_statistics/A42_stability/methods.md) | Object, participant and repeat resampling, offline input and decision changes | Paired stimuli and recorded paths |

The grid contains 36 images per condition at 68%, 74%, 80%, 86% and 92% foreground replacement. Three choices cover 29 objects, 108 views and 540 degraded images. Four choices cover 39 objects, 144 views and 720 degraded images. The visual response is shared across the ten repeats of each image. No inference treats the repeats as new objects or observers.

## From trials to task profiles

The [DT3 and C1 screens](../A36_human/quality.md) were inherited unchanged. DT3 excludes departures whose log exceeds the participant's upper quartile plus three interquartile ranges within task. C1 additionally excludes the highest 22.5% of images by confidence variance. Of 25,200 human trials, 25,109 passed DT3 and 19,467 also passed C1.

| Outcome | Human cell estimate | Wang cell estimate |
|---|---|---|
| Accuracy | Percentage correct over retained trials | Percentage correct among 360 paths, counting timeouts as incorrect |
| Departure | Mean time from stimulus onset to first cursor exit | Mean crossing time minus 50 ms plus fitted offset among resolved paths |
| Confidence | Equal mean of participant means on C1-eligible trials | Pooled mean of defined mapped scores on C1-eligible paths |

Task means give all cells equal weight. Profiles give each category equal weight per level. Bias is the signed mean cell gap. MAE is the mean absolute cell gap. The difference in changes is (Wang at 92% − Wang at 68%) − (human at 92% − human at 68%). We calculate differences before rounding. A positive confidence difference can therefore indicate a smaller decline in Wang.

[Conditions](files/conditions.csv) joins the records by task, category and replacement. The script checks the 35 keys, human counts and means, decisions, timeout totals, partitions of wrong choices and signed gaps for all 105 comparisons. For each outcome, the crossed limits refer to the gap, the half-stability flag tests its sign across five-repeat subsets and the local count records the number of the 11 nearby decision rules preserving its sign. These diagnostics vary factors separately.

## New direction comparison

For each of three outcomes, subtract each level from its successor at four transitions. Count a match when both changes have the same nonzero sign. Absolute changes up to 10⁻⁹ in the native unit count as ties. The expected directions are decreasing accuracy, increasing departure time and decreasing confidence. Agreement counts a shared reversal. The stricter expected-direction statistic excludes shared reversals.

Across two task averages this produces 24 comparisons. Across seven task-specific categories it produces 84 more. The [step table](files/adjacent_steps.csv) includes the two changes, their difference, pointwise limits and support under resampling. The five category exceptions were cow accuracy and dog confidence at 68–74% with three choices, car accuracy (tie) and pear departure at 68–74% with four, and four-choice cow accuracy at 74–80%. Adjacent differences share observations and category averages reuse the same data. We use no binomial independence test.

We repeated the comparison within the [A42 joint bootstrap](../../04_statistics/A42_stability/sampling.md) using the same NumPy random streams (seeds 675363 and 675364). Each of 5,000 draws per task resamples objects within category, carrying their views across all levels with the same weights for people and Wang. Whole participants and whole stochastic repeats receive independent resampling weights. The code reconstructs human and model values separately and checks that subtraction reproduces A42's original and resampled gaps.

A summary uses draws in which every comparison it requires is defined. Two four-choice draws lacked a confidence comparison involving cow at 92%. No value was imputed. In the [task counts](files/direction_support.csv), the central empirical 95% ranges were 9–12 and 10–12 matches out of 12, with medians of 11 and 12. Complete direction agreement occurred in 920/5,000 and 3,030/4,998 draws. Requiring both series to move in the expected direction at every step gave 17.22% and 60.54%. These frequencies measure sensitivity of the fitted sample. They have no interpretation as probabilities for new data.

## Keeping the uncertainty estimates separate

- [Endpoint contrasts](files/endpoints.csv) retain A36 human-only intervals, A40 fixed-image intervals varying participants and repeats, and A42 joint intervals that also vary objects. The fixed upper MAE is a one-sided 95th percentile. It is distinct from the upper limit of a two-sided 95% interval.
- [Early signals](files/signals.csv) give each physical object equal weight. Uncertainty comes from paired object resampling within category. A fraction active by visual bin five is a representation summary. Only the first three sensory bins had begun by 101.7 ms. The input margin integrates 35 ms of expected events per source. The spike margin uses the trailing 50 ms at that time. We subtract the strongest rival separately for each measure, before averaging. These pointwise contrasts differ from tests using average rivals or correcting across time.
- [Decision account](files/decision_account.csv) uses resolved paths for leader agreement and exposure. Three-way agreement requires the chosen rival to lead uniquely in selected cumulative counts, integrated input and recent population activity at the observed decision. The split group requires a target count lead and a chosen-rival input lead. Both percentages use wrong decisions only. The common 50 ms spike window differs from the native 20 and 195 ms windows. A frozen-spike delay test cannot simulate a network intervention.
- [Distributions](files/distributions.csv) use fixed images and 10,000 draws of participants and repeats. Widths are P90 minus P10 within each unit. Mean correct–error differences are paired within units. Type 2 AUROC gives half credit for tied confidence. Within-condition estimates average eligible conditions per unit and then units. With C1, the four-choice comparison includes 312/400 participant–conditions and 194/200 repeat–conditions.
- [Image correlations](../A40_fit/images.md) rank the two image series after separately subtracting their condition means on matched support. The [additional comparisons](files/additional_comparisons.csv) place centered participant errors alongside the [A41 ridge probe](../../05_neural/A41_origins/contributions/README.md). The probe holds out object identity when estimating the ridge predictor. Its intervals resample objects 4,000 times with predictions fixed. Model selection upstream used human information.

All intervals in the synthesis are pointwise. The synthesis does not adjust for multiplicity, refit the model within resamples or create an independent test cohort. The original [acceptance decisions](../A06_r10/analysis.md) remain unchanged.

## Reproduction

Run from this directory in a checkout of the repository. The tested environment used Python 3.13. Keep Python assertions enabled. Rebuilding figures requires Arial regular and bold. The public check reads existing aggregate sources and published artwork without requiring trial records.

```sh
python -m pip install -r requirements.txt
python -B verify.py --artwork
```

To regenerate the seven tables derived from public summaries and redraw all figures using the published direction comparisons, use a separate output directory.

```sh
python -B integrate.py --out rebuilt
python -B plots.py --source files --out rebuilt
python -B report.py --source rebuilt --out rebuilt/synthesis.pdf
```

For a full rebuild, replace INPUT with the authorized directory containing `behavioral_3class_DT3_C1.csv` and `behavioral_4class_DT3_C1.csv`. The two direction tables require those records. The public check independently reconstructs their observed changes and checks consistency of their summary counts. It cannot regenerate the individual bootstrap draws from aggregate files.

```sh
python -B directions.py --data-dir INPUT --out rebuilt
python -B integrate.py --out rebuilt
python -B plots.py --source rebuilt --out rebuilt
python -B report.py --source rebuilt --out rebuilt/synthesis.pdf
python -B verify.py --source rebuilt --artwork
```

The five vector figures are designed at 173.8 × 164 mm with editable SVG text, embedded Arial in PDF, 9 pt axis titles, 8 pt ticks and 10.5 pt panel letters. The A4 report places each at native size. The checks test dimensions, embedded fonts and lack of raster images. Reinspect the figures at final scale if placement changes. The numerical inputs and generated plots are registered in the [catalog snapshot file](../../snapshots.json).
