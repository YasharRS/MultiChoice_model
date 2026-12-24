# Which population led after an erroneous choice?

[Follow-up plot](files/postchoice_followup.pdf) · [Paired estimates and intervals](files/postchoice_stats.csv) · [Verification code](postchoice_stats.py) · [Sensory input by delay](files/error_input.csv) · [Choice counts](files/followup.csv) · [Methods](methods.md)

The population for the correct category led more often 100 ms after an erroneous commitment than 50 ms afterward in both fitted circuits. This exploratory comparison tracks activity after the choice. The recorded choice and confidence stayed fixed.

## Paired changes

| Choices | Eligible errors / all errors | Target leads at +50 ms | Target leads at +100 ms | Entered / lost target lead | Change in percentage points [adjusted interval] |
|---|---:|---:|---:|---:|---:|
| 3 | 1,869 / 1,914 | 260 (13.91%) | 333 (17.82%) | 83 / 10 | +3.91 [1.39, 6.53] |
| 4 | 885 / 941 | 330 (37.29%) | 421 (47.57%) | 99 / 8 | +10.28 [3.37, 17.19] |

We used the same trailing 50 ms of selective spikes to identify the unique leader at commitment and at each follow-up. Eligibility required a resolved error with the chosen pool leading at commitment by this common measure. The native readouts use different windows (20 and 195 ms), so this restriction excluded 45 and 56 errors. All eligible paths had both follow-ups. The samples spanned 218 images from 28 objects and 118 images from 30 objects. Across *all* errors, including those excluded here, 347 and 471 paths had a target lead at +100 ms.

At +100 ms the original wrong choice still led on 1,356 three-choice paths (72.55%) and 447 four-choice paths (50.51%). Another wrong option led on 169 (9.04%) and 16 (1.81%). The remaining 11 and 1 paths had tied leaders. These are endpoint states. A path can switch multiple times between observations, and a change in leader need not favor the target.

## Estimation and uncertainty

We gave each eligible path equal weight. The paired difference in percentage points is 100 × (gains − losses) / eligible paths. For example, with three choices, 83 gains and 10 losses produced 73 additional target leads. We selected this follow-up after examining the recorded trajectories.

Each task used 50,000 crossed bootstrap draws. Within each true category, we sampled the original number of source objects with replacement from the full set (29 or 39 objects across categories), keeping all views and replacement levels together. Independently we drew ten whole repeat IDs with replacement for the task. Each path received the product of its object and repeat multiplicities, shared across both follow-ups. We recomputed the eligible denominator and both percentages on each draw before taking the difference. All draws had eligible paths. NumPy generators used seeds 390303 and 390304.

- The two changes in target leadership formed one family. Bonferroni adjustment gives a 97.5% percentile interval for each change, using the 1.25th and 98.75th percentiles for nominal 95% family coverage. Neither interval includes zero. We did not test the difference between tasks.
- In the CSV, `target` is the correct category, `chosen` the recorded wrong choice, `other` any remaining wrong category and `tie` a shared maximum. The `lo50`, `hi50`, `lo100` and `hi100` columns give pointwise 95% percentile limits in percent. A missing pair indicates no observed event, which resampling cannot recover. Rare states have limited support. The `gained` and `lost` columns compare membership at +100 ms with +50 ms. The `lo_bonf` and `hi_bonf` columns apply only to target changes.

## Interpretation

On 318 of 333 and 421 of 421 target-led paths at +100 ms, integrated sensory input added since commitment also favored the target. Only 4 of 218 and 6 of 118 images contributed to both input strata at this delay. The input accumulation interval overlaps the spike-count window. The comparisons therefore describe ongoing competition under continuing sensory drive. They cannot isolate recurrent effects, demonstrate behavioral revisions or establish generalization after refitting.

## Reproduction

Run these commands from this record with the [tested dependencies](requirements.txt). The first checks aggregate counts and percentages against the published tables. The second uses the A39 path cache from [extract.py](extract.py) to verify the release indexes, leadership counts by level and input stratum, paired transitions and bootstrap intervals. The last writes a fresh aggregate table.

```sh
python -B postchoice_stats.py
python -B postchoice_stats.py --cache CACHE
python -B postchoice_stats.py --cache CACHE --out rebuild
```
