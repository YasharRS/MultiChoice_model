# Do two groups of observers name the same wrong alternative more often than observers and Wang?

- ID | A48
- Status | Reported
- Context | Split-half benchmark for A45 on common error images

## Analysis

We split the 20 observers in each task into two groups of ten 4,096 times. Each comparison used images with at least one named error in both groups and in the ten Wang repeats. We estimated the probability of naming the same rival and subtracted the expected agreement for random image pairings within each target and degradation level.

## Finding

With four choices, raw human-human agreement averaged 48.09% and human-Wang agreement 34.62%. The respective references were 43.90% and 31.50%. The difference in excess agreement was 1.07 percentage points (object resampling range -2.96 to 5.41). With three choices the difference was 1.50 points (-1.48 to 4.09). The four-choice raw difference largely reflected the groups' different rival preferences within conditions.

## Limits

On average only 204.6 of 540 and 91.6 of 720 images qualified. The object resampling ranges condition on the observed cohort and frozen repeats. These comparisons neither establish equivalence nor estimate performance on new observers. Random partitions reuse the same observations.

## Evidence

- [Analysis and interpretation](<README.md>)
- [Shared and human-only image sets](<files/agreement.csv>)
- [Object, split, observer and repeat sensitivity](<files/sensitivity.csv>)
- [Reproduction script](<agreement.py>)
- [Independent numerical checks](<check.py>)
- [Original comparison using all observers](<../A45_rivals/analysis.md>)
