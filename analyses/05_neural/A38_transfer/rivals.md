# Does input favoring a rival track choices of that rival?

**Within matched conditions, early input tracked wrong choices more strongly in Wang than in people.** In the three-choice task the pooled Pearson correlation of early rival advantage with the frequency of choosing that rival was 0.432 in Wang and 0.020 in people. In the four-choice task the corresponding values were 0.210 and 0.066. Both models were fitted to the behavioral data. These associations cannot establish which evidence people actually used.

## Directional comparisons

For each image and each incorrect alternative, we integrated the expected input rate to that alternative and subtracted the integral for the target. Positive differences favor the rival. Both integrals run from 66.7 ms up to the stated boundary, including partial bins. An absent input contributes zero expected events. The common early cutoff of 101.7 ms preceded every recorded Wang commitment. The 566.7 ms endpoint describes the full stimulus, including evidence that may have arrived after a decision. Human and simulation clocks were not aligned trial by trial.

| Task | Population | Early raw r | Early centered r | Full raw r | Full centered r |
|---|---|---:|---:|---:|---:|
| Three choices | Human | 0.109 | 0.020 | 0.155 | 0.027 |
| Three choices | Wang | 0.434 | 0.432 | 0.599 | 0.607 |
| Four choices | Human | 0.168 | 0.066 | 0.342 | 0.187 |
| Four choices | Wang | 0.221 | 0.210 | 0.286 | 0.292 |

Each response measure is the proportion choosing that particular rival among all eligible presentations of the image. Unresolved Wang paths remain in the denominator. A human estimate uses 19–20 or 18–20 eligible observers per image, and a Wang estimate uses the ten recorded repeats. One image contributes one estimate per rival. This gives 1,080 or 2,160 image–rival rows from 540 or 720 images. Each of the six or twelve ordered category pairs spans 180 images. No person is duplicated across circuit repeats.

For centered estimates, we subtracted the mean across 36 images separately for each target, named rival and replacement level, for both input and choice frequency. We computed Pearson correlations on exactly the same rows before and after centering. The pooled correlations use all rows together. They are not averages of pairwise correlations. The large reduction after centering in human data indicates that differences between groups contribute to the raw association.

**Direction matters.** For cup images with pear as the rival, centered early correlations were 0.253 in humans and 0.597 in Wang. For pear images with cup as the rival they were 0.210 and −0.003. These examples were selected after inspection and do not constitute independent tests.

## How stable is the early association?

| Task | Population | Early centered r | 95% resampling range | Leave-one-object-out range |
|---|---|---:|---:|---:|
| Three choices | Human | 0.020 | −0.014 to 0.046 | 0.002 to 0.037 |
| Three choices | Wang | 0.432 | 0.426 to 0.433 | 0.415 to 0.447 |
| Four choices | Human | 0.066 | 0.038 to 0.074 | 0.055 to 0.071 |
| Four choices | Wang | 0.210 | 0.203 to 0.213 | 0.180 to 0.218 |

The columns `lower95` and `upper95` give the 2.5th and 97.5th percentiles across 10,000 independent whole-observer or whole-repeat bootstrap draws, holding images, screens and the trained network fixed. Each draw reused the same weights for all images, rivals and levels, recomputed image fractions and centered again. The seed was 38045 plus ten times the number of alternatives, plus one for Wang. Resampling adds variability to estimated frequencies and may attenuate correlations. Some percentile ranges, especially for full-window human data, exclude the original estimate. Treat them as sensitivity descriptions. They do not test the difference between people and Wang.

A separate check omitted all views and levels of one object at a time, re-estimating the group means each time. Images contribute multiple rival rows and share objects, schedules and observers. Neither the row count nor the number of repeated paths is a count of independent replications.

The [aggregated plot data](files/rival_bins.csv) use deciles of the input difference, after centering when indicated. Midranks keep ties together after rounding the input to twelve decimal places. Each point gives the mean input and mean response across image–rival rows. The centered response scale is percentage points. All reported correlations use the unbinned data.

## Checks and interpretation

The code checks the recorded visual index, source identity, category, visual response code, replacement level and correctness. It verifies all human counts against [A36](../../01_behavior/A36_human/files/choices.csv) and all human, Wang and unresolved totals against [A37](../A37_vision/files/option_shares.csv). The checks use names and visual codes to accommodate the differing task codes for car and cow.

The [A24 audit](../../06_audits/A24_order/order.md) identified possible within-category exchanges of three-choice images on worksheet-based schedules. Excluding the one observer with conflicting schedule metadata raised the early centered human correlation from 0.020 to 0.031. This check leaves uncertainty about other worksheet assignments. Human choices also informed [candidate selection](../../06_audits/A26_selection/vision.md), so the fitted input cannot serve as an independent validation sample.

The [A15 benchmark](../A15_rivals/analysis.md) used a different statistic. It normalized each image’s full-window integrated inputs by their total, subtracted the target share from the rival share, centered within target, rival and level, and then computed a Spearman correlation with centered Wang choice fractions. We reproduced every archived row, both point estimates and the original 1,500 whole-object bootstrap intervals with the original unstratified sampling and seeds. Results were 0.515 [0.475, 0.573] and 0.318 [0.271, 0.395]. The new Pearson analysis retains absolute input magnitude, including zero early inputs.

[Ordered pairs and sensitivity](files/rival_association.csv) · [A15 replication](files/rival_reference.csv) · [Analysis code](rivals.py)
