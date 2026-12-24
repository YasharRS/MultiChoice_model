# Conv3 activity and similarity before population selection

**Every object showed fewer active sites and later mean onset at 92% than at 68% replacement.** The peak of the first-event distribution stayed in the same bin. This distinction matters when interpreting a later average response.

## First events across 35 conditions

The frozen Conv3 arrays cover 540 and 720 images. At each of 90,000 sites (400 channels × 15 × 15 positions), the archive records the first event in bins 1–30 or zero for silence. Each stimulus contributes one representation independent of the ten downstream simulation repeats. For each image, we counted the fraction of sites active by each bin, the fraction newly active and the mean first-event bin among sites that responded by bin 30. We averaged image measures within object and then weighted objects equally. The ten overall profiles reproduced [A35](../A35_activation/analysis.md) to within 10⁻¹⁰.

| Measure from 68% to 92% | Three choices | Four choices |
|---|---:|---:|
| Active by bin 5 | 46.20% → 17.94% | 58.89% → 35.22% |
| Active by bin 30 | 68.19% → 46.90% | 76.08% → 65.64% |
| Silent throughout | 31.81% → 53.10% | 23.92% → 34.36% |
| Mean first bin among responders | 5.69 → 11.66 | 4.82 → 8.03 |
| Peak fraction newly active | 13.96% → 6.28% | 17.44% → 11.65% |
| Bin of that peak at all five levels | 4 | 3 |

The same 108 and 144 source views occurred at all five levels. All 29 and 39 objects showed a decrease in activity at both bin 5 and bin 30 and an increase in mean first bin. Omitting one object at a time gave decreases of 27.56–28.75 and 22.95–24.13 percentage points in bin-5 activity. These ranges describe sensitivity to observed objects. Because the responding sites can change, the mean onset differences do not demonstrate that individual sites all slowed. Visual bins and downstream circuit time have separate definitions.

[Profiles and silence](files/representation_profile.csv) · [First events in all 30 bins](files/representation_time.csv) · [Object sensitivity](files/representation_change.csv)

## What stays similar across views?

We compared distinct views at the same replacement level. The spatial representation is a binary vector of all 90,000 sites active by a given bin. The channel representation counts those sites separately for each of 400 channels, pooling over positions. We computed uncentered cosine similarity for every pair of nonzero vectors and averaged over view pairs within an object pair. We then gave eligible object pairs equal weight. Within-object comparisons give each object equal weight and require at least two usable views. One four-choice object had only one source view.

| Spatial cosine at bin 5 | Three choices, 68% → 92% | Four choices, 68% → 92% |
|---|---:|---:|
| Different views of the same object | 0.697 → 0.347 | 0.836 → 0.619 |
| Different objects in the same category | 0.678 → 0.259 | 0.819 → 0.565 |
| Objects from different categories | 0.672 → 0.251 | 0.787 → 0.523 |

At these endpoints, spatial overlap decreased in all three comparisons. The within-category advantage over different categories was small in the three-choice task. Density and shared activity can drive raw cosine values, so a fall in similarity alone does not establish a loss of category information. At bin 5, five of 108 and one of 144 views at 92% lacked active sites and were excluded only from cosines. Every object still had a usable view. By bin 30, all views had events. The [similarity table](files/representation_similarity.csv) gives support by bin and relation.

## Does greater overlap coincide with more human confusions?

For each target and level, we matched cross-category cosine to [A36 response percentages](../../01_behavior/A36_human/files/choices.csv) among all eligible trials showing that target. We subtracted the rival mean separately from each metric within that target and level, then calculated Pearson correlations across the resulting 30 or 60 ordered rival entries. The top-rival count excludes ties for first place in either metric. The correlation keeps tied groups.

| Task | Representation | Bin 5, r | Bin 30, r | Same top rival at bin 5 | Same top rival at bin 30 |
|---|---|---:|---:|---:|---:|
| Three choices | Spatial | −0.498 | −0.331 | 7/14 | 5/14 |
| Three choices | Channel | −0.091 | −0.098 | 6/14 | 6/14 |
| Four choices | Spatial | −0.377 | −0.347 | 3/18 | 5/18 |
| Four choices | Channel | −0.599 | −0.520 | 3/18 | 1/18 |

For example, at 80% replacement with three choices, the bin-5 spatial cosine of cow with dog was 0.627 and with horse was 0.567. On cow trials, humans chose dog 22.50% of the time and horse 26.53%. The raw population geometry ranked the two alternatives in the opposite order from their human error frequencies.

These are exploratory descriptions. Cosine is symmetric and the human responses are directional. Pairs share objects, categories and observers. No independence test is appropriate for these pooled entries. These summaries do not test the task-selected populations, the timing of individual choices or the effect of recurrent competition.

[Matched category pairs](files/representation_pairs.csv) · [Centered correlations and top-rival agreement](files/representation_correspondence.csv)

## Reproduction

Run `python representation.py --assets ASSETS --out OUTPUT` with NumPy and the [R10 release](../../../publication/r10/README.md). ASSETS contains one subfolder per task with its archived `conv3_first_bin.npz`. The script checks release digests, array geometry, image coverage, source splits and A35. It uses no fitted reader or new model run.

We grouped views by the object stem in the registered source label. Evaluation views had zero exact matches in the training, validation or probe source lists. All 29 and 39 evaluation objects appeared through other views in those lists. This supports a claim about different views of familiar objects. Generalization to novel object identities remains untested.
