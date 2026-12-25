# Which alternatives did people and Wang choose when they erred?

These exploratory analyses use only the screened observations and the ten frozen R10 repeats. They describe the fitted sample. The original accuracy criterion still treats a timeout as incorrect. A timeout has no named rival, so it contributes to neither conditional distribution below.

## Two comparisons with distinct denominators

| Measure | Three choices | Four choices |
|---|---:|---:|
| Screened human trials | 10,785 | 14,324 |
| All Wang paths | 5,400 | 7,200 |
| Wang timeouts | 147 | 256 |
| Human errors naming a rival | 4,528 | 2,298 |
| Wang errors naming a rival | 1,914 | 941 |
| Conditions with a named error from both sources | 15/15 | 20/20 |
| Mean conditional total variation, percentage points | 14.47 | 48.24 |
| Images with at least one human error | 538/540 | 524/720 |
| Images with at least one Wang error | 221/540 | 124/720 |
| Images with errors from both sources | 219/540 | 113/720 |
| Distinct objects represented in shared images | 28/29 | 28/39 |
| Human errors on those images | 1,954 | 723 |
| Wang errors on those images | 1,894 | 836 |
| Expected agreement on a matched image | 49.32% | 36.64% |
| Expected agreement after within-condition permutation | 49.58% | 31.89% |
| Difference, percentage points [95% bootstrap interval] | −0.25 [−4.31, 3.35] | +4.75 [−1.94, 9.32] |

Differences use unrounded probabilities. No observer was paired with a particular model repeat. The human and model responses need only share an image, and a human error need not have a corresponding error in a particular simulation.

### Rival choice within a condition

For each target category and replacement level, pool all named errors separately for humans and Wang. Divide each rival count by the total number of named errors from that source in that condition. The conditional total variation in percentage points is 50 times the sum of absolute differences between those probability vectors. Zero means identical distributions and 100 means disjoint distributions. The task mean gives each condition equal weight. This metric describes where the errors went. Accuracy and omission rates quantify how often errors and omissions occurred.

At 80% replacement, horse accounted for 191 of 353 human errors on three-choice cow images and 55 of 109 Wang errors. The conditional distance was only 3.65 points despite the 18.75-point accuracy difference. On four-choice pear images from 68% to 86% replacement, people chose cup on 283 of 378 errors. Wang never chose cup on its 214 errors. At 92%, the corresponding counts were 113/269 and 28/151. These examples were selected after inspecting the results.

The four-choice distance is sensitive to sparsity. In three conditions, a single image accounted for every Wang error. Requiring at least two images with errors from each source retained 17 conditions (45.01 points). Requiring five retained 10 conditions (36.27 points). Both cutoffs retained all 15 three-choice conditions (14.47 points). The restrictions change condition composition. Neither these checks nor a comparison of the two task means isolates the effect of choice count. The tasks differed in targets, number of rivals, error rates and model settings.

### Rival agreement on an individual image

Include images with at least one named error from each source. For image i in condition c, let h_i and w_i denote the two conditional rival probability vectors. Their dot product is the probability that independent draws from the two observed error distributions name the same rival. Average the dot products equally over eligible images. Compute the permutation reference within each condition on this same set of images. It is the dot product of the mean human vector and the mean Wang vector, weighted by the number of eligible images in that condition. This is the exact expectation under uniform permutation of the Wang image profiles within condition, including fixed points. It preserves each source's mean conditional rival frequencies and removes the specific pairing of images in expectation. There is no simulation of a null distribution.

Compute matched minus expected agreement in percentage points. Each eligible image has equal weight across the task. A cell with no eligible image cannot contribute. A cell with just one eligible image contributes zero difference because the only possible alignment is the observed one. In four choices, two cells had no eligible image and three had one. Excluding singletons left 110 images and a difference of +4.88 points. Requiring at least two errors from each source on an image left 204 and 91 images and differences of −0.91 and +3.40 points. The comparisons concern the selected images where both sources made mistakes, and cannot assess whether they erred on the same images across the full experiment.

### Uncertainty and data quality

Each task used 10,000 bootstrap draws. For each draw, independently resample whole observers, whole simulation repeats and object identities with replacement, preserving the original number of each. Stratify object sampling by target, share object weights across sources, and retain all views and replacement levels of each selected object. Recompute the image error distributions, eligibility, matched agreement and within-condition reference on every draw. Identical sampled copies of an object have their corresponding multiplicity. Report pointwise 2.5th and 97.5th percentiles of the paired difference. All 10,000 draws yielded defined image agreement estimates in each task. These draws assess sensitivity to sampling in the fitted data. They do not repeat model selection or establish generalization. Neither interval rules out zero or establishes equivalence.

With images fixed and only observers and repeats resampled, the four-choice difference interval was [0.80, 7.35] points. With objects alone resampled it was [−0.14, 8.70]. The apparent advantage thus depends on the sampling target. For the descriptive conditional total variation, a draw is valid only when *all* cells have named errors from both sources. Only 2,320 of 10,000 crossed draws in four choices were complete, compared with 9,999 in three choices. The TV resampling summaries are diagnostic percentiles among complete draws, unsuitable for claims about unconditional population distances. Empirical distances can be inflated by sparse samples.

The three-choice image comparison assumes the archived presentation schedules. One participant had conflicting schedule metadata. Excluding this participant left 10,245 trials and 218 images with errors on both sides, with 49.17% matched agreement against 49.51% expected, a difference of −0.34 points [−4.25, 3.54]. This check cannot exclude image swaps within categories in the other schedules. A match of recorded filenames and codes to the archived reference verifies consistency with the available metadata only.

## Files and reproduction

- rival_rivals.csv gives category-specific rival counts and conditional shares. rival_cells.csv gives all 35 condition estimates and coverage, as well as separate three-choice sensitivity rows. Filter schedule to all for primary descriptive summaries.
- rival_summary.csv gives task-level metrics. rival_bootstrap.csv distinguishes crossed, units (observers and repeats only) and objects (objects only) sampling schemes. A blank indicates an undefined estimate, never an imputed zero.
- rival_support_checks.csv varies image eligibility and the minimum shared images per cell. rival_tv_checks.csv gives condition-level restrictions on the total error count, distinct images with errors in each source, or jointly eligible images.
- rival_analysis.py verifies all archived target, response and level codes against the public reference and checks 160 response counts per source against A40. It also evaluates the full matrix of cross-image profile pairings for each supported cell and checks the diagonal and grand means against the matched and permutation expectations. Input hashes and software versions are in rival_verification.json.
- rival_figure.py rebuilds the complete figure from aggregate CSVs. The two analysis scripts require protected inputs. The public tables contain aggregate results.
- rival_stages.csv traces each named competitor among model errors, separating leadership among rivals from leadership across all categories. The early time is 101.7 ms. The later time depends on each commitment. Tied or silent signals have no unique leader.
- pear_check.csv separates named errors, all resolved choices and model errors on shared-error images. Human counts refer to the distinct images in each subset. The pear example was selected after inspection.

### Reproduction

From this directory, run the following commands. The figure needs only the included tables, pandas, NumPy, Matplotlib and installed Arial regular and bold fonts. The original analysis used Python 3.13, NumPy 2.5.5, pandas 3.0.1 and Matplotlib 3.11.2.

```sh
python -B rival_figure.py --out rebuilt
python -B rival_analysis.py --human INPUT --out rebuilt
python -B trace_rivals.py --data INPUT --cache BUNDLE --out rebuilt
```

INPUT contains the authorized screened DT3/C1 exports used by [A40](../A40_fit/methods.md). Use the same participant order for exact seeded bootstrap reproduction. BUNDLE contains the visual/ and cache/ directories described in [A41](../../05_neural/A41_origins/methods.md). The first line can run independently. To plot regenerated estimates, pass `--data rebuilt` to the first command after the second completes. The trace reuses the archived human choices, sensory inputs and population summaries. It checks error counts against A41. No simulation or refitting is required.

## Figure specification and suggested caption

**Rival choices differed by target and by image.** (A) Total variation between human and Wang distributions over wrong alternatives, conditional on a named error in each target and replacement condition. (B) Percentage of four-choice pear errors assigned to cup. (C) Mean probability of selecting the same wrong alternative on a shared image minus the expected probability under random alignment within condition. Bars show pointwise 95% bootstrap intervals from resampling objects, participants and repeats. The dashed line marks zero difference. Distances in A and differences in C are expressed in percentage points (pp).

The intended placement is **173.8 × 100.0 mm**. The PDF is vector artwork with embedded Arial and Arial Bold. The SVG retains editable text. The axis titles use 9 pt, tick labels 8 pt, panel letters 10.5 pt bold and behavior curves 1.05 pt. The figure was rendered with Poppler and inspected at print dimensions.
