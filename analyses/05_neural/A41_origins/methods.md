# How to reconstruct and interpret the error analysis

[Results](README.md) · [Choice scores](scores.md) · [Departure time](timeparts.md) · [Confidence](confidence.md) · [All files](analysis.md)

## Units and alignment

A41 describes the final [R10 archive](../../../publication/r10/README.md). The three-choice task has 29 objects and 540 images. The four-choice task has 39 objects and 720 images. Each target category by foreground replacement level contains 36 images. A path is one recorded Wang repeat for one image. Each image has a single Conv3 response, a single schedule and ten downstream repeats. A wrong decision is a resolved path choosing a rival. Accuracy uses all 360 paths per condition. Timeouts are separate from wrong decisions and have no chosen option or crossing time.

[trace.py](trace.py) uses the A40 task loader to match eligible responses by image and to check model accuracy. It checks label order, replacement, image index, repeat, crossing time and choice against the frozen arrays. The pair of image and repeat spans each Cartesian product once. [A38](../A38_transfer/methods.md) supplies the verified rate schedules, [A39](../A39_wang/methods.md) supplies spike totals and the [native replay](../A39_wang/reader.md) identifies the first qualifying decision. Both underlying extractions check the source batches. The reconstruction compares each condition with A37–A40 and checks that every native winner matches the recorded choice.

## Time and leaders

Times are on the 0.1 ms circuit grid. Sensory delivery covers [66.7, 566.7) ms. Each of 30 delivery bins uses the matching prefix of first events among selected memberships. Shared sites contribute to every pool to which they belong. The latest count at time t is the prefix for the last bin with a strictly positive overlap with [66.7, t). At a bin edge we use the bin just completed. A bin can have positive duration and zero new events. After offset the final prefix and dose remain fixed.

For bin b and option j the allocation is the softmax of cumulative counts. The expected input by t equals the sum of rate times elapsed bin duration in seconds. We also reconstruct normalized shares by multiplying each allocation by the sum of new memberships times the elapsed fraction of its bin. The fixed task gain cancels after normalization. This check explains how the current count leader can differ from the accumulated leader. Each input measure refers to expected events per source. The native spike totals are observed circuit activity.

The diagnostic spike window is the trailing 50 ms including the observation tick. All pools within a task have equal size. Integer ties stay tied. Positive vectors use a tie tolerance of 10⁻¹² of total mass between the largest two entries. A zero vector has no leader. The score analysis uses uniform named choices for silent count and dose vectors at early times. It preserves ties as shares. The leader analysis leaves silence and ties unmatched.

The common observations at 90.7 and 101.7 ms precede every recorded choice. The later observation may overlap a four-choice dwell. The actual native windows are 20 and 195 ms, with required dwell of 0 and 12 ms, respectively. A41 compares several window lengths at the original crossing. It never reselects a crossing. A missing time uses input offset only to compute complete delivery. No timeout enters a choice-time comparison as a resolved response.

## Two ways to group the errors

1. The four columns in [origins_cells](files/origins_cells.csv) are mutually exclusive. At decision compare the chosen rival with the 50 ms leader first. A mismatch or tie gives `native_only`. Otherwise test the integrated leader. A mismatch gives `from_pool`. When both leaders match, failure of the count to match gives `from_input`. A three-way match gives `all_match`. The names mark the consecutive matches ending at choice. A prior signal can still match outside that sequence. These groups say nothing about the first moment a rival took the lead.
2. The [history groups](files/rival_history.csv) condition first on whether cumulative input favors the chosen rival. When it does, the current count leader defines `count_target`, `count_chosen` or `other_or_tie`. The remaining errors form `input_not_chosen`. The count-target group can include a spike mismatch. It overlaps the first classification. The [joint table](files/sequences.csv) retains the chosen rival, target, other, tie and silent states wherever observed.

For a target-leading count, the age is the elapsed delivery time since the start of its last uninterrupted run through the current prefix. We cap the interval at offset. The recent input fraction is the fraction of expected dose delivered during that run, averaged over paths. This includes partial bins. Counts can lead when a bin is silent. See `active_bin` and `beyond_offset` in the history table.

The [follow-up table](files/followup.csv) compares two groups with the same kind of integrated leader, namely the chosen rival. We sample every 5 ms from the decision through +100 ms. The new input integrates only the interval starting at decision. There is no new input at lag zero. Every point uses the same set of paths within a group. We check the final integral against A39 and preserve the original choice. A later target lead includes paths already leading in the diagnostic window at decision.

The [overlap analysis](files/overlap.csv) uses only images with at least one error in each of those two groups. Each group contributes its mean across relevant repeats on that image. The paired difference then weights these images equally. The comparison has 25 vs 79 paths across 13 images from 11 objects and 61 vs 81 paths across 17 images from 10 objects. Either group can contain different named rivals. The full-input target indicator is identical by construction for a shared image. Its zero difference provides a check on the pairing. Eligibility for the comparison is itself outcome dependent.

## Accuracy and choice scoring

Let h be the human target fraction on the image and H the pooled human target fraction within its condition. For a path let C, E and U indicate correct, wrong and unresolved. They sum to one. [account.py](account.py) averages the following identity and expresses it in percentage points.

$$
C-H=(h-H)+C(1-h)-Eh-Uh.
$$

The first term adjusts for unequal eligible trial counts. The second is the expected advantage on correct choices. Split the third by the four disjoint groups above. The final term is the expected loss on missing decisions. In [human_balance](files/human_balance.csv) the four group columns and `unresolved` are signed, while `rival_loss` and `timeout_loss` report positive magnitudes. The same-rival comparison replaces h with the observed fraction choosing Wang’s rival. Its denominator in `human_same_error_pp` is all paths. [Outcome support](files/outcome_support.csv) uses paths of the specified outcome only.

A second identity tracks target shares. Start at H and replace it successively with final selected count share, full input share, full input share with timeouts set to zero, input share through choice, 50 ms spike share, native spike share and observed correctness. After the timeout step every subsequent timeout share stays zero. The seven signed changes sum to the same gap. Their order is explicit. Reordering the substitutions redistributes intermediate differences. This accounting has no intervention or causal interpretation.

The [score analysis](scores.md) compares distributions across all named alternatives and the timeout coordinate. It averages path vectors within image before scoring against each human choice, then averages equally across images. In particular, averaging ten one-hot vectors yields the empirical choice frequencies. For the choice-time comparison each unresolved path contributes one unit to timeout at every stage. Fixed-time panels retain all paths, with a separate matched-omission control. Endpoint allocation uses the full softmax of the available counts even when the current bin has no new activity.

## Reading the 35-condition table

The [integrated table](files/integrated_cells.csv) begins with A40 trial counts, path coverage and paired behavioral estimates. All gaps use Wang minus human. Conditions carry equal weight when summarizing a task. Column blocks follow the analysis sequence.

| Columns | Meaning |
|---|---|
| n_objects through full_target_share_pct | A37 object count, sites active by bin five in percent, full input target percentage |
| early_target_minus_best, mean_exposure_pct | A38 expected target events minus strongest rival over the first 35 ms, then mean percent of full input delivered by crossing on resolved paths |
| errors through errors_post_target | Numbers of wrong paths, subsets at decision and later target leads |
| at_floor through mean_extra_wait_gap_ms | A39 paths at the earliest allowed time, missing decisions by criterion and mean waits |
| count_gap through hard_choice | Seven signed changes in target share in percentage points |
| weighting through timeout_loss | Independent pairing with the same image’s human responses in percentage points |
| brier_counts through brier_choice | Equal-image scores at observed choice, including omission mass |
| floor_ms through complete_gap_ms | Departure minimum, three absolute-error terms and two alternative weighting schemes |
| confidence_mixture through confidence_error_scores | C1 contributions in confidence points |

[Timing](timeparts.md) preserves the fitted departure offsets, separates stages of waiting and compares different sets of resolved images. [Confidence](confidence.md) uses the frozen mapping, preserves participant weighting on human scores and checks the C1 screen. A blank value in a CSV indicates an undefined or inapplicable statistic. A zero is an observed or derived value.

## Uncertainty and limits

For [object checks](files/object_checks.csv) we drew the original number of objects with replacement within each category 10,000 times using seeds 41013 and 41014. An object retains all its views, replacement levels and repeats. The statistic is the ratio of pooled path counts in each draw. The same draw gives both terms in a contrast. The overlap analysis instead weights eligible images equally within a draw. We report valid draw counts and 2.5th and 97.5th percentiles. Omit-one-object ranges remove one object from the pooled statistic in turn. Intervals are pointwise and descriptive. The separate score, timing and confidence analyses document their own resampling units.

Responses influenced [candidate screening](../../06_audits/A26_selection/vision.md) and [visual pool selection](../../../research/r10_review/conv3_selection_losses.md). Evaluation objects also appeared in training through other views. The [three-choice schedule uncertainty](../../06_audits/A24_order/order.md) limits human image comparisons. Human assignment has no effect on the within-model leader counts. The tenth three-choice repeat fell below its C1 coverage guard and remains included. Category examples and high-score cutoffs are exploratory. No result establishes generalization, necessity of recurrence, the effect of changing the reader or a biological cause of human errors.

## Reproduction

Run from this folder in the repository with Python 3.13, assertions enabled and Arial regular and bold available. The first group needs only public files. It validates the archived tables and draws the charts again.

```sh
python -m pip install -r requirements.txt
python -B verify.py --artwork
python -B plots.py --source files --out rendered
python -B report.py --source rendered --out rendered/origins.pdf
```

For a full rebuild, replace ASSETS with the parent of the extracted final 3class and 4class releases including raw batches. INPUT holds authorized behavioral_3class_DT3_C1.csv and behavioral_4class_DT3_C1.csv. Use private folders outside the repository for VISUAL, CACHE and temporary audits. No per-image cache, trial record or original stimulus is included. Use an empty output directory. Build the combined table last.

```sh
python -B ../A38_transfer/transfer.py --assets ASSETS --local-cache VISUAL --out audit38
python -B ../A39_wang/extract.py --assets ASSETS --cache CACHE --out audit39
python -B trace.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
python -B scores.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
python -B timeparts.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
python -B confidence.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
python -B account.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
python -B plots.py --source rebuild --out rebuild
python -B report.py --source rebuild --out rebuild/origins.pdf
python -B verify.py --source rebuild --artwork
```

All eight figure PDFs have a native size of **173.8 × 164 mm**. The A4 report embeds each at that size. The SVG masters preserve editable text. Each vector PDF uses embedded Arial, 9 pt axis titles, 8 pt ticks and 10.5 pt panel letters. Recheck the rendered labels if the manuscript placement changes. We inspected all eight pages, tested the fonts and vector contents, and compared the SHA-256 hashes of all 28 CSVs, 16 figure files and the report across two builds.
