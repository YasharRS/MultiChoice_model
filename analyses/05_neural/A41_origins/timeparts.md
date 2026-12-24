# Where did the departure-time discrepancies arise?

[Overview](README.md) · [All 35 conditions](files/timeparts_cells.csv) · [Task and level summaries](files/timeparts_summary.csv) · [Code](timeparts.py)

The three-choice model’s departure time barely changed across easier conditions because many responses occurred at the first permitted time. In four choices, most of the slowdown came from waiting for the leading population to reach the rate threshold. The four-choice mismatch at 92% replacement also depended strongly on how images with few model responses were weighted.

## From a population crossing to a behavioral departure

We use the [frozen behavioral mapping](../../01_behavior/A40_fit/methods.md) and [native reader audit](../A39_wang/reader.md). Human time measures first cursor departure. Wang time adds the fitted offset to circuit time relative to 50 ms. Timeouts have no recorded departure. We pool valid observations separately within each condition, then average the condition estimates equally.

| Component in ms | Three choices | Four choices |
|---|---:|---:|
| Gate minus 50 ms | 64.70 | 0.00 |
| Fitted offset | 598.14 | 404.84 |
| Required dwell | 0.00 | 12.00 |
| Algebraic minimum departure, sum of the first three rows | 662.84 | 416.84 |
| Mean wait from gate to first rate crossing | 0.00 | 130.55 |
| Additional wait for simultaneous rate and gap | 15.31 | 0.03 |
| Delay before the first successful run following failed attempts | 0.00 | 0.85 |
| Mean model departure | 678.15 | 548.28 |
| Mean human departure | 678.49 | 533.56 |
| Mean difference, Wang minus human | −0.34 | +14.72 |

The minimum plus the three waits recovers each model cell mean. These intervals are successive portions of the same path. Their interpretation depends on testing rate first. They do not identify independent effects of changing the reader. The four-choice minimum is a lower bound under the rule. The earliest observed departure was 457.74 ms.

**Why the three-choice mean looks close.** The mean absolute error (MAE) of 48.20 ms partitions into 20.63 ms imposed by the minimum time, another 3.30 ms of late departures and 24.27 ms of early departures. With four choices the corresponding parts were 0.00, 23.94 and 9.23 ms of a 33.17 ms MAE. For each condition, the minimum contribution is the positive part of the floor minus the human mean. Additional lateness is the positive part of the model minus human mean less the minimum contribution. Earliness is the positive part of the opposite gap. This accounting uses the fitted mapping unchanged and makes no claim that a new model could attain the lower bound.

**What changed from 68% to 92%.** Human departures slowed by 171.89 and 168.67 ms. The three-choice circuit slowed by 46.25 ms, all in the wait for separation. The four-choice change of 122.16 ms comprised 119.18 ms of waiting for rate, 0.05 ms of additional waiting for the joint criterion and 2.93 ms of retry delay. Fixed offsets and required dwell cancel in these changes. Using the frozen estimates, Wang undershot the human changes by 125.64 and 46.52 ms. The [A40 intervals](../../01_behavior/A40_fit/files/changes.csv) for Wang minus human are [−207.11, −55.48] and [−111.82, 7.95] ms for fixed images.

## Why the image weights matter

At 92% replacement in the four-choice task, 1,229 of 1,440 paths yielded a choice. Nine of 144 images had no response. The primary departure gap was −9.14 ms. Giving each of the 135 matched images equal weight within its category changed that gap to +37.62 ms. Restricting to the 90 images with observations from all 20 people and decisions from every one of ten repeats gave −26.49 ms. These selections ask different questions.

The increase of 46.76 ms from the primary to the equal-image estimate partitions exactly. The change on the human side contributed +0.51 ms. The Wang change contributed +22.26 ms from the part of circuit time through 566.7 ms and +23.98 ms from the time beyond this boundary. Only 36 choices in these conditions came after 566.7 ms. A slow response to an image with few decisions receives more weight when we first average within that image. At cow 92% this weighting changed the gap from −9.60 to +89.40 ms.

- The primary Wang mean weights each image by its number of resolved paths. For matched images, the shift from this mean to the equal-image mean equals minus the population covariance of the image mean time and response count divided by the mean response count.
- To separate the two times, we split each recorded crossing into time through the end of input and any positive excess beyond that boundary. The same identity holds for each part. The signed human component is the original human mean minus the human mean over matched images, each weighted equally. The three reweighting terms add to the matched minus primary gap.
- The summary row for 92 minus 68 compares the two levels using their own eligible sets. It can differ from the [paired comparison](files/timeparts_paired.csv) below, which retains the same source view at both levels. The paired analysis requires eligibility at both levels and gives each retained view equal weight within its category. It does not impute missing responses or guarantee the same responding repeats for the two versions.

| Choices | Requirement at both levels | View pairs | Human change (ms) | Wang change (ms) | Difference [95% object interval] (ms) |
|---|---|---:|---:|---:|---:|
| 3 | Available | 104 | 172.65 | 60.43 | −112.22 [−145.91, −75.93] |
| 3 | Complete | 77 | 164.81 | 25.35 | −139.46 [−168.96, −109.94] |
| 4 | Available | 135 | 170.98 | 170.62 | −0.36 [−49.10, 64.94] |
| 4 | Complete | 89 | 159.40 | 94.15 | −65.25 [−94.08, −36.91] |

The three-choice shortfall persisted in both selections. The four-choice comparison was sensitive to coverage and the selected views. In particular, a near-zero average change difference on the available views does not establish agreement for each image.

## Early evidence and image timing

The [image slopes](files/timeparts_slopes.csv) use a fixed 101.7 ms boundary, 35 ms after delivery began and before any response. We centered each timing measure and feature within the same target category and replacement level. Each row uses one feature at a time. The values describe a difference in timing for one pooled within-condition standard deviation of that feature. Negative values mean that greater feature values tracked earlier departure. The final column measures how much steeper the timing relationship was in Wang relative to humans. Because predictors overlap, their slopes must not be added together.

| Choices | Early feature | Human (ms) | Wang (ms) | Wang minus human [95% object interval] (ms) |
|---|---|---:|---:|---:|
| 3 | Initial silence | +10.47 | +11.21 | +0.74 [−11.27, 11.74] |
| 3 | Conv3 memberships | −6.09 | −18.57 | −12.48 [−22.90, 1.38] |
| 3 | Delivered input | −2.12 | −11.21 | −9.09 [−19.52, 4.78] |
| 3 | Leading pool rate | +6.15 | −4.62 | −10.76 [−17.80, −2.19] |
| 3 | Lead over runner-up | +6.61 | −4.44 | −11.04 [−17.92, −2.75] |
| 4 | Initial silence | +1.96 | +14.61 | +12.64 [0.94, 22.57] |
| 4 | Conv3 memberships | −9.24 | −33.73 | −24.49 [−35.07, −9.05] |
| 4 | Delivered input | −5.48 | −24.96 | −19.48 [−29.71, −5.90] |
| 4 | Leading pool rate | −3.63 | −10.24 | −6.61 [−12.38, 0.47] |
| 4 | Lead over runner-up | −3.43 | −9.68 | −6.25 [−11.65, 0.50] |

The available sample includes 536 and 710 matched images, each weighted equally. Using complete images (495 and 616), the four-choice delivered-input slope difference was −13.60 [−24.43, −0.37] ms. At 90.7 ms, before any winning dwell began, the available-image estimate was −15.06 [−25.09, −3.25] ms. The complete-image estimate at this earlier boundary was −10.67 [−21.49, 1.84] ms. Coverage and boundary both matter.

We also compared [repeats of the same image](files/timeparts_repeats.csv), holding the sensory schedule fixed. Among images with at least two responses, the 101.7 ms leading-rate slope was −0.07 [−0.22, 0.08] ms for three choices and −1.20 [−1.61, −0.84] ms for four. The standard deviation for this comparison is the rate variation within images, considerably smaller than the variation across images. Equal times remain in the analysis. Only 219 of 533 eligible three-choice images showed any time variation, compared with 706 of 706 for four choices. No person is paired with a particular simulated repeat.

### Definitions and uncertainty

Initial silence is the interval before any positive scheduled input, capped at the early boundary. The membership count includes all new selected Conv3 events in delivery bins that have started. It includes the full count defining the partially delivered third bin at 101.7 ms. Delivered input sums scheduled rates times actual exposure in seconds across options. It counts expected events per sensory source. The population maximum and gap use integer spikes in the common trailing 50 ms window, converted to rates per neuron. We compute each feature on every repeat before averaging over all ten repeats per image. Timing averages use only recorded departures. The features reflect the [A38 delivery schedule](../A38_transfer/methods.md) and [A39 sampling convention](../A39_wang/methods.md).

For each image comparison, we divide the pooled centered feature–time covariance by the population standard deviation of the centered feature. For the repeat comparison we center both signals within each image over resolved paths and give paths equal weight. Object intervals are pointwise percentiles from 4,000 draws with replacement within category, seeds 41033 and 41034. The draws use the full object list and retain available data from each sampled object. Each draw recomputes the means and scaling. Participants, repeat paths, model and eligibility masks remain fixed. The analyses are exploratory and conditional on the recorded fits. The [three-choice image assignment uncertainty](../../01_behavior/A40_fit/images.md) also applies here.

### Reproduction

Run from this folder with the two authorized screened human exports in INPUT, the A38 local cache in VISUAL and the A39 task caches in CACHE. No individual records are exported.

```sh
python -B timeparts.py --data-dir INPUT --visual VISUAL --cache CACHE --out rebuild
```
