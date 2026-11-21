# Unit-coefficient Conv3 neurons for causal psychometric inputs

Completed study: **21 November 2026**, `causal_unit_psychometric_20261121_side01`.
Selected neurons, reproducible selection inputs, source code and generated input
capsules are frozen here. **Softmax remains enabled**, every selected neuron
contributes exactly **1**, bias is **0**, and Softmax temperature is **1**.
The spatial Conv3 units are selected directly, without additional spatial pooling.

The fitted quantity is the **integrated correct-option input share**, averaged
within each true-class × noise cell. These results describe input psychometrics;
this study generated no Wang decisions, DT or RT.

[Persian summary](README_FA.md) · [Reviewed plots and all 35 cells](report_fa.html)
· [Vector PDF](causal_unit_neuron_psychometrics.pdf)
· [Numerical results](report.json) · [All comparisons](comparison.csv)

## Selected neuron identities

| Task | Option | Selected memberships |
|---|---|---:|
| 3-class | cow | 89 |
| 3-class | dog | 112 |
| 3-class | horse | 159 |
| 4-class | car | 185 |
| 4-class | cow | 194 |
| 4-class | cup | 245 |
| 4-class | pear | 174 |

- Three-class: **360 memberships, 358 distinct physical neurons**;
  [CSV](3class/selected_neurons.csv), [JSON](3class/selected_pools.json),
  [machine-readable pools](3class/selected_pools.npz).
- Four-class: **798 memberships, 770 distinct physical neurons**;
  [CSV](4class/selected_neurons.csv), [JSON](4class/selected_pools.json),
  [machine-readable pools](4class/selected_pools.npz).

IDs, channels, rows and columns are zero-based. Conv3 has 400 feature maps of
15 × 15 spatial units, giving 90,000 candidates. For a physical ID `j`,
`channel = j // 225`, `row = (j % 225) // 15`, `column = j % 15`.
IDs do not repeat within an option pool. A physical neuron may project to more
than one option, explaining the difference between memberships and distinct
neurons. Each CSV row explicitly records `coefficient = 1`.

The same option pools are read simultaneously at every noise level.
The generator does not use the image's correct label or nominal noise level.

## Input psychometric results

MAE, RMSE and maximum errors below are **percentage points**. Pearson `r` is
computed across the **15 or 20 class × noise means**, not image by image.

| Quantity | 3-class: 540 images | 4-class: 720 images |
|---|---:|---:|
| Reselected unit-coefficient MAE | 0.003437672 | 0.068242183 |
| Reselected unit-coefficient RMSE | 0.004064552 | 0.218178934 |
| Maximum absolute cell error | 0.007736415 | 0.963476689 |
| Class × noise Pearson r | 0.9999999383 | 0.9998445456 |
| MAE after source-only Poisson sampling | 0.003420920 | 0.068279218 |
| Previous weighted causal reference MAE | 3.8084e-11 | 1.1949e-11 |
| Dropping old weights without reselection: MAE | 10.01596608 | 42.76072925 |
| Cells inside the human 95% resampling range | 15/15 | 20/20 |

The weighted reference retains the smaller numerical fitting error. Reselecting
the unit-coefficient pools recovers close agreement; simply deleting the old
weights does not. The largest remaining unit-coefficient discrepancy is **car,
68% noise**: human **98.611111%**, input share **97.647634%**.
Full results are in [class × noise comparison](class_noise_comparison.csv) and
[class-level errors](class_comparison.csv).

Human points are pooled correct responses / pooled retained valid responses
from 20 participants per task. Each model point averages 36 images. The noise
levels are 68%, 74%, 80%, 86% and 92%. All 540/720 images are fitting data.
Human uncertainty bounds preserve the original 4,096 participant-resampling
calculations. Interval containment is a descriptive comparison on this cohort.

## Selection objective and search

For image `i`, let `q_i` be the integrated input share of its correct option.
For each class × noise cell `g`, the objective is

```text
mean_g( (mean_{i in g}(q_i) - pooled_human_correct_fraction[g]) ** 2 )
```

Cells have equal weight. There is no image-choice loss, image-correlation loss,
DT/RT target, fitted continuous neuron coefficient, fitted intercept, fitted
temperature or division by an option pool's neuron count.

Eligible candidates are the frozen positive human-choice prefix-selective
spatial units plus previous same-option memberships. The frozen selectivity
cache supplies eligibility and seed rankings; the final optimization loss uses
only class × noise means. Previous continuous neuron weights are not used in
the unit readout or its seed rankings.

Six fixed starts use prefix-selectivity seeds of size 4/16/64, all previous
memberships with unit coefficients, a prefix-ranked previous subset, and a
fixed random prefix seed. The search scans exact effects of all eligible single
additions and selected removals. Swaps consider every selected removal and a
shortlist of 256 promising plus up to 64 seeded random unused additions per
option. The four-class amendment checks these swaps earlier when single-move
gains become small. See [registration](registration.json) and
[four-class amendment](registration_v2.json).

The minimum recorded MSE selects **start 2 for 3-class** and **start 3 for
4-class**. All six completed checkpoints per task are included. This is the
best combination found by the registered bounded search, not a proof of a
global combinatorial optimum. The three-class winner met the 0.01 pp maximum
cell-error stopping target; termination details are in the saved checkpoints.

## Causal rate construction

The frozen activity representation is each spatial neuron's **first event**:
`0 = silent`, `1..30 = first-event bin`. It is not a reconstruction of later
repeated spikes. For bin `b` and option `k`:

```text
E[i,b,k]       = sum of first events in the selected option pool, coefficient 1
S[i,b,k]       = cumulative sum of E through bin b
p[i,b,k]       = softmax_k(S[i,b,:]), temperature exactly 1
mass[i,b]      = sum_k E[i,b,k]
lambda[i,b,k]  = g_task * mass[i,b] * p[i,b,k] / bin_seconds[b]
q[i,k]        = sum_b(lambda[i,b,k] * bin_seconds[b])
                / sum_{b,j}(lambda[i,b,j] * bin_seconds[b])
```

The final whole-image ratio is an **offline measurement**, not a future-total
normalization in the generator. Option shares can change at every bin.

One frozen common factor **after Softmax** converts source units to Hz and
preserves the previous task-wide mean input dose. It is not fitted to choices,
does not vary between neurons/options, and cannot change option shares:
`g_3class = 0.06689561310594624`, `g_4class = 0.04628891190066405`.

There are **30 observation bins from 50 to 550 ms**, emitted causally from
**66.7 to 566.7 ms** after each observation bin is available. Native schedules
use 0.1 ms ticks over 3,000 ms. A Wang consumer must keep the input gate open
through **566.7 ms** and accept already-physical Hz. The capsules identify
3,000/4,000 total circuit neurons and source pools of 360/480 respectively.
These are delivery metadata, not evidence of a Wang execution.

Only the Poisson source is enabled; Gaussian sigma is zero. The 4,096 repeats
per image sample the native-clock Bernoulli aggregate of that source. They are
source repeats, not Wang decision repetitions. Saved means and variances passed
the source-moment audit. No source-zero shares were imputed.

## Reproduce and verify

From this directory, install the recorded numerical versions and verify without
running an optimization or a Wang circuit:

```sh
python -m pip install -r requirements.txt
python verify_archive.py
```

The verification reconstructs all 1,260 images' events from the selected IDs,
checks the causal Softmax mapping, rates, pooled targets, recorded errors,
Poisson moments, future-suffix invariance, padding and file hashes.

To materialize a source batch with silent padding:

```sh
python candidate_packet/unit_causal_generator.py --capsule candidate_packet/3class/input_capsule.npz --indices 0 1 -1 --out unit_batch.npz
```

To rerun a selected membership search when desired:

```sh
python code/replay_unit_search.py --task 3class --start 2 --out replay3
python code/replay_unit_search.py --task 4class --start 3 --out replay4
```

The full 90,000-unit event caches, frozen candidate caches, previous **IDs only**,
and aggregate human correct/valid totals are included under `source_reference/`.
The portable replay differs from its preserved original only in reading pooled
human totals rather than participant-level arrays. No new optimization or Wang
run was performed to document this study.

## Provenance, data scope and figures

[Archive provenance](archive_provenance.json) identifies byte-identical copies
and the five derived public files. The original delivery manifest and replay
source are preserved in `provenance/`. Historical absolute Windows paths in
source metadata remain source identities; the documented entrypoints use
package-relative paths. Original full-study scripts in `code/` retain their
historical workspace dependencies; use the entrypoints above for this archive.

Participant/trial records, subject-level count arrays, stimulus pixels and
credentials are not included. Human targets and intervals here are cohort
aggregates. Weighted benchmark outputs are frozen model outputs; this archive
does not reconstruct that reference's continuous-weight training.

Figures are unchanged reviewed exports: genuine vector PDF with embedded Arial,
editable SVG text, and 500 dpi PNG. Final physical width is **173.8 mm**;
heights are **100 mm (3-class)** and **140 mm (4-class)**. Axis titles are 9 pt,
ticks 8 pt, bold panel letters 10.5 pt, principal curves about 1 pt. See
[figure QA](figure_QA.json), [original numerical QA](numerical_QA.json),
[archive validation](archive_validation.json) and [file manifest](archive_manifest.json).

This study preserves the completed unit-coefficient **Softmax** result. The
subsequently discussed removal of Softmax and spatial pooling are proposals
for a separate experiment and are not results in this commit.
