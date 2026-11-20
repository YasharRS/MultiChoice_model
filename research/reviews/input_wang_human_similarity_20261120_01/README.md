# Input evidence human similarity and time horizon review

Recorded on 20 November 2026. The selected reference inputs contain useful visual evidence, but the measured one-dimensional evidence summary has limited and uneven agreement with human behavior. Pear is the most consistent class. Early Horse and Car evidence, excessive Dog separability, and weak degradation with noise are the main observed mismatches. These findings do not establish a percentage of fit error caused by the input or by Wang parameters.

[Persian review and all 35 class by noise conditions](REVIEW_FA.md) · [Research record](../../INPUT_WANG_HUMAN_SIMILARITY_TIME_REVIEW_20261120.json) · [Artifact manifest](manifest.json)

## Scope and measurements

The reference streams are the selected K3 half shared-head correction with its registered class gains and the unchanged W0 visual head. There are 540 three-choice and 720 four-choice images, five noise levels of 68, 74, 80, 86 and 92 percent, and 20 participants per task. The retained human observations number 10,785 and 14,324. Later candidate-head and inhibition experiments are reported separately from these reference streams.

Input choice is a diagnostic: take the strict unique maximum channel after exact-duration integration of the expected pre-Poisson sensory rates. A tie is a separate response category. This is not the native Wang decision. The evidence feature used for the correlations is the true-class rate minus the strongest rival, divided by total rate. Ground truth is used for this retrospective diagnostic only.

Human class by noise means give equal weight to participants. Image correlations use available-participant means. Distribution overlap is the sum of the minimum human and input response proportions across all response categories, equal to one minus total variation distance. It is not a percentage of neural similarity or proof that the same images are difficult. See [cell aggregates and definitions](class_noise_aggregates.json).

## Overall agreement

| Task | Evidence ms | Accuracy r | DT r | RT r |
|---|---|---|---|---|
| Three choice | 100 | 0.115 | -0.170 | -0.139 |
| Three choice | 500 | 0.300 | -0.196 | -0.182 |
| Four choice | 100 | 0.286 | -0.265 | -0.193 |
| Four choice | 500 | 0.319 | -0.288 | -0.254 |

Negative DT or RT correlations have the expected direction: stronger evidence accompanies shorter observed times. The within-class-and-noise correlations are also retained in [the aggregate audit](attribution_aggregates.json). Correlation is neither a fit-error percentage nor a causal share. The strength of this summary cannot establish an information ceiling for the full input sequence.

Human DT starts at the post-mask response-stage timer and ends at the first sampled mouse-distance crossing. Human RT uses the same timer and ends at a valid click in the confidence arc. Neither is image-onset RT; RT minus DT is not pure nondecision time. This selected filtered-native audit has no evaluated calibrated click-RT output. See the [timing contract](../../../behavioral/contract.py) and [clock definitions](attribution_aggregates.json).

## Class and noise pattern

| Task | Class | Range of five accuracy correlations at 500 ms | Mean absolute accuracy gap pp |
|---|---|---|---|
| Three choice | cow | -0.038 to 0.339 | 16.110 |
| Three choice | dog | 0.202 to 0.641 | 31.388 |
| Three choice | horse | 0.233 to 0.494 | 9.714 |
| Four choice | car | -0.018 to 0.160 | 3.278 |
| Four choice | cow | 0.165 to 0.441 | 14.931 |
| Four choice | cup | -0.203 to 0.296 | 11.205 |
| Four choice | pear | 0.623 to 0.766 | 15.894 |

The Pearson entries are descriptive image-level associations, with only 36 images per class/noise cell. The JSON contains 1,000 physical-object bootstrap intervals within each cell, preserving all retained views. These intervals condition on observed human image means and frozen inputs; they omit participant, fit-selection and neural-repeat uncertainty. They are not adjusted for selecting extremes among the 35 cells. Low-noise Car accuracy is near ceiling, which limits correlation-based evaluation there.

Full-stream input accuracy at Dog92 is 77.78 percent versus 37.66 percent for humans. For four-choice Cow92, Cup92 and Pear92 the corresponding pairs are 88.89/57.36, 94.44/67.12 and 91.67/62.13 percent. Pear can therefore preserve a strong difficulty ranking while still producing excessive accuracy. The [Persian review](REVIEW_FA.md) lists every condition and distinguishes this calibration mismatch from image ranking.

## Time horizon and step count

These are prefixes of the same existing 500 ms stream, compared with the unchanged human cohort. They are not new presentation-duration experiments.

| Prefix ms | K3 accuracy r | K3 accuracy MAE pp | W0 accuracy r | W0 accuracy MAE pp |
|---|---|---|---|---|
| 50 | 0.042 | 14.204 | 0.085 | 37.375 |
| 100 | 0.115 | 13.278 | 0.286 | 8.307 |
| 150 | 0.196 | 12.737 | 0.335 | 9.077 |
| 200 | 0.221 | 14.589 | 0.330 | 9.911 |
| 250 | 0.243 | 15.886 | 0.327 | 10.050 |
| 300 | 0.264 | 17.923 | 0.327 | 11.022 |
| 350 | 0.276 | 18.145 | 0.325 | 10.327 |
| 400 | 0.282 | 18.700 | 0.322 | 10.355 |
| 450 | 0.287 | 18.515 | 0.321 | 11.188 |
| 500 | 0.300 | 19.071 | 0.319 | 11.327 |

From 100 to 500 ms, the observed accuracy correlation increases by 0.18477 for K3 and 0.03329 for W0. The input-channel accuracy MAE nevertheless increases from 13.27790 to 19.07078 percentage points for K3 and from 8.30747 to 11.32701 for W0. Horse and Car improve with more accumulated evidence, while Dog and the other four-choice classes become excessively accurate. These descriptive curves do not establish a held-out optimal window.

The [visual encoder](../../../vision/preprocessing.py) defines 30 ordered latency bins, explicitly not milliseconds. They are distinct from the 0.1 ms Wang integration step and the current 500 ms input schedule.

Splitting each existing piecewise-constant sensory bin into two or four unchanged subintervals, preserving the original boundaries, leaves the measured input integrals and normalized margins unchanged within floating-point precision. All channel leaders at 100 and 500 ms are unchanged. Stretching the same 30-bin profile from 500 to 1,000 ms also leaves the full-stream normalized margin and channel leader unchanged, both when preserving total expected events and when preserving rates. **These invariants concern the input diagnostics; nonlinear Wang dynamics can still change.**

Re-encoding the image with 60 or more actual visual bins and re-extracting Conv3 is a different representation experiment. Its benefit has not been measured here. Neither additional evidence after 500 ms nor a changed human exposure duration is available in this audit, so extrapolating these correlations to longer true presentations is unsupported. Exact checks and their scope are in [the time-horizon report](time_horizon_aggregates.json).

The earlier reference-only delayed native readout and threshold scan also failed the primary point gate in both tasks. The best balanced K3 delay remained zero; the W0 balanced choice error changed only from 8.15149 to 8.13086 percentage points, with worse DT and fixed-map confidence errors. That test changed readout timing on saved activity, not presentation duration or attractor dynamics.

## Input and circuit attribution

The following existing K3 results use the same human cohort and one actual neural repeat. Fixed-threshold comparisons preserve images, seeds and slots. The last two rows extract the lowest nominal-control-eligible accuracy MAE from the stored threshold scans; they are not the three-endpoint balanced selections.

| Existing K3 setting | Threshold Hz | Choice MAE pp | DT MAE ms | Frozen confidence MAE points |
|---|---|---|---|---|
| Reference | 27.94444 | 9.57819 | 43.27252 | 10.62907 |
| Shared head only | 27.94444 | 10.31893 | 43.29908 | 10.95612 |
| Inhibition 1.05 only | 27.94444 | 9.18930 | 43.46985 | 11.04308 |
| Same input plus inhibition and scanned threshold | 53.11111 | 7.71046 | 44.37697 | 13.84386 |
| Shared head plus scanned threshold | 51.77778 | 6.61575 | 44.26027 | 13.51943 |

Increasing inhibition and fitting the threshold while keeping the reference input reduces the observed choice error by 19.50 percent. Changing the head and fitting the threshold reduces it by 30.93 percent. These are improvements under specific interventions, **not percentages of the total error attributable to either block**. The two scan minima pass the numerical K3 accuracy margin of 8.14380 percentage points and preserve DT below its margin, but fixed-map confidence remains poor and guard tradeoffs require confirmation.

At the head-plus-threshold point, a later conditional object-fold confidence calibration yielded a time-only readout with MAE 6.86281 on the full calibration and 6.91105 in conditional CV, versus 13.51943 for the frozen map. Head and threshold had already been selected on the same cohort. This is not independent validation of the full model; increased response bias and timeout rate are not repaired by recalibrating confidence. See [the confidence point](confidence_point_aggregates.json).

A paired factorial comparison of reference/corrected input crossed with reference/tuned circuit, with threshold effects isolated and independent neural repetitions, is needed for attribution of input, circuit and interaction effects. Separating Conv3, feature transformation, head, class gains and sensory scaling also requires controlled interventions. The current evidence does not isolate one of these as the cause.

## Preservation and validation

This is documentation of existing local audits and previous native experiments. It adds no neural simulation, fitted candidate, remote neural submission, active-policy change or final fit acceptance. Native reference and candidate evidence remains R1 unless a source explicitly states otherwise; the final independent repetition and guard requirements remain in force.

Only aggregates are published. Participant records, identifiers, image-level human outcomes, private inputs and machine-specific absolute paths are excluded. Original source bytes remain local and are identified by fingerprints; `local_source` entries in the JSON denote external provenance, not files shipped with this review. Publication copies use their own hashes in [the manifest](manifest.json). The original audit files are preserved unchanged.

Run the archive checks from this directory:

```text
python validate_aggregates.py
```

The checks validate report hashes, population coverage, probability distributions, overlap identities, cross-report numeric agreement and the recorded time-refinement invariants. They do not rerun a neural model. [Validation receipt](verification.json).

The historical 5 November research index is preserved as a snapshot. This review is indexed as a dated supplement and appended to both research logs.
