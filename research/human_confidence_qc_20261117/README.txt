Confidence QC and fixed-native sensitivity comparison, 2026-11-17

Question
How does confidence fit change when unusually slow DT values are masked only
for DT, versus removing the complete trial? What preprocessing is justified for
confidence itself?

Scope
This is a retrospective descriptive analysis of the same 20 participants/task,
all 540/720 original noisy images and the previously frozen archived native R3
candidates. No new simulation, weight training, model selection or confidence
calibration is performed. The candidates were frozen by prior accuracy/DT
criteria; they are not necessarily the best candidates for confidence alone.
Their models have 2000 neurons, a 1000ms sensory window, and the 20Hz decision
criterion with 50ms dwell. They are not the newer 500ms/25Hz models.

Method
Verify the canonical behavioral SHA, sealed DT-only and whole-trial datasets,
previous independent whole-trial review, exact native parameters, complete
coverage, control eligibility and actual repeat IDs [0,1,2]. Rebuild confidence
means by averaging valid sources within participant, then participants, then
equal class-by-noise cells. Keep all five noise levels. Use the already verified
200-resample human-human confidence margins from the corresponding dataset.
Reusing these fixed margins avoids rerunning an unchanged completed bootstrap.

All 25,200 original confidence values are finite and in the documented 0-100
range. No invalid confidence flags, duplicate trial IDs, invalid source contexts
or unmatched visual identities were found. DT-only preserves confidence values,
flags and alignment exactly. Complete-trial removal omits the same previously
fixed 91 trials:15 K3 and76 K4. It is a sensitivity branch, not new primary QC.

Results (mean absolute error in confidence points, 0-100 scale)
                     Raw / DT-only       Whole trial      Whole HH margin
3class candidate     11.449002900772       11.450195672072     9.820821435765
4class candidate      5.955856758245        5.869952122139     9.708291841470
3class reference      8.466493575030        8.470744046740
4class reference      5.212461240920        5.182273298190

Mean absolute changes in human class-by-noise confidence after whole-trial
removal are only 0.0281892 K3 and0.1329185 K4 points. K3 candidate remains outside
the confidence mean margin;K4 remains inside. This does not establish full-model
acceptance, image-by-image agreement, confidence distributions or metacognitive
sensitivity. The confidence change does not repair the native choices.

Confidence map
The earlier bounded_sigmoid_gap_parametric observation map is fixed for both
candidate and reference, independently for each task. It uses the log1p of the
winner-versus-runner neural rate gap plus a dispersion term integrated by the
same 64-point quadrature. It produces behavioral reports in0-100. It is not a
newly fitted choice decoder, human confidence cleaning, or histogram matching.
Confidence exists only for actual unique neural choices; no value is invented
for ties/timeouts. These remain errors in the separate choice endpoint.

Confidence preprocessing policy
Keep legal extreme values, wrong choices, low confidence, disagreement between
participants and valid confidence from a DT-flagged trial. Flag C only when it
is missing/nonfinite, outside the documented instrument range, or subject to an
independently documented recording/identity error. A DT tail flag alone does
not prove confidence or the whole trial invalid. Do not impute, winsorize,
normalize per person to improve fit or exclude on model residuals.

Numeric confidence remains primary. Shared fixed three-/five-bin summaries can
be secondary; they must not replace numerical fit or use thresholds chosen to
hide a mismatch. No new bins or confidence values are introduced by this audit.

Roshan context
The earlier primary-paper review is committed in
research/human_whole_trial_20261117/ROSHAN_PREPROCESS_COMPARISON.json.
DOI:10.1016/j.neunet.2024.106318, section3.3,p10:135of600 IMAGES with largest
between-person confidence variance were removed for a correlation analysis.
This is not a trial-level invalid-confidence rule and is not stated to exclude
those images from the main RT/accuracy fit. Do not transfer135 exclusions to our
540/720 stimuli. Histogram matching calibrates model reports;it does not clean
human observations. Any variance-based subset would be a separately labelled
correlation sensitivity with frozen selection and full-sample reporting.

Publication/privacy
Git contains only analysis code, aggregate reports, a descriptive plot, method
notes and hash references. Raw human rows, participant thresholds and excluded
trial IDs remain local. No primary dataset is overwritten. Prior result sources
are immutable. No confidence values were excluded or changed in this audit.

Reproduction
Use the existing numerical Python environment with NumPy and Matplotlib.
Copy the source scripts to a local directory if desired. All private dependencies
named in report.json must exist with matching SHA256. Configure the BASE path
and pooled_protocol import path for a different machine. Use a FRESH output:
python -B analyze_confidence.py --input-root <local/output> --output <fresh-dir>
python -B plot_confidence.py --report <fresh-dir/report.json> --output <fresh-dir/confidence_by_class.png>
The input root contains human_preprocessing_20261117_01 and
human_whole_trial_20261117_01. Existing result files are never overwritten.
The plot is descriptive; uncertainty is not re-estimated by this audit.
