# Frozen Vision → full Wang human-fitting pilot

The fixed-circuit protocol below describes the original historical pilot.
The subsequent user-authorized pooled study reuses all 20 subjects per task,
uses five source folds and five subject folds internally, and explicitly fits
intrinsic Wang parameters as described at the end of this document. Its GPU
budget is four hours per account per round, at most one hour per notebook,
including failed attempts and a five-minute saving reserve.

This pilot keeps the SNN, reference preprocessing, clean-TRAIN connector weights,
and all recurrent Wang parameters fixed. Each GPU batch contains 20 independent
2,000-neuron circuits, with 0.1 ms Euler updates and float64 state. Human choices,
times and confidence are processed and fitted locally, never uploaded to Kaggle.

The registered input bank has eight gain/contrast/window combinations and the
previous task-specific reference. Only the empirical input scale, contrast,
duration, decision threshold and seven report-layer parameters may be selected.
There is no SNN retraining, recurrent fitting or population-size change.

## Local data and provenance

`behavioral/pilot/cohort.py` derives 20 subjects per task from the preserved audit
at analysis commit `9bfb715b6097f868af4e0c8c72827f928396110c`. It preserves original
subject and source-image holdouts. The 25,200 native-unit observations retain
missing/quality flags and original values; no conventional RT cutoff deletes
trials. Twelve development subjects fit and four validate internally. Four
reserved subjects do not enter either role.

Three-class and four-class category orders are separate. The standard table uses
Vision order; experiment order and the inspected timer/radius/button semantics
remain in `behavioral/contract.py` and the cohort manifest. Historical recording
code versions are not known. RT−DT is a completion interval, not physiological
nondecision time.

`diagnostics.py` reads three preserved event summaries and all twelve frozen
clean-TRAIN decoders. It examines exact response collisions, activity and ordered
prefixes without training a noisy/TEST decoder. An individual decoder's failure
does not demonstrate absent SNN information.

## Execution sequence

Use the existing separate Python environments: the Torch-free CPU environment
for fitting, the Wang environment for notebook preparation and plots, and the
system Python with isolated Kagitch authentication for official Kaggle operations.
The examples assume the repository is the working directory. Replace `RUN` with
the registered run identifier and `STAGE` with its prepared directory.

1. Prepare source bundles with `tools/build_human_pilot.py`. It checks imported
   dependencies from an extracted isolated bundle before producing a notebook.
   GPU bundles contain no human observation table. Source and feature/model
   identities are hashed; the same GPU bundle is reused across later stages.
2. Preflight and submit each stage once using `tools/kaggle_parallel_vision.py`.
   Use `yasharrs` for three choices and `personal`/`yasharrshahir` for four.
   Submission errors or time limits never trigger an automatic retry.
3. Follow only submitted exact versions with `tools/monitor_bridge_comparison.py`.
   It only reads status and downloads published files. Preserve all outputs with
   `tools/vision_artifacts.py --download --retain-live-logs` before collecting.
4. Independently reconstruct the full neural bank with
   `tools/collect_human_pilot.py --jobs <manifest> --state <deployment> --run-root
   <run> --output <stage>/verified`. It checks sources, full geometry/configuration,
   CUDA fidelity gates, input schedules, padding, slots, labels and all seven
   readouts from raw population spikes. Incomplete banks cannot nominate settings.
5. Run `python -m behavioral.pilot.fitting --run-root <run> --stage-root <stage>
   --task 3class` and its four-class counterpart using at most two single-thread
   processes. Screen uses moments; confirmation uses three bounded Powell starts.
   Only converged, non-regressing attempts are accepted. Each attempt has 120
   seconds/2,000 evaluations; each local task/stage has 2,700 seconds.
6. After screen nominations, build confirmation. For the corrected initial
   screen in run `20261029t205943z`, pass `--screen-stage screen-fixed` when
   building **both** confirmation and final evaluation. Do not use the failed
   original `screen` attempt. No source builder submits a notebook itself.
7. After converged confirmation selection, build and run only the selected input
   on full clean/noisy TEST and the five-repeat stability subset. Freeze the input
   and readout choices before requesting final held-out outcomes.
8. Run `python -m behavioral.pilot.finalize --run-root <run> --task <task> --action
   calibrate` for each task. This refits **only** report layers on all development
   humans, using the selected neural bank and the old reference separately. It
   saves an immutable calibration lock and a noise-only empirical null predictor.
9. Run the same entry point with `--action evaluate --bootstrap 200`. It refuses
   missing, failed or changed calibration locks. Three reserved tracks evaluate
   new subjects, new sources and both. Crossed subject/source bootstrap keeps
   parameters and native random paths fixed; it does not pretend the 64 Sobol
   integration points are neural replications.
10. `tools/report_human_pilot.py --run-root <run>` renders a factual report and
    scientific figures. Incomplete, failed and unsubmitted stages remain visible.

The terminal viewer remains `tools/watch_kaggle_vision.py`; it discovers submitted
human-pilot stages and displays native batch progress, fitting status and actual
fresh GPU samples. An assigned GPU or RUNNING status does not establish useful
utilization. Closing the viewer does not stop remote notebooks.

`tools/run_human_pilot_workflow.py` can supervise the already-submitted corrected
screen and the two later registered stages. Its exclusive local lock prevents
duplicate controllers. It advances only after full publication backup, independent
bank verification and successful local selection. It never resubmits a prepared
later stage or retries a failed notebook. `workflow.json` and the integrated
dashboard show a stop requiring review separately from Kaggle execution status.

## Objectives and acceptance

Choice uses class/noise-balanced Jensen–Shannon distance including ties/timeouts.
DT and RT compare five log-quantiles, normalized by development IQR (floor 0.1).
Available-group errors are **not capped**; absent response groups receive penalty
1. Confidence compares five quantiles on the 0–100 scale. The total averages
choice, mean(DT, RT), and confidence. Only fitting data set normalization scales.

The observation equations and bounds are in `observation.py`. The layer enforces
positive predicted times, RT≥DT and confidence in [0,100]. Its randomness is report
noise, not sensory noise. Fixed Sobol quadrature integrates that layer. Limited
synthetic recovery is a functional check, not proof of physiological or full
parameter identifiability; confidence slope/intercept can trade off.

GPU budgets are cumulative across attempts: at most two hours per account, one
hour per notebook, with five final minutes reserved for saving. Default stage
allocations are 40/40/40 minutes, with unused time transferable. Failed setup costs
still count. No automatic resubmission is permitted.

Never select a setting on final human holdouts or visual TEST performance. The
visual TEST images have already been inspected diagnostically, and the two SNN
checkpoints have different training histories; report these predictive limits.
Poor or incomplete outcomes are retained. SNN retraining or recurrent fitting is
a later decision after this pilot report.

## Intrinsic Wang optimization

`tools/build_wang_intrinsic_jobs.py` runs full spiking circuits with frozen
original Conv1–3 and clean-TRAIN connectors. Circuit changes are actual compiled
neuron/synapse parameters, not changes to observation calibration.

The first eight Sobol candidates vary `w_plus` (1.4–1.9), inhibition scale
(0.75–1.25), NMDA decay (75–150 ms) and background rate scale (0.85–1.15).
The separately validated `extended_runtime_v2` also varies selective recurrent
gain (0.35–1.15) and excitatory membrane tau (10–40 ms). Selective gain scales
both within- and between-pool recurrent AMPA/NMDA input to selective excitatory
cells. It leaves nonselective targets unchanged. This is an explicit model
variant; original source, references, caches and submitted bundles are retained.

Both variants retain 2,000 neurons, 20 independent replicas, 0.1 ms Euler,
float64, 0.5 ms recurrent delay and the original refractory/nonlinear NMDA
mechanisms. Default parameters reproduce the original network. CPU replay,
dense-graph comparisons and isolated-replica checks precede submission. Each
GPU job independently verifies numerical parity and runtime parameter replacement
before simulating image evidence. Background crossings gate readout thresholds.

`tools/propose_wang_intrinsic.py` proposes separate task-specific Bayesian batches
from completed, independently verified and preserved CV histories. A Gaussian
process proposes candidates only: every reported neural result comes from the
full circuit. Existing four-parameter observations enter the extended search
with selective gain 1 and membrane tau 20 ms; extended circuits cannot silently
be projected back into four dimensions. Human folds, sensory settings and
calibration objectives must match throughout a search history.

Selection uses internal source-image and subject CV. Selected observation
parameters are subsequently refit on all 20 people for the covered images, with
image-level confidence/accuracy/time relationships reported separately from
distributional agreement. Search subsets are not full-stimulus confirmation,
Sobol report-noise samples are not neural repeats, and this reused population
is not an independent final human test. Success requires all registered
behavioral components, full coverage and repeated native confirmation.

`tools/run_wang_intrinsic_search.py` can continue a submitted search after its
existing monitor and postprocessor finish. It waits for exact-version complete
backups and independent numerical verification, then proposes task-specific
four-candidate Bayesian batches, prepares immutable sources, submits each once,
monitors/backups, verifies raw spikes and performs local CV. It never resubmits
an already prepared stage, retries an uncertain push, or claims final success
from search-subset scores. A promising candidate or exhausted search budget
requires scientific review/full confirmation. Account budgets remain enforced
by the builder. Its process handle, rather than its lock file alone, establishes
that the local controller is alive.

`tools/plot_intrinsic_fit_review.py` saves source-bound CV component comparisons
and descriptive all-20 pooled class/noise/image figures. Distributional fits and
image-specific confidence/time relationships remain distinct diagnostics.
`tools/collect_intrinsic_search.py` ranks converged cases across search parts,
checks all ten distinct source/subject folds and reconstructs aggregate scores
from their saved validation records. Its comparison and CSV retain the original
circuit, image-free null, registered human bounds and parameter values; a best
search-subset case is never labelled a completed human-model fit.

## Frozen-weight vision parameter diagnostics

`tools/build_frozen_threshold_job.py` prepares a separate private third-account
cache of Conv3 firing thresholds 0.5, 1, 2 and 4 for both tasks. Each image passes
the original saved Conv1–3 and reference preprocessing once. First-event spatial
summaries are reduced on the GPU and saved as compressed chunks; full spatial
cubes are not saved or transferred to CPU for each threshold. This is an
explicit firing-threshold variant, not new SNN weight training or synthetic
spike injection. Summaries for threshold 2 must exactly reproduce the original
global/regional arrays in original image/label/noise order, and SNN state hashes
must remain unchanged. Clean TRAIN and both TEST splits remain separate.

`tools/postprocess_frozen_thresholds.py` waits for the exact-version complete
backup, then `tools/collect_frozen_thresholds.py` independently checks source and
pinned SpykeTorch files, original checkpoints, all image counts and chunk bounds,
spatial/first-event constraints, threshold monotonicity, and exact reference
arrays. `bridge/threshold_data.py` loads only a verified requested setting without
Torch; it does not materialize duplicate uncompressed caches on disk.

`tools/audit_evidence_ceiling.py` is diagnostic only. It compares identical
observed pooled vectors with human accuracy; neither it nor raw spike counts
select a threshold or train a decoder on noisy TEST. Per-noise optimistic bounds
grant separate label lookup. The joint bound groups inputs across all five
noises. These same-dataset bounds do not demonstrate generalization, a universal
information limit of the full SNN, or successful human fitting. Subsequent
connectors must still learn from permitted visual TRAIN data, and behaviorally
chosen parameters require source/subject validation and native confirmation.

`tools/fit_threshold_connectors.py` keeps the previously selected linear family,
spatial representation and temporal parameterization, then chooses Ridge alpha
from the registered five-value grid with five class-balanced source folds of
clean visual TRAIN. Each threshold, including 2, receives a separately named new
mapping; the historical connector remains intact. Failed fits receive no CV
score. Completed folds and full-TRAIN mappings can be resumed only with identical
hash-bound inputs. No clean/noisy TEST arrays or human responses enter this fit.
`tools/run_threshold_connector_fits.py` waits for a fresh subsequent Wang GPU
stage, runs at most two one-thread CPU workers for twenty minutes, and yields
before the next human-fitting stage. Partial budget outcomes remain partial.
`tools/prepare_threshold_evidence.py` locks that clean-TRAIN CV selection before
loading TEST. It prepares all converged variants and the preserved original as
nonnegative `(N,30,K)` spike-derived evidence banks, with mapping/SNN/source hashes
and the already frozen TRAIN percentile scale. TEST confusion/prefix diagnostics
do not revise selection. These banks are inputs for subsequent full-circuit
experiments, not Wang or human-fitting results by themselves.
