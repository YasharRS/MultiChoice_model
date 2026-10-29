FROZEN CONV3 -> FULL-SPIKING WANG BASELINE

Scope
-----
The bridge reuses hash-verified first-event caches from frozen reference Vision
extractions. It trains no SNN weights, uses no SVM/LogReg evidence, and performs
no human-parameter optimization. Each circuit remains 1600 E + 400 I neurons.

Evidence and units
------------------
bridge.load_task_cache reads only verified temporal_event_counts [N,30,400]
and matching sample/provenance manifests. Sum pooling keeps spatial event
counts. Global-max pooling is event_count > 0, separately within every bin.

fit_pooling assigns channels to their uniquely highest class mean total
activation on clean TRAIN; tied/all-zero channels are excluded. Empty class
populations are a stop, never a zero-input substitute or a label-based fallback.
Class evidence is the mean across assigned channels, preserving all 30 bins.

A positive-TRAIN-evidence 95th percentile supplies one global task scale.
Gain candidates are 0.5,1,2,4,8 times 40 Hz / scale. The held-out clean-TRAIN
subset selects by balanced accuracy (ties/timeouts count as wrong), then lower
gain, then sum pooling. The selected statistics are refitted on all clean TRAIN.
TEST and human labels never enter this selection. Per-image/noise normalization
to constant total drive is forbidden.

bridge.construct_schedule embeds the bins into an assumed 50-550 ms evidence
window on the 0.1 ms integration grid; simulation continues to 3000 ms. This
500 ms neural-time convention is not the experimental display duration.
decision.inputs.RateSchedule carries physical Hz [tick,replica,pool] and adds
zero nonselective drive. Background Poisson input continues unchanged. The
legacy constant-rate API remains supported and numerically checked.

Execution and readout
---------------------
bridge.runner.run_connected compiles 20 full circuits once on CUDA, uses fresh
executable launches with fixed native seed1729, and saves every completed batch.
Within a batch the native streams differ; across launches the streams are reused
as documented common random numbers. Calibration order is shuffled seed0 and
identical across candidates. Repeated clean/highest-noise source images use the
same five native slots; their five repetitions use distinct within-batch streams.
Padding has zero added sensory input and is excluded from scientific metrics.

The primary readout is the first strict >25 Hz crossing after sensory onset,
using the saved 50 ms trailing causal population rate. Ties and no-decisions are
separate outcomes and remain in accuracy denominators. Neural times and the
winner-minus-runner-up rate gap are diagnostics, not observed human DT, RT or
calibrated confidence. Full counts, per-batch input evidence, exact decision
arrays, source identities, model hashes and sample-slot mappings are preserved.

The one-hour notebook budget includes setup/validation/compilation and reserves
300 seconds for output. No CPU fallback, automatic SNN retraining, or extra
account use is allowed. Interrupted/incomplete runs remain explicitly partial.

Current scientific preflight (run20261029t111828z)
------------------------------------------------
Three-class sum/globalmax populations are nonempty and the job is submitted on
yasharrs. Four-class both methods have zero cow-preferred channels under the
agreed rule on both fitting-fold and all clean TRAIN data. This is not zero cow
activity and does not invalidate the previous potential-based linear diagnostic.
The four-class notebook is prepared but not submitted; source selection must be
reviewed before that task can proceed. The submission helper enforces the stop.

The integrated tools/watch_kaggle_vision.py dashboard discovers this batch and
shows the four-class preflight stop separately from the active three-class job.
tools/vision_artifacts.py backs up every published exact-version file and logs.
tools/collect_connected_wang_results.py independently reconstructs evidence,
TRAIN selection and readouts without rerunning the SNN or decision simulator.

Human-data audit
----------------
behavioral/ and tools/audit_human_behavior.py keep the audit local, with explicit
seconds and native0-100 confidence, source-image joins, original task/vision
category mapping, flags for unavailable provenance, and held-out group metadata.
RT - decisionTime is not labeled physiological non-decision time. Human records
are not bundled into or uploaded with the Kaggle execution.
