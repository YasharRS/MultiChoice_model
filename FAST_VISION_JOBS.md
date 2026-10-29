# Staged frozen Vision notebooks

The replacement run is `20261028t213755z`. Its extraction notebooks are private
and use the exact saved Conv1–Conv3 checkpoints. No SNN is trained. Start the
read-only monitor with `python tools/watch_kaggle_vision.py --details`; it selects
the latest submitted extraction or CPU stage automatically.

The original three runs were cancelled and every published artifact was backed
up. Their recovered reports show valid potential-based results for the reference
three- and four-class conditions; the original batch remains incomplete.

`tools/build_fast_vision_jobs.py` only creates local notebooks and manifests.
It does not sign in, submit, stop notebooks, modify credentials, train an SNN,
or fit a decision model. Every output directory is immutable.

The three assignments are `yasharrs` / three classes with both preprocessing
profiles; `personal` (`yasharrshahir`) / four-class reference; and `yshahir` /
four-class gray padding. All four task/profile conditions use the full reviewed
counts, both Conv3 representations, task-specific frozen checkpoint hashes,
and dataset versions multi-choice 21 / eth-animal 32.

Prepare extraction jobs:

```powershell
python tools/build_fast_vision_jobs.py --stage extract --parent-run-id ORIGINAL_RUN
```

The default destination is `dist/kaggle_fast_vision/NEW_RUN/extract/`. It contains
three private notebooks, `jobs_manifest.json`, and a new
`vision_fast_bundle_NEW_RUN.zip`. The historical `dist/vision_kaggle_bundle.zip`
is never rewritten. GPU jobs explicitly request T4 and the previously verified
GPU image. CUDA is required; no CPU fallback starts. Extraction calls the
existing workflow with `evaluate=False`, full data and no spatial cache expansion.

Extraction publishes the complete compact feature caches and sample manifests
under `vision_outputs/`, copies the matching frozen input checkpoint under
`input_weights/`, and writes `fast_feature_manifest.json`. Its schema is
`vision_fast_features_v1`; `status=features_complete` confirms all requested
conditions, hashes, counts and 15×15 geometry passed the extraction checks.
Each condition records relative run/cache/marker paths, task/profile, counts,
checkpoint and frozen parameter hashes. The top-level `files` maps each
published feature/report/input-weight path to its SHA256 and byte count.

After the extraction jobs finish and their deployment state has been checked:

```powershell
python tools/build_fast_vision_jobs.py --stage evaluate `
  --extraction-manifest PATH_TO_EXTRACTION/jobs_manifest.json `
  --extraction-state PATH_TO_EXTRACTION/deployment.json
```

The extraction bundle must already include the CPU runner, fitting workers, and
optional bounded raw-kernel quality probe with its source-group CV helper.
CPU preparation copies the extraction source and vendor ZIPs byte-for-byte,
verifies their hashes and members, and rejects changed or incomplete payloads.
It does not rebuild a CPU bundle from later working-tree edits. The new CPU ZIP
filename may use a new run ID, while its embedded source manifest and SHA256
continue to identify the exact extraction source snapshot. A later CPU code fix
requires an explicit new, separately identified bundle; this is not the default.

CPU preparation rejects incomplete or mismatched extraction deployments. It
links each CPU notebook to the same account's exact extraction version using
`kernel_sources=["owner/extraction-slug/NUMBER"]`. `JOB.extraction_source`
also records the exact ref, version, kernel ID, run/job/account and source/vendor
hashes for runtime cache validation. No source image is re-extracted in this stage.

CPU notebooks do not import Torch, request GPU hardware or construct an SNN.
They call `tools.run_cached_vision_evaluation.run_cached_evaluation(JOB,
input_root, output_root)`. That runner must validate the mounted feature manifest
and cache provenance before fitting. The prepared evaluation options explicitly
enable the bounded subprocess backend, native threads 1, two bounded SVM workers,
all six temporal prefixes, TRAIN-only fitting/CV and all five test noise levels.
The `yshahir` jobs retain the hash-checked mounted scikit-learn 1.7.2 wheel;
the other accounts provision that version without replacing Torch/CUDA.

Progress includes `VISION_STAGE extraction START/COMPLETE` and
`VISION_STAGE evaluation START/COMPLETE`, existing image counters, and the
subprocess fitting heartbeat files. Extraction completion is not readout
validation. Kaggle `Complete` alone does not establish successful scientific
evaluation; nonconverged probes remain invalid.

The CPU completion manifest stores a list of summary rows and explicit
validation errors. Its status is `complete` only for a fully valid evaluation;
otherwise it is `complete_with_invalid_fits`. A `vision_reports.zip` is also
written on normal completion or a caught evaluation failure. It preserves
nested metadata/report paths and includes JSON, plots and prediction NPZ files,
while excluding training arrays, worker fit caches and duplicate model files.
Published model files remain available separately for full artifact backup.

Three-class robust and four-class historical checkpoints have different training
histories. Score differences between them do not isolate the number of choices.
Temporal bins are ordered bins, not milliseconds or measured human reaction times.

## Fitting limits and validation

The new runner saves raw reference LogReg and six temporal readouts before the
reference SVM search. Prefix 30 reuses the full LogReg model. Every fresh worker
sets native thread limits to one before numeric imports and does not import
Torch. Learned zero-column masks and scaling use only the corresponding TRAIN
fold. Models, per-class checkpoints, attempts, folds and report files are saved
incrementally. Reuse requires matching TRAIN bytes, labels, groups, masks,
settings, package versions and source hashes. Shared content-addressed arrays
avoid storing the same fold once for every C or retry.

LogReg has 120 seconds per attempt. Reference SVM has 30 seconds per attempt,
300 seconds per representation search and at most two simultaneous candidate
chains. A wall timeout is not silently retried. An incomplete search cannot
select a model. Iteration-capped optimization can receive the planned larger
iteration limit, within the remaining time budget. Invalid fits have no valid
accuracy.

An additional raw linear-kernel C-SVC uses TRAIN-only five-fold grouped CV and
a 90-second worker limit. It is explicitly a different objective: raw features,
OVO hinge loss and an unregularized intercept. It does not replace the
standardized squared-hinge reference SVM. Both are evaluated on all clean/noisy
conditions only after TRAIN selection.

Full saved four-class TRAIN validation measured 19.79 seconds for raw-potential
LogReg and 0.933 seconds for event-count LogReg, excluding worker startup. These
are local CPU measurements, not Kaggle runtime guarantees. Both standardized
SVM solver choices reached short test caps; primal was not faster, so `auto`
is retained. No TEST data or accuracy selected these speed settings.

The extraction stage emits timestamped `VISION_GPU` nvidia-smi samples every
10 seconds and stores JSONL plus an atomic latest sample. The dashboard shows
only fresh exact-version measurements; missing/failed/stale measurements stay
unknown. CPU readout jobs display GPU not requested.
