> Historical runner. For the learned thresholds and GPU outputs used in the manuscript, start with [the R10 workflow](publication/r10/README.md).

# Frozen vision for three and four alternatives

This package refactors the supplied executed v31 notebook. It does not train an
SNN, simulate Wang, fit subjects, publish a Kaggle version, or alter the original
notebooks when imported or run through `vision.ipynb`.

## Kaggle

1. Add `yasharrs/eth-animal` and `yasharrs/multi-choice` to the notebook. The latter
   must include the complete robust **three-class** L3 checkpoint and its marker.
2. Upload `dist/vision_kaggle_bundle.zip` as a code dataset. It may be unpacked by
   Kaggle or remain a ZIP; the notebook supports either. Upload/open `vision.ipynb`.
3. Enable Internet for its small dependency cell. The cell installs the pinned
   SpykeTorch code and scikit-learn, **not Torch/CUDA**. Disable installation when
   these packages are already provided offline. Ambiguous mounts require explicit
   `CODE_ROOT`, `DATA_ROOT` or `WEIGHTS_ROOT` settings.
4. Run All. Defaults run both tasks and both preprocessing profiles with frozen
   weights. Reports appear in `/kaggle/working/vision_outputs` and an optional
   `vision_reports.zip`. Compact evidence caches are kept separately.

For local execution, use a dedicated Python 3.11/3.12 environment with a matching
Torch/torchvision pair, then `pip install -r requirements-vision.txt`.

```shell
python -m vision --data-root /path/to/eth-animal --weights-root /path/to/multi-choice --output-root vision_outputs
```

`--extract-only` produces temporal evidence without fitting probes.
`--smoke-sources 5` is a partial development run, explicitly labelled `smoke`.
Full spatial export is opt-in (`--full-spatial`) and requires tens of GB.

## Fixed experiment definitions

| Task | Ordered classes | Clean TRAIN | Clean TEST | Noisy TEST | Visual checkpoint |
|---|---|---:|---:|---:|---|
| 3class | cow, dog, horse | 1122 | 108 | 540 | task-specific gray-noise-robust L3 |
| 4class | car, cow, cup, pear | 1496 | 144 | 720 | W_4-class_V1 L3 |

Five foreground gray-replacement fractions are evaluated: .68/.74/.80/.86/.92.
Each source TEST image has exactly one counterpart at every fraction. Training
and test **source views** must not overlap. Object identities may overlap between
views: this is not the paper's held-out-object ETH-80 benchmark. Class composition
and weight training histories differ between tasks; score differences do not
isolate number of choices. No clean three-class weight set has been verified.

## Shared geometry and preprocessing

The v31 architecture remains 2 input channels, 4/400/400 convolutional maps,
kernels 5/16/5, thresholds 10/60/2, and 30 latency bins. A single shared path pads
the spike input by two zeros exactly once. Conv3 output is `(30,400,15,15)`.
Classification, visual diagnostics and caches use that path.

- `v31_reference`: original DoG7 zero padding6, threshold50, local normalization8.
- `gray_background`: image-space padding6 with intensity127 before the same DoG,
  retaining the reference output size. Spike-space padding remains zero.

The second condition is an explicit ablation, not an automatic replacement for
the reference or a claimed accuracy improvement. Empty/sparse latency inputs
produce valid 30-bin cumulative waves without inventing spikes. Normal inputs
retain the pinned SpykeTorch encoding, including its original bin packing.

## Diagnostic readouts and future Wang interface

Two independent `(N,30,400)` representations are exported:

- `temporal_potentials` (`float32`): raw Conv3 potentials, spatial maximum per bin.
- `temporal_event_counts` (`uint16`): spatial sum of first threshold crossings per bin.

Cumulative export means "has crossed at least once": independently thresholded
flags are latched with a temporal cumulative maximum before taking differences.
Thus `[0,1,0,1]` yields one event, `[0,1,0,0]`, even if numerical/backend effects
make a threshold flag fall again. Raw potentials and the original forward path
are unchanged; this export operation never feeds back into the convolutional layers.

Cumulative flags are not repeated emitted spikes. These bins are **not physical
milliseconds**, and event counts are **not automatically Hz**. The current model
is at-most-one-event per spatial neuron, not Roshan's resetting multi-spike model.
An explicit rate/current/time conversion belongs to the later decision bridge.

Linear SVM and OVR LogReg measure information, not physiological decisions or human
confidence. Each task/condition/representation fits its own clean-TRAIN probes;
the same fitted probes evaluate clean and noisy TEST. SVM scaling and C selection
are train-fold-only, grouped by original source view. Nonconverged fits are
reported as failures, never selected by TEST accuracy. Prefix LR probes use only
the first5/10/15/20/25/30 bins. An inactive vector still counts in forced-choice
accuracy; inactivity is reported separately.

The earlier four-class LR140/144=97.22% is a reproducibility check, not a target
to tune against. Historical98.61% SVM was nonconverged and is not a required score.
Three-class weights need their own first complete baseline.

Caches are isolated by task, checkpoint hash, preprocessing, actual input-file
hashes and implementation fingerprint. Old14x14 caches are never reused. Every
run records sample order, source IDs, class mapping, noise, provenance and package
versions. A completion marker and array hashes detect partial/corrupted caches.

## Optional future training API

`vision.training` contains explicit `train_layer` and `BalancedInterleavedSampler`.
They are never called by the notebook/runner. Training retains the named legacy
rates and scheduler unless an experiment explicitly changes them. Class-balanced
interleaving prevents category blocks from being tied to increasing learning rates.
Fresh runs cannot overwrite existing runs. Exact resume requires a new versioned
epoch-boundary payload containing configuration, model, counters, RNG and sampler
state; a bare legacy `.net` is not an exact resume. Existing complete checkpoints
are never silently loaded over newly trained layers. The convergence statistic
`mean(w*(1-w))` measures saturation, not behavioral or recognition quality.

## Verification

```shell
python -m pytest -q
```

Optional environment variables `VISION_REFERENCE_NOTEBOOK` and
`VISION_TEST_WEIGHTS_ROOT` enable independent v31 source parity and real checkpoint
checks. Tests otherwise skip only those external-fixture checks. Tests cover data
wrappers, noise pairing, shared geometry, event semantics, gray control, unchanged
weights, classifier convergence, train-only scaling and training/resume guards.
`tools/build_vision_bundle.py` validates the notebook and creates the source ZIP
with a checksum manifest; no credentials, weights or subject data enter the ZIP.

## Parallel private Kaggle runs

`tools/build_parallel_vision_jobs.py` builds three self-contained notebooks from
the source ZIP: both three-class profiles on `yasharrs`, four-class reference on
`yasharrshahir` (`personal`), and four-class gray padding on `yshahir`. It embeds
the reviewed SpykeTorch installation and original distribution provenance in a
separate hashed archive; supply `--vendor-root` when its local installation differs.
Only scikit-learn may need a small version-pinned PyPI download. Torch is preserved.

`tools/kaggle_parallel_vision.py --jobs PATH --state PATH --action ACTION` supports
`preflight`, `submit`, `status` and `download`. It reads registered Kagitch profiles,
uses explicit per-account credentials, and never switches shared credential files.
Submission requires every assigned job to pass preflight, private notebooks, matching code hashes
and expected input versions. Submission intent journals and a process lock prevent
blind retries. This tool intentionally submits remote work only for `submit`.

Local API concurrency follows the batch size (up to 32 workers); there is no
three-account or six-account limit. Duplicate job names/notebook refs, conflicting
profile assignments and changed deployment identities are rejected before work
starts. The deployment's `parallelism` field records the local worker/account
counts. Kaggle controls queue delays and session start times separately.

For a new or repaired account, prepare a private hardware qualification with
`python -m tools.build_kaggle_gpu_account_probe --round-id UTCSTAMP --all-accounts`
or select explicit usernames with `--accounts`. The `personal` profile resolves
to `yasharrshahir`; no shared account switch is needed. Preparation alone does
not submit work. Use the returned jobs/state paths with the launcher actions:

```powershell
python -m tools.kaggle_parallel_vision --jobs JOBS --state STATE --action preflight
python -m tools.kaggle_parallel_vision --jobs JOBS --state STATE --action submit
python -m tools.watch_kaggle_vision --jobs JOBS --state STATE --interval 10
# After every job is terminal, preserve the complete small probe outputs:
python -m tools.kaggle_parallel_vision --jobs JOBS --state STATE --action download
python -m tools.kaggle_gpu_qualification --jobs JOBS --state STATE
```

Choose a new lowercase UTC stamp such as `20261111t154023z` for each probe batch.
Do not submit another batch to work around a queued or ambiguous submission.
The familiar watcher routes explicit probe manifests to the seven-or-more-account
probe view; `Ctrl+C` closes only the viewer. The Python command above works
without enabling PowerShell scripts. Where PowerShell scripts are already
permitted, `tools/start_kaggle_dashboard.ps1 -Jobs JOBS -State STATE -Interval 10`
opens the same view.

The qualification recorder verifies the prepared notebook fingerprint, exact
version/account, terminal state, artifact SHA256 hashes and real per-device CUDA
activity. It stores results in the workspace's
`../work/kaggle_parallel_vision/account_gpu_qualification.json`, outside Git.
Both preflight and submission reject GPU work on an account whose latest recorded
probe failed. CPU work and qualification probes remain available; recording a
new successful probe enables the account again. Older evidence cannot overwrite
a newer result. An account with no matching record is labeled `unverified`;
remaining quota alone is not hardware qualification.

Queue status, `RUNNING`, and measured GPU activity are distinct observations.
Short tests can pass on every account without overlapping on all of them.
The live display marks completed/stale device samples `LAST`, never `LIVE`.
The observed six successful accounts, failed backup, source/artifact hashes and
three-account activity overlap are preserved in
`research/KAGGLE_PARALLEL_GPU_VALIDATION_20261111.json`; these observations are
not a platform concurrency limit.

The browser monitor is `http://127.0.0.1:8767/?view=live`. Under the adopted
registered-profile policy it discovers the newest submitted batch on each
refresh and retains older active jobs across batches. All assigned accounts,
including a failed backup, remain visible. Ended jobs show their last measurements
and completed-batch results open automatically. Server polling is every 15 seconds
on this workstation; the browser updates sample ages every second. The former
8771 account-page port redirects here. It does not submit, retry or cancel jobs.
Use `python -X utf8 -m tools.kaggle_live_portal start` to launch the detached,
self-updating service and `status` to inspect it. Repeating `start` reuses the
running service. No GPT turn, open terminal or manual JSON edit is involved.
Official CLI reads run independently: latest status every 30 seconds, recent
notebook inventory every 60 seconds, quota every 120 seconds. Up to ten recent
notebooks are listed per account; active candidates among the three newest can
be discovered without local manifests. The SDK confirms their version before
reading exact status/logs. The UI and API age cached measurements when served.

The research tree uses `?view=tree` on the same port. Visible clients fetch every
15 seconds and reconcile current exact-version leaves while preserving historical
branches, selections and protected bests. Its semantic journal changes only for
new runs/batches, phase or completed-batch changes, preservation and validated
review evidence. Poll clocks, GPU samples, quota and logs do not create research
achievements. A completed job stays pending preservation/scientific review.
The current-position panel separates last-read and last-effective-change times,
shows recent observed steps and warns on failed/stale reads or history-save errors.

`tools/collect_kaggle_vision_results.py --inputs OUTPUTS --jobs-manifest PATH --output COMPARISON`
validates the intended three final jobs and writes comparison JSON, Markdown and
CSV. Use `--allow-partial` for diagnostic reports before all conditions finish.
Kernel completion alone never establishes a valid scientific result.

The read-only `tools/watch_kaggle_vision.py` monitor automatically finds the latest
submitted batch. Interactive terminals show an in-place Rich dashboard with the
Tehran clock, submission age, current condition/representation and confirmed
image counts. Fitting has no percentage or ETA because the notebook does not log
individual solver iterations or CV folds. `--details` adds logs when screen space
permits, `--once` prints a static snapshot, and `--plain` retains the text view.
Ctrl+C closes the viewer without cancelling any Kaggle run. Rich is optional;
the plain view is used when unavailable or when output is redirected.
All registered accounts are visible, including unassigned backup profiles. The
three evaluations retain their own job cards; `thisisyrs` is shown as a backup
with no Vision job assigned. That label refers to this batch, not unrelated
notebooks on the account. A large terminal shows the full account roster; compact
terminals keep the backup account visible beside the three active-job cards.

The dashboard reads exact-version artifact inventories from
`artifact_inventory/<job>.json` beside the deployment state. It separates learned
readout models, feature arrays, predictions, reports and checkpoint files, and
shows which files have verified local copies. `--details` exposes file names and
the backup folder link when the terminal has enough space. The inventory check
time is separate from the job-status refresh time. The viewer remains read-only;
the backup command or the existing scheduled follow-up owns downloads.

```powershell
python tools/vision_artifacts.py --jobs dist/kaggle_parallel_vision/20261028t144921z/jobs_manifest.json --state ../work/kaggle_parallel_vision/20261028t144921z/deployment.json --download --retain-live-logs --input-weights-root ../work/dataset_directory_review_20261026/content/multi-choice
```

This preserves **all published outputs**, including feature caches, under
`artifact_backups/`, uses resumable partial files and verifies final SHA256 hashes.
Short local file names map to original remote paths in the inventory so Windows
path-length limits do not lose nested models. Live log captures are retained
separately. Matching local frozen SNN inputs are copied under `input_weights/`;
they are not newly trained output weights. Empty output listings for a running
version mean **not yet published by Kaggle**, not proof of an empty working folder.
Files that Kaggle does not expose cannot yet be downloaded.

GPU hardware assignment and utilization are different fields. The current Kaggle
API connection does not provide a live resource feed. `vision_gpu_telemetry.py`
can read a separate measurement at `telemetry/<job>.json`, validating exact notebook
and version, trusted source and a timestamp at most 90 seconds old. Missing or
stale data is labeled explicitly; it never becomes zero percent. Current frozen
runs have no such publisher. The diagnostic scikit-learn fits execute on CPU, so
GPU utilization alone would not establish whether fitting is progressing.

`tools/add_kaggle_backup_account.py` accepts a token through a hidden prompt,
verifies its account, and stores it in Windows Credential Manager with Kagitch
profile metadata. It does not switch accounts, grant dataset access or submit a
notebook. The fourth profile, `thisisyrs`, was registered as a backup and is now
also authorized for independent fitting diagnostics.

## Independent fitting performance diagnostics

`tools/prepare_vision_fit_benchmark.py` prepares a separate private diagnostic
using the unchanged source ZIP, fixed four-class checkpoint, clean TRAIN and clean
TEST images. It does not modify the three production jobs. The benchmark measures
the same 12,000-feature representations, dense versus CSR storage, exact removal
of TRAIN-zero columns, native threading and primal/dual solvers. TRAIN-standardized
LogReg is explicitly a different objective. Its optional CUDA optimizer preserves
the regularized-bias OVR objective in float64 and is experimental, with a strict
gradient convergence gate. It does not automatically replace the reference probe.

Every fit runs in its own bounded subprocess with per-class progress, CPU/RAM
samples, immediate saved results and no valid accuracy on failure or timeout.
GPU measurements are printed every ten seconds and distinguish GPU 0 from GPU 1.
Classic scikit-learn LogReg and LinearSVC remain CPU computations regardless of
Kaggle's assigned GPU. Solver iterations across different algorithms are not
equivalent work units. Compare converged training objectives and predictions
before considering an equivalent faster configuration; do not select by TEST.

The dashboard reads the separate diagnostic states from `fit_benchmark/`,
`fit_benchmark_gpu/` and `fit_benchmark_verified/` beside the parent deployment.
They never enter the four-condition scientific comparison. The account strip
stays directly below the title even in compact terminals; the expanded account
table shows benchmark GPU measurements separately from original-job telemetry.
The `thisisyrs` batch GPU requests currently fail with CPU-only Torch even after
the user confirmed working manual GPU access. Those attempts and their outputs
are retained. The independent `yshahir` diagnostic has confirmed Tesla T4 access.

The completed full four-class reference benchmark measured these **solver fitting
times**, excluding interpreter startup and model serialization:

| Representation | Reference raw LogReg | One CPU thread + TRAIN-zero-column removal | Clean TEST accuracy |
|---|---:|---:|---:|
| Temporal potentials | 27.17 s | 23.83 s, dense | 97.22% in both |
| First-event counts | 1.48 s | 0.72 s, CSR | 88.89% in both |

The masks are learned separately for each TRAIN representation/time-prefix and
reused on matching TEST inputs. Raw C=1, OVR, liblinear, tol=1e-4 and seed=0 stay
fixed. Training objective differences were small and TRAIN predictions agreed.
These are optional measured configurations, not changes to the three running jobs.

Both standardized squared-hinge LinearSVC variants at C=2.4 reached the 60-second
diagnostic cap on both representations. The production grid invokes up to 62
estimator fits per representation including retries; its single broad fitting
message cannot reveal the current fold. This makes the CPU SVM search the strongest
explanation for the original delay, without establishing their exact process stacks.

A separate **local Windows CPU** exploratory raw linear-kernel SVC completed all
30 grouped-CV fits, refit and backup in 3.90 s for potentials, selecting C=0.03 by
TRAIN validation. Its clean TEST score was 90.28%. It uses OVO hinge loss and an
unregularized intercept, so it is a different quality probe. Fast Ridge and scaled
kernel-SVC alternatives were also measured and retained separately. None replaces
the reference by selecting on TEST scores.

The GPU extractor processed 1,640 clean images in 99.23 s, including 59.35 s of CPU
preprocessing and 34.29 s of synchronized convolution work. The code uses `cuda:0`;
the second T4 has no assigned work. The experimental CUDA LogReg failed convergence
for potentials and took 15.01 s end to end for event counts, versus 2.25 s for the
CPU sparse variant. Allocating more GPU time is not a demonstrated fitting speedup.

For subsequent runs, publish verified frozen GPU features once, fit raw LogReg on
CPU with one native thread, and run the expensive SVM comparison separately with
per-fold progress, saved results and explicit time limits. Both original SVM and
LogReg remain available for scientific comparison. No existing run was stopped.
