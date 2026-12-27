# Multi-choice decision making and confidence

## Final model and independent R10 results

[Two-stage model and replay](publication/two_stage_r10/README.md) · [Results by condition](publication/two_stage_r10/results/cells.csv) · [Figures](publication/two_stage_r10/figures/independent_R10.pdf) · [GPU downloads](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-two-stage-20261227) · [Active manifest](publication/current.json)

Both tasks use a two-stage fit. The first stage fits accuracy and decision time. The second fits sigmoid confidence with decisions fixed. All parameters were locked before running ten new simulation repeats per task. Human targets and images remain the same.

| Task | Accuracy MAE (pp) | DT MAE (ms) | Confidence MAE | Technical checks |
| --- | ---: | ---: | ---: | ---: |
| Three choices | 4.603 | 48.955 | 5.214 | 10/10 |
| Four choices | 2.786 | 34.726 | 4.298 | 10/10 |

Run `python publication/two_stage_r10/replay.py` from this directory with NumPy to verify the current package. [Load the model outputs](publication/two_stage_r10/README.md#use-the-results) or inspect [per-repeat diagnostics](publication/two_stage_r10/results/repeats.csv).

## Previous model and archived analyses

[Snapshot before the change](https://github.com/YasharRS/MultiChoice_model/tree/r10-before-two-stage-20261227) · [Previous GPU files](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-gpu-20261220)

The following reproduction commands and analyses refer to the previous release. They retain the original simulation seeds, readers and reference outputs.

[Analysis catalog](analyses/README.md) · [Figure 4 follow-up](analyses/01_behavior/N01_figure4_cow/analysis.md) · [Evidence and update guide](analyses/GUIDE.md)

[Previous model](publication/r10/README.md) · [Selection losses](research/r10_review/conv3_selection_losses.md) · [GPU downloads](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-gpu-20261220)

### Reproduce the previous ten-repeat analysis

Start at the repository root with Python 3.12 and the [replay dependencies](publication/r10/requirements-replay.txt). The first command checks source and aggregate file hashes. The second downloads and verifies the original GPU evidence. The last two check sensory inputs, read out all ten repeats and verify the selected visual groups. Choose new folders outside the repository for assets and results.

```sh
python publication/r10/replay.py
python research/r10_review/fetch_release.py ../r10-assets
python publication/r10/replay.py --assets ../r10-assets --out ../r10-results
python publication/r10/selection/verify.py --assets ../r10-assets
```

| Task | Images | Paths | Conv3 memberships | Distinct units | Decision neurons | Selective group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three choices | 540 | 5,400 | 142 | 141 | 3,000 | 360 |
| Four choices | 720 | 7,200 | 798 | 770 | 4,000 | 480 |

The archived GPU events define the reference. The vision model uses thresholds of 5 for Conv1 and Conv2 and saved channel thresholds for Conv3. The earlier `python -m vision` workflow uses scalar thresholds, and the generic `decision/` defaults describe a 2,000-neuron circuit. Use [the R10 entry points](publication/r10/README.md) for the previous release.

These are fitted-data comparisons. Repeating simulations measures stability on those images and cohorts. Three-choice repeat 10 retained 395 of 418 defined cases against a minimum of 398 under a documented exception. [Review the results](research/r10_review/README.md), [inspect the frozen registration](https://github.com/YasharRS/MultiChoice_model/tree/c207243796121c2ee760324b3dde952b1f9d9fbc) or [open the manuscript with authorized access](https://github.com/YasharRS/multi-alternative-model-manuscript).

See [verification, data access and trained parameter recovery](research/r10_review/REPRODUCIBILITY.md). The exact version of the behavioral task used during data collection is unknown.

## Compare Wang with a simple accumulator

The [Appendix H guide](publication/wang_simple/README.md) covers the three- and four-choice comparison, Table S5 and Figure S21. Use the same GPU downloads as above. The comparison reads the frozen Wang results and generates independent sensory spikes for the accumulator. The public commands work with aggregate human targets. The guide identifies which statistics require authorized participant records.

## Supplementary analysis and notebook

The [paper checks](research/paper_checks/README.md) reproduce the confidence-mask and display timing analyses with authorized behavioral data. The [three-choice notebook](research/notebooks/README.md) includes the historical two-GPU launch code. Its default mode checks the embedded files offline and leaves GPU execution disabled.

## Archived research tools

See also the [historical pilot sources](research/historical_k3/README.md). The following material records earlier development work, including pilots, notebook runners and optional monitoring tools. Dated research goals and their status fields apply to their original stages. The active version is identified at the top of this page.

This repository contains the independent vision runner and the historical
combined notebook. Both original projects are preserved in Git history.

## Independent vision runner

[`vision.ipynb`](vision.ipynb) runs the shared three/four-class frozen-vision
implementation in [`vision/`](vision/), based on the supplied executed v31
notebook. It fixes inconsistent Conv3 padding and noise-reporting dependencies,
separates task checkpoints/caches, and compares reference/gray-background
preprocessing with linear probes on potentials and first-crossing events.

See [`VISION_README.md`](VISION_README.md) for Kaggle setup, output semantics,
the tested interfaces, and the source bundle. This runner does not train the SNN
or execute the Wang/subject-fit sections. The combined notebook below is retained
unchanged as a separate historical pipeline.

## Full Wang circuits and behavioral research

The modular implementation now also includes:

- [`decision/`](decision/): full spiking three-/four-choice Wang circuits and
  CPU/CUDA fidelity checks; see [`requirements-wang.txt`](requirements-wang.txt).
- [`bridge/`](bridge/): frozen Conv3 event pooling and class-evidence connectors;
  see [`BRIDGE_COMPARISON_README.txt`](BRIDGE_COMPARISON_README.txt).
- [`behavioral/`](behavioral/): human-data provenance, preprocessing, empirical
  report layers, and staged fitting; see [`HUMAN_PILOT_README.md`](HUMAN_PILOT_README.md).
- [`tools/`](tools/): private Kaggle submissions with isolated account
  authentication, exact-version artifact preservation, and terminal dashboards.
- [`tests/`](tests/): checks for model fidelity, data alignment, convergence,
  leakage prevention, and execution safeguards.

This is an in-progress research snapshot. Completed GPU executions and passing
software checks do not establish a satisfactory fit to human behavior. The historical
pilot screened frozen models; the iterative fitting and training comparison is
being developed separately. Existing reference weights and notebook versions are
preserved rather than overwritten.

Generated outputs, human observations, trained weights and credentials remain in
local/private research storage. Git tracks source code and reproducible execution
tools; it is not the artifact backup or an automatic Kaggle synchronization.

## Iterative pooled-human study

[`behavioral/research/`](behavioral/research/) adds source-grouped and
subject-grouped five-fold internal validation for the same 20 subjects per task,
a pre-search human-to-human discrepancy benchmark, and both parametric and
histogram confidence calibration. Historical holdouts are explicitly reused;
these comparisons are not independent final validation. The existing neural
screen bank covers only five source images per class. Full stimulus coverage,
reference/null comparisons and independent neural repeats are still required
before accepting a human fit.

[`vision/research_training.py`](vision/research_training.py) compares masked,
gray-pixel noisy STDP and reward-modulated STDP with frozen Conv1/2. Learning and
checkpoint selection use separate visual TRAIN source groups. Canonical image
IDs bind the masks, including the four-class pear `-0.00.jpg` derivatives; PNG
TRAIN aliases are preferred where present. Learning runs reserve time for saving
and are supervised by an outer deadline. Initial, latest and validation-selected
weights are distinct; a saved baseline is not evidence of successful retraining.
Checkpoint metadata includes a training cursor and policy counters; automated
checkpoint restoration is not yet implemented.

The browser portal is the primary live display at
`http://127.0.0.1:8767/?view=live`. Its background process reads Kaggle directly;
closing this chat or browser does not stop polling or GPU jobs.

```powershell
python -X utf8 -m tools.kaggle_live_portal start
python -X utf8 -m tools.kaggle_live_portal status
```

The launcher starts one detached service or reuses the running one. The normal
`start_kaggle_dashboard.ps1` entry also selects the portal; `-Terminal` explicitly
requests the optional terminal diagnostic. Frontend files are served from the
repository, so no manual copy into runtime folders is required.
The service follows registered accounts independently of the current research
goal's manually recorded plan.

The **Kaggle Live Dashboard** desktop shortcut uses the terminal viewer. You
can also run `tools/start_kaggle_dashboard.ps1 -Live` in PowerShell. It watches
recent notebooks and known project runs using the official Kaggle CLI with each
registered Kagitch profile. Pass `-Once -Plain` for a single text snapshot.
With the notebook owner's profile active, `kagitch kernel logs owner/notebook -f`
streams its logs in a separate terminal tab.

Exact-version SDK status/logs are polled every 15 seconds. Independent official
CLI workers cross-check latest-version status every 30 seconds, discover recent
owned notebooks every 60 seconds and read account quota every 120 seconds.
Discovery is bounded to ten recent notebooks per account; the three newest are
checked for active external jobs. Such jobs get an SDK-verified version before
being monitored. CLI latest-version status stays separate from pinned-version
status. Slow CLI calls never block the exact-version polling loop.

Provider timestamps, automatic-worker health and stale/error indicators are
visible. GPU use comes only from validated notebook measurements; historical,
queued, failed or stale samples cannot claim to be live, including cached API
responses after a refresh failure. Terminal dashboards remain optional diagnostics.

The research tree at `http://127.0.0.1:8767/?view=tree` uses the same automatic
feed. Its current-position panel and dynamic run branch follow exact versions,
phases, completed batches, identity-bound preservation inventories and validated
review records. The last meaningful change is separate from the last read.
The bounded journal survives service restarts in
`../work/kaggle_live_portal/research_tree_state.json`; its times record when a
change was observed. Runtime completion never changes a protected best result.
Fresh running/compiling observations also mark the exact node and its ancestor
path, with the current phase and a jump-to-active control. Parallel jobs have
separate markers. Failed, missing or older-than-90-second reads remove execution
markers while preserving research history.
New research workflows must expose their producing records to this reader; see
`AGENTS.md` for the ongoing research-update requirement.

### Default parallel Kaggle execution

Use the locally registered Kagitch profiles with the shared
`tools/kaggle_parallel_vision.py` launcher. Each account authenticates separately;
local concurrency follows the prepared job count. Registered accounts on this
workstation do not require a new OAuth client, repeated owner consent or manual
notebook handoff. Parallel independent work uses the verified accounts, with
fresh quota, private-input access and storage checks before dispatch.

The [parallel execution guide](VISION_README.md#parallel-private-kaggle-runs)
documents preparation, preflight, submission, preservation and GPU qualification.
The [recorded hardware test](research/KAGGLE_PARALLEL_GPU_VALIDATION_20261111.json)
verified six accounts with two T4s each. `thisisyrs` failed and remains blocked
for GPU work until a new successful qualification is recorded. Three overlapping
compute windows in that short test are an observation, not a concurrency cap.

```powershell
python -X utf8 -m tools.watch_kaggle_vision --jobs JOBS --state STATE --interval 10
```

Use `http://127.0.0.1:8767/?view=live` for the browser monitor. It follows the newest
submitted batch and other active jobs automatically, showing every assigned
account, exact-version status, worker progress, logs and GPU measurements.
Queue status, running notebook status and measured GPU activity are separate.
Completed samples are historical. Old account-page bookmarks redirect to this
view; manual upload, receipt and OAuth panels are no longer served.
Kagitch provides the isolated profiles/credential storage. Submission, exact
version status, log streams and the parallel monitor use the official Kaggle SDK.
The official Kaggle CLI supplies supplementary status/quota reads in older
research views. Monitoring never switches the shared active Kaggle account.

The matched connector/input pilot uses `tools/build_coupling_readout_bank.py`,
`tools/fit_coupling_humans.py`, `tools/review_coupling_humans.py` and
`tools/summarize_coupling_human_study.py`. It compares each physical model with
the same noisy stimuli and random slots, selecting readout and confidence rules
inside outer TRAIN only. Its R1 subset baseline is freshly calibrated; scores
are not compared directly with the full-image R10 reference. The independent
review reconstructs inner screening, converged calibrations and outer scores
before publishing figures. A small aggregate improvement cannot promote this
pilot or satisfy the full human-fit goal.

Prepared jobs and generated results are excluded from Git. Submitted notebooks
retain their own source hashes; later source commits do not alter running jobs.

## Intrinsic Wang parameter fitting

[`decision/tunable.py`](decision/tunable.py) is a separate full-size variant;
the reference in `decision/model.py` is preserved. It exposes recurrent
`w_plus` (with the reference `w_minus` rule), inhibitory conductance scaling,
NMDA decay time and background Poisson-rate scaling as executable run arguments.
Every replica retains 1,600 excitatory and 400 inhibitory cells, independent
nonlinear NMDA gates, the 0.5 ms recurrent delay, 0.1 ms Euler steps and float64.
Changing a candidate does not require recompiling the full circuit.

[`decision/tunable_validation.py`](decision/tunable_validation.py) checks the
default against the original implementation, nondefault parameters against dense
graphs, heterogeneous replica isolation, and CPU/CUDA state/spike parity after
compiled parameter replacement. GPU searches must pass this gate on the assigned
device. Short numerical parity does not establish a satisfactory behavioral fit.

`tools/build_wang_intrinsic_jobs.py` prepares private two-account searches with
the original frozen SNN/checkpoint and clean-TRAIN connector. Each circuit
candidate receives 20 background controls, equal/rotating preference controls,
and ten source images per class at all five noise levels. Ineligible thresholds
are excluded when more than one background replica crosses them. Recorded
earlier attempts count toward a four-hour account/round budget; each notebook
has at most one hour, with five minutes reserved for saving.

`tools/collect_wang_intrinsic.py` independently reconstructs raw neural inputs,
parameter identities, parity fixtures, population counts and all readouts before
`tools/fit_intrinsic_humans.py` performs pooled-human internal validation locally.
`behavioral/research/intrinsic_search.py` proposes subsequent Bayesian candidates
from measured validation losses. Surrogate predictions only guide proposals;
reported neural results must come from the full spiking circuits. Full noisy
stimulus coverage and independent repeat confirmation remain required after
screening. This development is in progress, not a claim of successful human fit.

[`decision/extended.py`](decision/extended.py) additionally exposes selective
recurrent excitation and the excitatory membrane time constant. The six-dimensional
search changes actual circuit equations and conductances, separately for each
task; the observation layer is calibrated afterward. Equal-input/default/dense
and mixed-replica CPU/CUDA checks precede every extended native bank.

## Frozen SNN and noisy-TRAIN connector branch

`tools/audit_noisy_visual_train.py` checks canonical visual TRAIN identities,
foreground masks, noise levels and separation from visual TEST. The private
`vision/noisy_train_cache.py` worker preserves the original checkpoints and
reference preprocessing. It uses existing four-class noisy TRAIN images and
generates deterministic, masked three-class gray-pixel TRAIN augmentations.
The two histories are recorded separately; human observations are never uploaded.
Thresholds 0.5 and 2 produce first-event global/regional summaries without saving
the complete spatial spike tensor or retraining any SNN layer.

`tools/collect_noisy_visual_train.py` independently checks full source/noise
coverage, exact clean-cache reproduction, unchanged weights and event geometry,
then materializes hash-bound sparse CPU matrices. `bridge/augmented_evidence.py`
provides separately identified noisy-TRAIN Ridge/soft mappings. An optional
causal signed integration mode is connector memory, not repeated original spikes.
Zero input remains zero, and the positive scaling percentile uses clean TRAIN.

`tools/fit_augmented_connectors.py` keeps every noise derivative of a source in
the same validation fold and selects from five source folds of noisy visual
TRAIN. Test images and human outcomes do not select these mappings. The local
queue reserves at most two one-thread workers and yields to native Wang human
fits. These connector diagnostics are separate from intrinsic Wang optimization;
better visual validation accuracy alone is not evidence of a better human fit.

`tools/prepare_augmented_evidence.py` locks the TRAIN winners before producing
diagnostic clean/noisy class-evidence arrays. `bridge/evidence_capsule.py` loads
these arrays without Torch, checks the original checkpoint and mapping hashes,
and requires complete image/noise coverage with identical row order across
mappings. `behavioral/research/connector_plan.py` and `connector_gpu.py` provide
an explicitly separate sensory provider for the full, parameterized Wang graph.
Variable input durations are checked against the compiled stimulus envelope;
the historical intrinsic jobs retain their original input path and envelope.
These interfaces alone do not establish that a new connector has been simulated
or fitted to human data.

The temporal extension in `bridge/temporal_evidence.py` fits signed, bin-specific
Ridge contributions using sparse whole-image designs and training-fold RMS.
It retains causality at inference. Each numerical fit is reused for instantaneous
and signed-integrated drive; failed convergence yields no validation score.
`tools/materialize_augmented_regions.py` recovers the already verified regional
TRAIN events without rerunning the SNN. Its proof remains bound to the original
full cache verification. Temporal CV has separate immutable models and reports.

`tools/build_robust_wang_jobs.py` prepares a subsequent controlled sensory-family
round only after the bounded intrinsic search ends and is reviewed. Native
workers receive spike-derived evidence, mapping metadata and digests; complete
mapping matrices stay in the local recovery bank. The collector regenerates the
sensory evidence from those matrices and original SNN caches before trusting
any saved neural readout. A preparation or a completed visual CV is not a
successful native Wang execution or human fit.

`tools/propose_capsule_intrinsic.py` and `run_capsule_intrinsic_search.py` perform
a controlled six-parameter Wang search with the new spike connector, sensory
gain, contrast and duration fixed. Actual recurrent excitation, inhibition,
NMDA decay, background drive, selective recurrence and excitatory membrane tau
vary in full 2,000-neuron circuits. Eight Sobol points precede at most sixteen
Bayesian proposals. Measured human CV guides proposals; a surrogate is never
reported as a neural result. The reference uses original Wang dynamics with
the same connector. Historical original-connector results remain separate.
All attempted GPU time counts toward the existing account-round budget.

For a separately locked activation-profile bank, `--sensory-spec` binds the
mapping, gain, contrast and duration before the same six Wang parameters vary.
The convolution weights and activation settings then stay fixed throughout that
search. `--prefix` isolates its controller, native banks and local human fits;
`--bayes-batches` limits further proposals within the remaining account budget.
The collector reconstructs every sensory schedule from the corresponding frozen
SNN features, including the separately verified activation-profile TEST cache.

`--private-bundle-inputs` keeps notebooks small by mounting a hash-named private
source capsule owned by the executing account. The uploader checks existing
versions before creation, verifies privacy/version/file identity, and never
grants access or uploads human records. Workers verify the complete source hash
before extraction. A source capsule or queued notebook does not establish GPU
access, successful simulation or successful behavioral fitting.

`audit_wang_evidence_timing.py` and `audit_wang_timecourse.py` distinguish the
information available before the original first crossing from later causal
population states. Fixed-time state decoders are diagnostics, not revised
behavioral decisions or bounds on all information in the SNN.
`build_gated_readout_bank.py` tests a new, explicit decision-availability rule
at fixed fractions of the modeled evidence window. Zero delay must reproduce
every original outcome; true ties and timeouts remain unanswered. Neural
latencies retain the original input-onset origin. These are multiple readout
views of the same physical trajectories, never new neural repetitions.

`profile_wang_search_history.py` profiles that same prespecified readout family
for each physical circuit before Bayesian acquisition. All views of one
trajectory contribute one six-parameter circuit observation. Coarse moments
rank proposals; they are not accepted converged fits. `run_profiled_wang_batch.py`
runs at most two new circuits per task once, within the existing account budget,
then preserves, independently verifies and calibrates their actual spiking
results. The sensory mapping and gain/contrast/window remain fixed throughout.

`audit_choice_sampling.py` provides a conditional human-frequency sampling
reference for finite neural-path counts. It is neither a Wang prediction nor
a lower bound or replacement for the registered human acceptance bands.
`repeated_plan.py` prepares full clean/noisy, ten-to-twenty-path slot/shard
plans with a fresh native seed. `build_repeated_wang_job.py` prepares a shard
only from a verified native result and ten converged human CV folds; it does
not upload or submit. The worker freezes circuit and readout, and saves both
canonical and selected readouts alongside raw spikes. The independent collector
reconstructs the entire plan/input/readout. `merge_repeated_wang.py` rejects
missing shards, reused per-image native streams and changed model locks.
This infrastructure is not evidence that full repeated GPU evaluation ran.

The separate dual-GPU probe is experimental. Adoption requires a full-size
CPU/CUDA gate on each physical device and unchanged native spikes under
sequential/concurrent execution, followed by actual measured timings. Unit
tests and a GPU assignment alone do not validate that execution path.

`deduplicate_verified_artifacts.py` can share storage for byte-identical binary
files in terminal, fully verified artifact inventories. Every archive path,
payload hash and inventory is retained. Such archived payloads must remain
immutable; create new files or replace atomically when changing data.

The frozen-layer and excitability audits isolate preprocessing/activation
problems without changing convolution weights. Published raw summaries are
independently verified before TRAIN source-grouped probes. Global summaries
screen activation settings economically; their accuracy is a visual diagnostic,
not a human-fit score or proof that other SNN information is absent. These
audits do not change a running Wang experiment's fixed sensory inputs.

The TRAIN region materializer also supports the independently selected frozen
activation thresholds. `fit_activation_connectors.py --family linear_shared`
compares temporally shared Ridge weights on global or regional spike summaries,
with the same five source folds and mean-loss regularization. All thirty bins
remain available at inference. TRAIN diagnostics do not establish native Wang
performance or a fit to human behavior, and never alter a submitted sensory bank.

`prepare_joint_evidence.py` locks explicit TRAIN-selected connector cases, each
with its weight and metadata digests, before transforming the existing TEST
features. `propose_joint_wang.py` jointly varies six actual Wang parameters,
sensory gain, contrast and duration, plus the registered connector hypothesis.
Rate-domain violations are rejected before GPU dispatch; no schedule is clipped.
The original global-temporal/Wang input is kept as an unchanged control.
`run_joint_wang_stage.py` dispatches one reviewed stage once, preserves every
published file and independently verifies spikes before local human fitting.
Its new preferred-control eligibility is applied to reference and candidate
readouts alike. This is a minimal technical responsiveness check; the registered
human-fit bounds and held-out calibration objective remain unchanged.

`tools/build_activation_train_job.py` locks an activation setting using only
the small visual TRAIN screen, then confirms it on all clean/noisy visual
TRAIN sources. The collector checks identical source pixels, generated noise
and exact reproduction of the earlier selected-source activation summaries.
Convolution checkpoints stay original. Separate mean-loss temporal Ridge CV
uses `alpha=lambda*N_train`, including each fold and the full refit, with its
own provenance. The historical fixed-alpha objective remains unchanged.
`run_activation_connector_fits.py` waits for a free Wang fitting window and
uses the shared two-process limit. Human rows and TEST never select this map.
The dashboard can read preserved exact-version progress when a short live
stream replays an older prefix; GPU samples still expire after 90 seconds.

Selected-model relationship audits reconstruct each saved, converged source
and subject validation fold and verify its numerical loss before reporting
image-specific confidence, accuracy and timing agreement. Subject folds do not
create new neural replications. Descriptive 10/10-person split reliability
provides context for image correlations; it never replaces the registered
pre-search summary-distance bounds. Circuit selection used the same internal
folds, so these reports are explicitly neither nested nor independent tests.

## Combined notebook

[`multichoice_model_merged.ipynb`](multichoice_model_merged.ipynb) contains all
83 cells from the original priority v34 notebook and all 75 cells from the
MC-project notebook. It offers two exclusive execution modes in its first code
cell:

- `MERGED_PIPELINE = "priority_v34"` runs the v34 vision-to-Wang behavioral-fit pipeline.
- `MERGED_PIPELINE = "legacy_mc"` runs the older vision, Brian2 decision, and behavioral-fit pipeline.

The default is `None`, so Run All stops before either pipeline makes changes.
Choose a mode and restart the kernel before running it or switching modes.
Original cells are tagged with their source commit and cell index. Notebook
outputs are cleared so results from different runs are not mistaken for results
of the combined notebook. The two modes preserve distinct scientific methods;
they do not silently mix their decision parameters.

The combined copy updates the legacy behavior-data paths to the current
`MultiChoice_project` analysis branch and uses separate legacy working folders.

## Relationship to Kaggle

The [`Multi_Alternative_DM` Kaggle notebook](https://www.kaggle.com/code/yasharrs/multi-alternative-dm)
is the source of the v34 snapshot preserved in commit
[`2bcde052`](https://github.com/YasharRS/Multichoice_model/commit/2bcde052565d9baf3e32c6169f3c02c18fe36855).
The `priority_v34` mode in this repository's combined notebook comes from
that snapshot. The `legacy_mc` mode comes from `MC-project` instead.

**These are related copies, not an automatic GitHub–Kaggle sync.** The current
Kaggle notebook was checked on 2026-10-26: it has 95 cells, compared with 83
in the v34 snapshot, and does not contain this repository's `MERGED_PIPELINE`
selector. Changes made on Kaggle after v34 are not automatically present in
`multichoice_model_merged.ipynb`; edits to this repository do not automatically
update the Kaggle notebook. Compare and intentionally transfer changes before
treating either copy as the latest version of the other.

The Kaggle notebook currently lists `yasharrs/eth-animal` and
`yasharrs/multi-choice` as dataset sources. The combined notebook also reads
behavioral data from the separate `MultiChoice_project` GitHub repository when
that pipeline runs. These data dependencies do not synchronize notebook code.

## Original sources

The original files were removed from the current tree after the combined
notebook was verified. Their exact contents and full commit histories remain
reachable through this repository:

| Original project | Commit | Historical file |
| --- | --- | --- |
| `Multichoice_model` | `2bcde052565d9baf3e32c6169f3c02c18fe36855` | [`multichoice-model.py`](https://github.com/YasharRS/Multichoice_model/blob/2bcde052565d9baf3e32c6169f3c02c18fe36855/multichoice-model.py) |
| `MC-project` | `bfb2d23b4f96fcf6e3f101fed035d9ef1d7a6064` | [`multichoice_model.py`](https://github.com/YasharRS/Multichoice_model/blob/bfb2d23b4f96fcf6e3f101fed035d9ef1d7a6064/multichoice_model.py) |

The original `MC-project` `.gitignore` is also in its historical commit. Both
original commits are ancestors of this repository's main branch. The v34 file
is notebook JSON despite its `.py` suffix; the MC-project file is a Jupytext
Python export.

Later Kaggle changes are not part of either original GitHub commit.
