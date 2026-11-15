# Selective Wang with original Conv3 training evidence

The approved protocol uses original `train_augmented` Conv3 activity only for
visual ranking, then uses the original `test_noisy` human archive for the
behavioral fit. The four visual sizes and up to four visual refinements are
locked before their native bank is scored. Only two memberships per task can
enter the full eight-dimensional round-one fitting. The round-one gate is
its best qualified full score at or below 1 after human–human normalization.
Rounds that need expansion double the target until the largest eligible
visual pool is covered, using choice-driven proposals and native feedback.

Each membership receipt records the locked neuron coordinates as flat IDs,
feasible mean input, per-pool factors and rate preview. Input calibration uses
an absolute Hz target with no historical rate reference. The common gain and
pre-Poisson Gaussian levels have the same smoke budget for every membership.
The final comparison includes zero Gaussian noise at the winning gain and
circuit, and the historical circuit with the identical new input. The older
historical input is also retained in the final benchmark bank.

Use the first circuit that passes exact synthetic controls, starting at the
midpoint of the registered intrinsic bounds. The same qualified circuit and
seven input settings screen each membership in both rounds. The full fit
starts from that circuit and 31 task-specific Sobol points before constrained
Bayesian search. The historical circuits enter the final comparisons.

## Execution paths

- `selective_train_first_events.py prepare` prepares a private training
  extraction from the exact CNN checkpoint and archived stimulus manifest.
  `collect` checks the exact private publication, counts and archived channel
  conservation before accepting its compact presence statistics.
- `run_selective_wang_protocol.py --prepare-only` validates original visual
  training and writes candidate input previews. `--watch` continues as the
  verified training cache and native results arrive. Its `--training` folder
  is the extraction root. The required `--workspace`, `--data-project`,
  `--source-run`, `--pool-file`, and `--out` arguments pin the existing inputs
  and give this experiment separate state. `--qualification-from` optionally
  reuses a verified v1 synthetic midpoint on the identical image slots and
  seed. Link each reused request directory under the new `jobs` folder so
  the dispatcher can read its existing reference result.
- The existing `joint_fit_gpu.py --remote --watch --limit 6` can serve the
  experiment's `$Run/jobs` folder. Only physical schedules, seed and circuit
  parameters go to the native worker. Human outcome arrays stay local. The
  dispatcher can use `--smoke-reserve-mib 184` for short searches on a nearly
  full disk. This setting uses a disk estimate checked against observed short
  banks. Only one terminal result is collected at a time across
  dispatchers. `--full-reserve-mib 160` adjusts the reserve for full-corpus,
  single-seed requests with up to two arms while keeping their normal
  temporary space estimate. The download verifier still applies its own
  128 MiB floor. With archive
  compaction enabled, frozen requests that use identical physical rate
  archives can share one on-disk copy. The source reconstruction receipt
  can also reuse those rates when they exactly match the rates packed for
  the private GPU version. Request paths and hashes stay intact.
- `audit_selective_wang_final_results.py --workspace $Workspace --data-project
  $DataProject --run $Run --write-report` rechecks native results against the
  frozen requests, exact private versions and replay receipts. It writes
  `native_result_audit.json` and checks the coverage and arithmetic of scores
  released in complete banks.

Each task writes its own `comparison.json`. A score on `test_noisy` describes
fit on that archive, which also contributes to model selection. A genuine
independent claim requires a separate untouched behavioral evaluation.

## Existing workspace dependencies

`--workspace` points to the workspace containing the joint-fit tools and
archived inputs. The controller reuses `fit_joint_conv3_wang.py` and its
metrics and rates loaders. Training extraction also uses `joint_fit_spatial_gpu.py`.
Native execution and audit use `joint_fit_gpu.py`, `joint_fit_gpu_worker.py`,
and `compact_joint_fit_backups.py` from that workspace. `--data-project`
supplies the pinned numerical backend under `Multichoice_goal38_restart`.
Use the host optimizer environment from `requirements-goal33-ax.txt` for the
intrinsic search. The generated native plans, exact version receipts, and
trained image and human-response data live in the experiment directories.
