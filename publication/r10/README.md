# Archived R10 replay and original reference arrays

> **Archived R10 evidence.** The [current two-stage results and replay](../two_stage_r10/README.md) use independent simulation seeds. The files below remain tied to the original release.

Run from the repository root in a fresh Python 3.12 environment. Keep assertions enabled. These commands check the shipped sources, model outputs and aggregate references without loading participant records.

```sh
python -m pip install -r publication/r10/requirements-replay.txt
python publication/r10/replay.py
python -m pytest -q publication/r10/test_release.py
```

## Replay downloaded events and counts

Extract the two task archives from the [GPU release](https://github.com/YasharRS/MultiChoice_model/releases/tag/r10-gpu-20261220) under a common folder, shown here as `../assets`. Each folder named `3class` or `4class` should contain `conv3_first_bin.npz`, `input_capsule.npz`, `selected_pools.npz` and a `raw/` directory of native batches. Check the download manifest before extraction. Individual file hashes are in [artifact_sha256.json](artifact_sha256.json).

```sh
python publication/r10/replay.py --assets ../assets --out ../new-replay
python publication/r10/selection/verify.py --assets ../assets
```

Use an unused output directory outside the code and inputs. Add `--task 3class` or `--task 4class` to either command to check one task. Add `--inputs-only` to replay to reconstruct the sensory rates without native batches. Without assets, replay checks only file digests.

The full replay reconstructs sensory input from archived first events and unit memberships. It verifies the delivered input rates for every data trial, decodes spike counts using the fixed readers and compares every output array with the GPU run's saved analysis. Integer and categorical outputs must match exactly. Absolute tolerance for floating point outputs is 2 × 10⁻¹². Each task writes a `verification.json` receipt.

| Measure | Three choices | Four choices |
|---|---:|---:|
| Decision neurons / selective neurons per category | 3,000 / 360 | 4,000 / 480 |
| Conv3 memberships / distinct neurons | 142 / 141 | 798 / 770 |
| Images × repeats | 540 × 10 | 720 × 10 |
| Native batches | 50 | 60 |
| Output arrays checked | 23 | 25 |
| Accuracy MAE (percentage points) | 5.122 | 3.607 |
| Departure time MAE (ms) | 48.204 | 33.170 |
| Confidence MAE (points) | 7.154 | 4.293 |

All repeats are retained. Three-choice repeat 10 has 395 defined confidence reports out of 418 against the original minimum of 398. The reader correctly reports a failed guard. The [registration](https://github.com/YasharRS/MultiChoice_model/tree/c207243796121c2ee760324b3dde952b1f9d9fbc) records the approved exception. The released three-choice batch manifest reports 50 launches and preserves the historical first-worker count of 25 as a separate field.

## Selection and reference data

The [selection methods](../../research/r10_review/conv3_selection_losses.md) use fitted human accuracy cells. The default selection check rebuilds the three-choice candidate lists and verifies all 132 accepted changes. It verifies the four-choice selected membership loss against six recorded starts. To run the computationally expensive searches again, add `--search ../new-search`. Numerical tie breaking may depend on the platform. Published results always use the archived groups.

The `reference/` folder includes aggregate targets, class labels, stimulus IDs and masks. The `expected.npz` files contain model predictions and model summary statistics. The public four-choice protocol omits the previous job account handle. Historical hashes in that protocol describe the original execution environment. [source_sha256.json](source_sha256.json) identifies the public readers and reference files. The portable checks do not certify the private execution environment or rerun human preprocessing.

## Optional training and extraction on CUDA

Use a separate environment with [vision dependencies](../../requirements-vision.txt) and a compatible CUDA PyTorch installation. Archived training used PyTorch 2.11.0+cu128. Review the per-task `training.json`, `split.json` and `extraction.json` before a fresh run. Training checks the initial checkpoint. Extraction checks the selected checkpoint, its metadata, every image hash and pooled spike counts. Obtain authorized inputs separately. The required directory names and checkpoint marker are specified in [vision/config.py](../../vision/config.py) and [vision/checkpoints.py](../../vision/checkpoints.py).

```sh
python publication/r10/train.py --task 3class
python publication/r10/train.py --task 3class --execute --data-root ../images --weights-root ../initial --out ../new-fit
python publication/r10/extract_joint_conv3_first_bins.py extract --manifest publication/r10/3class/extraction.json --data-root ../images --checkpoint ../weights/3class/best.net --metadata ../weights/3class/best.json --output ../new-events.npz
```

Replace each task name for the four-choice case. The first command checks the multiwinner training settings only. Conv1 and Conv2 thresholds are 5. Conv3 restores 400 physical channel thresholds from metadata. The scalar settings 10 and 2 cap the calibration. Keep the original GPU arrays as the reference even when fresh JPEG extraction differs.

## Optional native simulation

These commands prepare separate, verified configurations and seeds. They do not start GPU jobs.

```sh
python publication/r10/simulate.py --task 3class --worker 0 --assets ../assets --out ../worker0
python publication/r10/simulate.py --task 3class --worker 1 --assets ../assets --out ../worker1
python publication/r10/simulate.py --task 4class --assets ../assets --out ../four
```

For a fresh simulation, add `--execute` to each command with a new output path. Use Linux, a working NVIDIA compiler and [Brian dependencies](../../requirements-wang.txt), with a writable `/kaggle/temp` scratch location. For the two three-choice workers set `CUDA_VISIBLE_DEVICES` to 0 and 1 respectively in separate processes. Each worker handles five repeats. The `compile_3class*.npz` pair initializes compilation only. The simulation then installs the selected 142-member input. The four-choice session handles ten repeats.

Fresh runs have their own source registrations. Keep their output separate from the immutable GPU release. These commands do not submit cloud jobs. Only the offline replay, selection checks, training settings and simulation preparation were verified during release preparation. New GPU runs require suitable hardware.
