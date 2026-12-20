# Reproducing the registered results

Use [the replay guide](../../publication/r10/README.md) for the two tasks. Run the commands below from the repository root with Python 3.12. The original GPU outputs are the reference for the paper. The CPU replay reads the archived tensors and verifies the fixed decision rules.

## Public evidence

Install the [replay dependencies](../../publication/r10/requirements-replay.txt). The [download manifest](downloads.json) pins the size and SHA-256 digest of each archive. The downloader verifies each archive before extraction and refuses to overwrite a different file.

```sh
python -m pip install -r publication/r10/requirements-replay.txt
python research/r10_review/fetch_release.py ../r10-assets
python publication/r10/replay.py --assets ../r10-assets --out ../r10-results
python publication/r10/selection/verify.py --assets ../r10-assets
python -m pytest -q publication/r10/test_release.py work/unit_wang_4class_R10_20261122_01
```

The two [three-choice](replay_3class.json) and [four-choice](replay_4class.json) receipts give expected dimensions and errors. This check uses 110 native simulation batches, 135,000 sensory rate values, 12,600 paths and 48 output arrays. All repeats count, including the disclosed three-choice coverage exception. A fresh simulation has its own identity and is a separate experiment.

The four-choice task numbers cow first and car second. The model orders car before cow. Use category names to reconcile them. The tuned stimulus set also supplied the performance estimates, so the results describe fit on those images.

## Recover the learned parameters

The optional update archive contains the learned changes to Conv3 and the original training metadata. The initial checkpoints and stimulus photographs require separate authorization. Obtain matching copies from the original research archive through the corresponding author. [Checkpoint hashes](learned_updates.json) identify the required starting files. A separate vision environment with CPU PyTorch is sufficient to restore the parameters.

```sh
python research/r10_review/fetch_release.py ../r10-assets --include-updates
python research/r10_review/restore_updates.py 3class ../initial/3class/saved_l3_robust.net ../r10-assets ../weights/3class
python research/r10_review/restore_updates.py 4class ../initial/4class/saved_l3.net ../r10-assets ../weights/4class
```

Use fresh output directories. The script verifies every trained tensor as part of the full state digest. PyTorch serialization can give an equivalent state different file bytes. Use the new folder's `extraction.json`, `best.net` and `best.json` together for the optional CUDA extraction. Original file identities remain in the release manifest. The exact stimulus order and JPEG checksums appear in each task's extraction manifest. Original photographs and task practice images are outside this distribution.

## Additional checks

The private historical protocol, R3 fixture and independent seal checks require an authorized copy of the original input and output tree. Set `MADM_ROOT` to that workspace and `MADM_POLICY_ROOT` to the original policy repository. Then rerun the four-choice tests above. A configured but incomplete workspace should fail. Without that configuration the data-dependent tests report explicit skips. The [supplementary analysis](../../work/manuscript_extensions_20261127/REPLAY.md) additionally needs the frozen paper snapshot used by its plan.

The older research suites under `tests/` span multiple environments, archived worktrees, device checks and operator tools. Their additional Python test dependencies are listed in [requirements-tests.txt](../../requirements-tests.txt). Some historic tests require their original filesystem layout or external services. Run the release tests separately to assess the paper workflow.
