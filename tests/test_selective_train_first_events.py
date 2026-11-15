from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pytest

from tools import selective_train_first_events as train


def test_train_worker_needs_only_the_pinned_visual_dataset_mount():
    with TemporaryDirectory(prefix="visual-train-mount-test-") as tmp:
        root = Path(tmp)
        with pytest.raises(FileNotFoundError, match="eth-animal"):
            train.original_data_root(root)
        modern = root / "datasets/yasharrs/eth-animal"
        modern.mkdir(parents=True)
        assert train.original_data_root(root) == modern


@pytest.mark.parametrize("bad_conservation", [False, True])
def test_collect_original_training_counts_by_object_noise_and_site(monkeypatch, bad_conservation):
    monkeypatch.setitem(train.TASKS, "3class", 18)
    manifest = dict(schema=train.MANIFEST_SCHEMA, task="3class", split="train_augmented",
                    levels=list(train.LEVELS), objects=["cow/a", "dog/b", "horse/c"], object_labels=[0, 1, 2],
                    row_hashes=["pinned"] * 18, sources=[["cow/a-00-00", 0, 0], ["dog/b-00-00", 1, 1],
                                                                ["horse/c-00-00", 2, 2]], channels=[0],
                    pooled_totals=[[[1]] * 6] * 3, rows_sha256="train", pool_sha256="pool",
                    checkpoint={"checkpoint_sha256": "checkpoint"})
    with TemporaryDirectory(prefix="visual-train-stat-test-") as tmp:
        out = Path(tmp)
        bundle = out / "3class"
        bundle.mkdir()
        fixture = out / "first_bin_3class.json"
        fixture.write_bytes(train.json_bytes(manifest))
        manifest_hash = train.digest(fixture)
        worker_binding = dict(source_sha256="source", vendor_sha256="vendor", worker_sha256="worker")
        job = dict(job="test-train", kernel_slug="account/test-train", expected_version_number=1,
                   planned_source_fingerprint="remote", fixture_sha256=manifest_hash, **worker_binding)
        jobs_file = bundle / "jobs.json"
        jobs_file.write_bytes(train.json_bytes(dict(jobs=[job])))

        parts = {}
        for shard in range(2):
            sources = train.source_rows(manifest, shard, 2)
            active = np.zeros((3, 6, 225), dtype=np.uint16)
            active[sources, :, 0] = 1
            if bad_conservation and 0 in sources:
                active[0, 0, 1] = 1
            exposures = np.zeros((3, 6), dtype=np.uint16)
            exposures[sources] = 1
            packed = BytesIO()
            indices = np.asarray([source * 6 + level for source in sources for level in range(6)], dtype=np.int64)
            np.savez_compressed(packed, task="3class", shard=shard, shards=2, gpu=f"T4-{shard}",
                                manifest_sha256=manifest_hash, active=active, n_images=exposures, indices=indices)
            parts[f"shard{shard}.npz"] = packed.getvalue()
        receipt = dict(schema=train.REPORT_SCHEMA, task="3class", status="complete", manifest_sha256=manifest_hash,
                       **worker_binding, gpus=["T4-0", "T4-1"], n_cuda_shards=2, human_data_uploaded=False,
                       snn_training=False, parts={name: sha256(raw).hexdigest() for name, raw in parts.items()})
        report = bundle / train.REPORT_NAME
        with ZipFile(report, "w") as archive:
            for name, raw in parts.items():
                archive.writestr(name, raw)
            archive.writestr("receipt.json", train.json_bytes(receipt))
        state = dict(status="COMPLETE", download_status="downloaded", ref=job["kernel_slug"], version_number=1,
                     downloads=[dict(path=str(report), sha256=train.digest(report))])
        (bundle / "deployment.json").write_bytes(train.json_bytes(dict(jobs={job["job"]: state})))
        official = dict(schema="official_private_GPU_exact_submission_review_v1", status="verified",
                        jobs_manifest_sha256=train.digest(jobs_file), jobs=[dict(ref=job["kernel_slug"], version=1,
                        source_fingerprint="remote", is_private=True, enable_gpu=True, requested_machine="NvidiaTeslaT4")])
        (bundle / "server.json").write_bytes(train.json_bytes(official))
        if bad_conservation:
            with pytest.raises(ValueError, match="channel conservation"):
                train.collect(out, "3class")
            return
        final = train.collect(out, "3class")
        assert final["pooled_conservation"] and final["rows"] == 18
        assert train.collect(out, "3class") == final
        with np.load(final["output"], allow_pickle=False) as data:
            np.testing.assert_array_equal(data["n_images"], np.ones((3, 6), dtype=np.uint16))
            np.testing.assert_array_equal(data["active"][:, :, 0], data["n_images"])
            assert not data["active"][:, :, 1:].any()
