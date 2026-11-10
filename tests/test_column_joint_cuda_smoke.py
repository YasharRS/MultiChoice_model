from dataclasses import asdict

import pytest

from behavioral.research import column_joint_cuda_smoke as smoke
from decision import runner
from decision.config import WangConfig


def test_smoke_reaches_device_probe_without_a_kaggle_scratch_parent(tmp_path, monkeypatch):
    class ReachedProbe(Exception):
        pass

    def probe(path):
        assert path.is_dir()
        assert path.parent == tmp_path
        raise ReachedProbe

    monkeypatch.setattr(smoke.tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setattr(runner, 'gpu_preflight', lambda: {'status': 'test'})
    monkeypatch.setattr(smoke, 'physical_device', probe)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'test')
    job = dict(stage='column_joint_cuda_reference_smoke', required_GPU_workers=1,
               new_native_image_paths=0, human_fitting=False, human_data_uploaded=False,
               smoke_config=asdict(WangConfig(3, batch_size=20, stim_off_ms=1050)))

    output = tmp_path / 'outputs'
    with pytest.raises(ReachedProbe):
        smoke.run_stage(job, tmp_path, output, 0, tmp_path)
    assert list(tmp_path.iterdir()) == [output]
    assert (output / 'gpu_preflight.json').is_file()


def test_pinned_worker_requires_actual_registered_nvcc(tmp_path):
    from tools.verify_private_gpu_submission import pinned_runtime, verify_pinned_worker

    job = {
        "kernel_slug": "owner/pinned-v1",
        "required_docker_image": "gcr.io/kaggle-private-byod/python@sha256:" + "a" * 64,
        "required_nvcc_version": "12.8.93",
    }
    official = dict(pinned_runtime(job), version=1)
    path = tmp_path / "pinned_cuda_environment.json"
    path.write_text("worker runtime evidence", encoding="utf-8")
    receipt = {
        "schema": "goal36_pinned_cuda_environment_v1",
        "ref": job["kernel_slug"],
        "version_number": 1,
        "required_docker_image": job["required_docker_image"],
        "required_nvcc_version": "12.8.93",
        "observed_nvcc_version": "12.8.93",
        "nvcc_output": "Cuda compilation tools, release 12.8, V12.8.93",
        "passed": True,
    }

    class Inventory:
        def json(self, name):
            assert name == path.name
            return receipt

        def get(self, name):
            assert name == path.name
            return path

    inventory = Inventory()
    assert verify_pinned_worker(job, official, inventory)["observed_nvcc_version"] == "12.8.93"
    with pytest.raises(ValueError, match="official pinned"):
        verify_pinned_worker(job, dict(official, requested_docker_image=None), inventory)
    receipt["nvcc_output"] = "Cuda compilation tools, release 13.0, V13.0.88"
    with pytest.raises(ValueError, match="exact registered CUDA compiler"):
        verify_pinned_worker(job, official, inventory)
    assert verify_pinned_worker({}, {}, inventory) is None
