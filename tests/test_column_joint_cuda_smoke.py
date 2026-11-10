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
