"""A local continuation cannot duplicate an owner or reinterpret its inputs."""
from pathlib import Path
import json
import pytest
from tools import finalize_background_variance_behavior as stage

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT/'research/WANG_BACKGROUND_VARIANCE_CONSTRUCTION_OBSERVERS_20261103_v29.json'
PARENT = ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-wang-bgvar-construction-20261103t074941z/stage_controller.json'


def forbidden(*args, **kwargs):
    raise AssertionError('Guarded continuation started another process')


def test_existing_local_post_controller_is_not_restarted(tmp_path, monkeypatch):
    record = tmp_path/'behavior_post_controller.json'
    record.write_text('{"status":"running","pid":123}')
    before = record.read_bytes()
    monkeypatch.setattr(stage.subprocess, 'Popen', forbidden)
    with pytest.raises(FileExistsError):
        stage.run(Path('missing-registration'), tmp_path/'stage_controller.json',
                  Path('python.exe'), Path('python.exe'), tmp_path/'fits')
    assert record.read_bytes() == before


def test_mismatched_native_manifest_cannot_reach_cost_or_fitting(tmp_path, monkeypatch):
    parent = json.loads(PARENT.read_text())
    parent['jobs_manifest_sha256'] = '0'*64
    path = tmp_path/'stage_controller.json'
    path.write_text(json.dumps(parent))
    monkeypatch.setattr(stage.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError, match='share exact six jobs'):
        stage.run(REG, path, Path('python.exe'), Path('python.exe'), tmp_path/'fits')
    assert not (tmp_path/'behavior_post_controller.json').exists()


def test_reused_parent_pid_does_not_become_a_valid_native_owner(tmp_path, monkeypatch):
    path = tmp_path/'stage_controller.json'
    path.write_bytes(PARENT.read_bytes())
    monkeypatch.setattr(stage, 'process', lambda pid: dict(CommandLine='unrelated_task.py'))
    monkeypatch.setattr(stage.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError, match='different command'):
        stage.run(REG, path, Path('python.exe'), Path('python.exe'), tmp_path/'fits')
    assert not (tmp_path/'behavior_post_controller.json').exists()
