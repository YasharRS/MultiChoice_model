import hashlib
from pathlib import Path

import pytest

from behavioral.pilot.common import read, write, sha
from tools.wang_account_qualification import CASES, native_qualification, private_base


@pytest.fixture
def preserved(tmp_path_factory, monkeypatch):
    from decision import extended_validation
    monkeypatch.setattr(extended_validation, 'source_hashes', lambda: {'model.py': 'fixed'})
    tmp_path = tmp_path_factory.mktemp('q')
    root = tmp_path / 'repo'; phase = 'phase'; run = phase + '-native'
    work = tmp_path / 'work/kaggle_parallel_vision' / run
    ref = 'yshahir/actual-native'; name = 'native'
    job = dict(job=name, account='yshahir', kernel_slug=ref)
    manifest = root / 'dist/kaggle_parallel_vision' / run / 'jobs_manifest.json'
    write(manifest, dict(jobs=[job]))
    write(work / 'deployment.json', dict(jobs={name: dict(ref=ref, status='COMPLETE', version_number=1)}))
    folder = work / 'artifact_backups' / name / hashlib.sha256(ref.encode()).hexdigest()[:12] / 'v1'
    gpu = folder / 'human_outputs/gpu_validation/report.json'
    write(gpu, dict(passed=True, full_neurons_per_replica=2000, source_hashes={'model.py': 'fixed'},
                    cases={c: dict(passed=True) for c in CASES}))
    inventory = work / 'artifact_inventory/native.json'
    write(inventory, dict(schema='vision_artifact_inventory_v1', job=name, account='yshahir', ref=ref,
                          version_number=1, local_directory=str(folder), backup_complete=True,
                          files=[dict(name='human_outputs/gpu_validation/report.json', local_path=str(gpu),
                                      backup_status='verified', downloaded_bytes=gpu.stat().st_size, sha256=sha(gpu))]))
    proof = work / 'verified/comparison.json'
    write(proof, dict(status='verified', run_id=run, jobs_manifest_sha256=sha(manifest), jobs=[dict(
        ref=ref, version=1, status='verified', errors=[], native_trials=20, inventory_sha256=sha(inventory),
        independent_gpu_parity={c: dict(passed=True, errors=[]) for c in CASES})]))
    return root, proof, inventory


def test_reuses_actual_preserved_account_execution_and_rejects_changed_provenance(preserved):
    root, proof, inventory = preserved
    assert native_qualification(root, 'yshahir', 'phase', proof)['version'] == 1
    with pytest.raises(ValueError, match='unique native'):
        native_qualification(root, 'yasharrs', 'phase', proof)
    with pytest.raises(ValueError, match='retained scientific phase'):
        native_qualification(root, 'yshahir', 'another-phase', proof)
    value = read(inventory); value['backup_complete'] = False; write(inventory, value)
    with pytest.raises(ValueError, match='inventory changed'):
        native_qualification(root, 'yshahir', 'phase', proof)


def test_running_or_failed_parity_cannot_qualify_gpu_account(preserved):
    root, proof, inventory = preserved
    value = read(proof); value['jobs'][0]['independent_gpu_parity']['mixed_ab']['passed'] = False
    write(proof, value)
    with pytest.raises(ValueError, match='CPU-CUDA parity'):
        native_qualification(root, 'yshahir', 'phase', proof)


def test_private_source_fallback_requires_same_owner_hash_version_and_privacy(tmp_path):
    base = dict(ref='yshahir/source', is_private=True, version=1, sha256='hash')
    old = dict(tasks=['4class'], bundle_sha256='hash', bundle_input=base)
    assert private_base(old, 'yshahir', 'phase', tmp_path) == base
    for key, value in [('version', 2), ('sha256', 'changed'), ('is_private', False), ('ref', 'another/source')]:
        old['bundle_input'] = {**base, key: value}
        with pytest.raises(ValueError, match='account-owned private v1'):
            private_base(old, 'yshahir', 'phase', tmp_path)
