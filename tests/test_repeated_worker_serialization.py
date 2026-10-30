"""Exercise repeated readout plus batch serialization without pretending to simulate neurons."""
from types import SimpleNamespace
from dataclasses import asdict
import sys
import time
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint, read, sha
from behavioral.research import connector_gpu
from behavioral.research.repeated_plan import make_repeated_plan
from behavioral.research.repeated_subset_plan import make_subset_plan
from decision.config import WangConfig
from decision import extended
from tests.test_repeated_wang_plan import Capsule
from tests.test_repeated_subset_plan import setting


def replay_serializer(monkeypatch, directory, k, stage, raw=None):
    """Replay preserved counts or zeros solely to test packaging/metadata logic."""
    directory.mkdir(parents=True)
    capsule = Capsule(k)
    capsule.cases['locked']['representation'] = 'global_sum'
    if stage == 'robust_subset_repeated':
        plan = make_subset_plan(capsule, f'{k}class', setting(), [f'{c}/0' for c in range(k)])
    else:
        plan = make_repeated_plan(capsule, f'{k}class', setting(), neural_seed=20261101)
    plan['stage'] = stage
    plan['batches'] = plan['batches'][:3]  # background, preferred/equal, image
    plan.pop('plan_sha256')
    plan['plan_sha256'] = fingerprint(plan)
    seed = 1729 if stage == 'local_search_serialization_test' else 20261101
    cfg = WangConfig(k, batch_size=20, seed=seed, stim_off_ms=1050)
    if raw is None:
        raw = dict(pool_counts=np.zeros((20, k, 30000), dtype=np.uint16),
                   time_ms=np.arange(30000)*.1)
    network = SimpleNamespace(run=lambda: None, collect=lambda: raw,
                              run_args=lambda *args: {})
    device = SimpleNamespace(build=lambda **kw: None, run=lambda **kw: None, run_args_arrays=[])
    backend = SimpleNamespace(extra_compile_args_nvcc=['--use_fast_math', '-O3'])
    brian = SimpleNamespace(device=device, prefs=SimpleNamespace(devices=SimpleNamespace(
        cuda_standalone=SimpleNamespace(cuda_backend=backend))))
    monkeypatch.setitem(sys.modules, 'brian2', brian)
    monkeypatch.setattr(extended, 'build_extended_network', lambda *args, **kw: network)
    monkeypatch.setattr(connector_gpu, 'EvidenceCapsule', lambda *args, **kw: capsule)
    monkeypatch.setattr(connector_gpu, 'progress', lambda *args, **kw: None)
    monkeypatch.setenv('WANG_BUILD_ROOT', str(directory/'unused-build'))
    payload = dict(root=str(directory), source='unit-replay-only', config=asdict(cfg),
        work_deadline=time.monotonic()+300,
        job=dict(native_plan=plan, sensory_kind='prepared_evidence_capsule',
            circuit_variant='extended_runtime_v2', evidence_capsule=dict(manifest_sha256='actual-capsule-identity'),
            expected_checkpoint_sha256={f'{k}class':'frozen'},
            decision_readout=dict(threshold_hz=25., gate_fraction=.75)))
    return connector_gpu.child_evaluate(payload)


@pytest.mark.parametrize('k,stage',[(3,'robust_full_repeated'), (4,'robust_full_repeated'),
    (3,'robust_subset_repeated'), (3,'local_search_serialization_test')])
def test_selected_readout_cannot_overwrite_capsule_identity_in_batch_metadata(tmp_path,monkeypatch,k,stage):
    directory=tmp_path/'serializer-only'
    result=replay_serializer(monkeypatch,directory,k,stage)
    assert result['status']=='complete' and len(result['batches'])==3
    assert result['evidence_capsule_sha256']=='actual-capsule-identity'
    for batch in range(3):
        folder=directory/'batches'/f'batch_{batch:04d}'
        meta=read(folder/'batch.json')
        assert meta['evidence_capsule_sha256']=='actual-capsule-identity'
        assert len(meta['valid_slots'])+len(meta['padded_slots'])==20
        if stage!='local_search_serialization_test':
            assert 'selected_readout.npz' in meta['artifacts']
        for name,spec in meta['artifacts'].items():
            assert sha(folder/name)==spec['sha256']
