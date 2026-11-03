from pathlib import Path
import ast
import numpy as np
import pytest
from behavioral.pilot.common import read
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.wang_bo_capsule_v2 import batch_input
from behavioral.research.wang_bo_plan import DATA_PHASE
from decision.config import WangConfig

ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-bo-init-20261103t004009z'

def test_every_registered_contrast_through_actual_legacy_program():
    jobs=read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json')['jobs'];tested=set()
    for j in jobs:
        cap=FrozenCaseEvidenceCapsule(Path(j['evidence_origin_manifest']).parent,j['evidence_capsule']['manifest_sha256'],j['tasks'][0],j['expected_checkpoint_sha256'][j['tasks'][0]])
        cfg=WangConfig(j['n_choices'],batch_size=20,seed=j['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        for b in j['native_plan']['batches']:
            if b['phase']!=DATA_PHASE or (j['tasks'][0],b['setting']['id']) in tested:continue
            e,gain,valid,parameters,schedule,audit=batch_input(cap,b,cfg)
            raw=np.zeros_like(e)
            for slot,item in enumerate(b['items']):
                if item is not None:raw[slot]=cap.evidence('causal-kernel',item)
            c=b['setting']['contrast'];expected=c*raw+(1-c)*raw.mean(axis=2,keepdims=True)
            np.testing.assert_allclose(e,expected,atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(e.sum(2),raw.sum(2),atol=1e-12,rtol=1e-12)
            assert np.all(schedule[:500]==0) and np.all(schedule[10500:]==0) and not audit['human_supervision_used']
            tested.add((j['tasks'][0],b['setting']['id']))
        # Actual original input at contrast1 remains bit-exact.
        from bridge.wang_bo_capsule import batch_input as old
        b=j['native_plan']['batches'][2];a=old(cap,b,cfg);new=batch_input(cap,b,cfg)
        np.testing.assert_array_equal(a[0],new[0]);np.testing.assert_array_equal(a[4],new[4])
    assert len(tested)==16

def test_repair_preserves_neuron_and_physical_verification_functions():
    def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
    assert funcs(ROOT/'behavioral/research/wang_bo_gpu.py')==funcs(ROOT/'behavioral/research/wang_bo_gpu_v2.py')
    a=funcs(ROOT/'behavioral/research/wang_bo_validation.py');b=funcs(ROOT/'behavioral/research/wang_bo_validation_v2.py')
    assert a==b
