from copy import deepcopy
from pathlib import Path
import pytest
from behavioral.pilot.common import read,fingerprint
from behavioral.research.native_aware_plan import dispatch,contract,DATA_PHASE
from tools.native_aware_source import derive

ROOT=Path(__file__).resolve().parents[1]


def actual_plan():
    return read(ROOT.parent/'work/pooled_human_fit_20261103_v29/native_aware_K3_capsule_preflight_02/coupling_positive_plan.json')


def test_fixed_Wang_bounded_head_plan_rejects_intrinsic_or_owner_changes():
    plan=actual_plan();candidate=plan['candidates'][0];owner=plan['coverage']['candidate_owners'][candidate['id']][0]
    contract(plan['reference_candidate'],candidate,owner,plan['coverage']['image_indices'])
    changed=deepcopy(candidate);changed['circuit']['w_plus']+=.01
    with pytest.raises(ValueError):contract(plan['reference_candidate'],changed,owner,plan['coverage']['image_indices'])
    forged=deepcopy(plan);forged['coverage']['candidate_owners'][candidate['id']][0]['context']='source_1'
    forged.pop('plan_sha256');forged['plan_sha256']=fingerprint(forged)
    with pytest.raises(ValueError):dispatch(forged)


def test_native_steps_preserved_with_truthful_fixed_circuit_metadata():
    for kind in ('gpu','validation'):
        old=(ROOT/f'behavioral/research/incumbent_wang_{kind}.py').read_bytes()
        new=(ROOT/f'behavioral/research/native_aware_{kind}.py').read_bytes()
        assert derive(old)==new
    source=(ROOT/'behavioral/research/native_aware_gpu.py').read_text()
    assert "job.get('recurrent_fitting') is not False" in source
    assert 'recurrent_fitting=False,human_fitting=False' in source
    assert 'optimized_circuit_parameters=[]' in source
    plan=actual_plan();allocation=dispatch(plan)
    left,right=map(set,allocation['batches_by_gpu'].values())
    assert not left&right and left|right==set(range(len(plan['batches'])))
    observed={(item['index'],item['repeat'],slot) for b in plan['batches'] if b['phase']==DATA_PHASE
              for slot,item in enumerate(b['items']) if item is not None}
    assert len(observed)==405
    assert all(s==item['expected_slot'] for b in plan['batches'] if b['phase']==DATA_PHASE
               for s,item in enumerate(b['items']) if item is not None)
