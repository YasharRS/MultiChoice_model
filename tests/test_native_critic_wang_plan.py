from pathlib import Path
from copy import deepcopy
import json
import pytest
from behavioral.pilot.common import fingerprint
from behavioral.research.native_critic_wang_plan import make_plan, dispatch, DATA_PHASE
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.native_critic_wang_source import derive
from tools.native_critic_wang_collector_source import derive as derive_collector

ROOT=Path(__file__).resolve().parents[1]


def load(task):
    goal=json.loads((ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json').read_text(encoding='utf-8'))
    pre=json.loads((ROOT.parent/'work/pooled_human_fit_20261103_v29/native_critic_Wang_proposal_input_preflight_02.json').read_text())
    spec=next(r for r in pre['records'] if r['task']==task)
    item=goal['tasks'][task];source=item['capsule_manifest']
    cap=FrozenCaseEvidenceCapsule(Path(source['path']).parent,source['sha256'],task,item['identity']['checkpoint_sha256'])
    owner=dict(context='source_0',logical_candidate_id=spec['candidate']['id'],
        original_ownTRAIN_signature=spec['original_ownTRAIN_signature'],pilot_TRAIN_signature=spec['pilot_TRAIN_signature'])
    return cap,item['reference_candidate'],spec,owner


def test_numerical_worker_and_validation_functions_remain_exact():
    for kind in ('gpu','validation'):
        original=(ROOT/f'behavioral/research/wang_bo_adaptive_{kind}.py').read_bytes()
        assert derive(original)==(ROOT/f'behavioral/research/native_critic_wang_{kind}.py').read_bytes()
    assert derive_collector(ROOT)==(ROOT/'tools/collect_native_critic_wang.py').read_bytes()


@pytest.mark.parametrize('task',['3class','4class'])
def test_one_owned_point_has_exact_old_actual_R3_slots_and_no_extra_paths(task):
    cap,reference,spec,owner=load(task)
    p=make_plan(cap,task,reference,spec['candidate'],owner,spec['required_native_image_indices'])
    source=json.loads((ROOT.parent/'work/pooled_human_fit_20261103_v29/native_parameter_envelope_01/report.json').read_text())
    endpoint=next(r['native_endpoints']['reference']['path'] for r in source['records'] if r['task']==task)
    old={(r['index'],r['repeat']):r for r in map(json.loads,Path(endpoint).read_text().splitlines())}
    seen=set()
    for batch in p['batches']:
        if batch['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            key=item['index'],item['repeat'];r=old[key]
            assert slot==item['expected_slot']==r['slot'] and r['native_seed']==2026110201
            assert all(item[n]==r[n] for n in ('index','source_id','label','noise_level','repeat'))
            assert key not in seen
            seen.add(key)
    assert seen=={(i,r) for i in spec['required_native_image_indices'] for r in (0,1,2)}
    assert len(seen)==p['coverage']['native_data_paths']
    d=dispatch(p);a,b=map(set,(d['batches_by_gpu']['0'],d['batches_by_gpu']['1']))
    assert not a&b and a|b==set(range(len(p['batches'])))
    changed=deepcopy(p);changed['coverage']['candidate_owners'][spec['candidate']['id']][0]['context']='source_1'
    changed.pop('plan_sha256');changed['plan_sha256']=fingerprint(changed)
    with pytest.raises(ValueError,match='source_0'):
        dispatch(changed)
