"""Real frozen-input source shards, schedules, parameter hooks and zero input."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.common import read,fingerprint
from behavioral.research.background_variance_plan import make_plan,dispatch,DATA_PHASE
from bridge.background_variance_capsule import batch_input
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.config import WangConfig

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module',params=['3class','4class'])
def case(request):
    task=request.param;s=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')['tasks'][task]
    ref=s['capsule_manifest']
    return task,s,FrozenCaseEvidenceCapsule(Path(ref['path']).parent,ref['sha256'],task,s['identity']['checkpoint_sha256'])


def test_exact_R3_source_disjoint_shards_and_frozen_circuit(case):
    task,s,cap=case;seen=set();sources=set();total=0
    for shard in range(3):
        p=make_plan(cap,task,s['reference_candidate'],shard);dispatch(p)
        current={cap.samples['test_noisy'][i]['source_id'] for i in p['coverage']['image_indices']}
        assert not sources&current;sources.update(current)
        for c in range(int(task[0])):
            ids=[i for i in p['coverage']['image_indices'] if cap.samples['test_noisy'][i]['label']==c]
            assert len(ids)==20 and len({cap.samples['test_noisy'][i]['source_id'] for i in ids})==4
        data=[(b['setting']['id'],i['index'],i['repeat'],slot) for b in p['batches'] if b['phase']==DATA_PHASE for slot,i in enumerate(b['items']) if i is not None]
        total+=len(data)
        for name,index,repeat,slot in data:
            assert (name,index,repeat) not in seen;seen.add((name,index,repeat))
            same=[r for r in data if r[:2]==(name,index)]
            assert {r[2] for r in same}=={0,1,2} and len({r[3] for r in same})==3
        for setting in p['candidates']:
            assert setting['gain']==s['reference_candidate']['gain'] and setting['contrast']==1
            assert setting['circuit']['background_scale']==1 and setting['circuit']['w_plus']==1.6
        bad=deepcopy(p);bad['batches'][-1]['setting']['gain']*=2
        bad.pop('plan_sha256');bad['plan_sha256']=fingerprint(bad)
        with pytest.raises(ValueError):dispatch(bad)
    assert total==2*60*int(task[0])*3 and len(sources)==12*int(task[0])


def test_actual_input_unchanged_across_variance_and_zero_padding(case):
    task,s,cap=case;p=make_plan(cap,task,s['reference_candidate'],0)
    cfg=WangConfig(int(task[0]),batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050)
    batches=[b for b in p['batches'] if b['phase']==DATA_PHASE]
    first=batches[0];other=next(b for b in batches if b['setting']['id']!=first['setting']['id'])
    a,b=batch_input(cap,first,cfg),batch_input(cap,other,cfg)
    np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[4],b[4])
    assert a[1]==b[1] and a[3].background_jump_scale!=b[3].background_jump_scale
    assert not a[5]['human_supervision_used'] and np.all(a[4][:500]==0) and np.all(a[4][10500:]==0)
    bg=next(b for b in p['batches'] if b['phase']=='background_control')
    z=batch_input(cap,bg,cfg)
    assert not np.any(z[0]) and not np.any(z[4])
    for slot,item in enumerate(first['items']):
        if item is None:assert not np.any(a[0][slot]) and not np.any(a[4][:,slot])


def test_bad_mean_or_gain_rejected_before_input(case):
    task,s,cap=case;p=make_plan(cap,task,s['reference_candidate'],0)
    cfg=WangConfig(int(task[0]),stim_off_ms=1050)
    for field in ('gain','contrast'):
        b=deepcopy(p['batches'][-1]);b['setting'][field]*=1.01
        with pytest.raises(ValueError):batch_input(cap,b,cfg)
    b=deepcopy(p['batches'][-1]);b['setting']['circuit']['background_scale']=1.025
    with pytest.raises(ValueError):batch_input(cap,b,cfg)


def test_worker_only_has_registered_physical_hooks():
    from tools.background_variance_source import derive_worker
    parent=(ROOT/'behavioral/research/wang_bo_gpu_v2.py').read_bytes()
    assert derive_worker(parent)==(ROOT/'behavioral/research/background_variance_gpu.py').read_bytes()
    with pytest.raises(ValueError):derive_worker(parent+b'\n# unrelated edit\n')
