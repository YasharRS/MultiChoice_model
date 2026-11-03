from pathlib import Path
from copy import deepcopy
import ast
import pytest
from behavioral.pilot.common import read,fingerprint
from behavioral.research.wang_bo_adaptive_plan import physical_groups,make_plan,dispatch,DATA_PHASE
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.wang_bo_adaptive_source import derive_gpu
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module',params=('3class','4class'))
def case(request):
    task=request.param;s=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')['tasks'][task];b=s['capsule_manifest']
    cap=FrozenCaseEvidenceCapsule(Path(b['path']).parent,b['sha256'],task,s['identity']['checkpoint_sha256'])
    p=read(ROOT.parent/'work/pooled_human_fit_20261103_v29/Wang_BO_factored_ownTRAIN_GP_proposals_01/proposals.json')
    logical=[dict(context=r['context'],candidate=r['new_proposals'][0]['candidate'],original_ownTRAIN_signature=r['new_proposals'][0]['original_ownTRAIN_signature'],pilot_TRAIN_signature=r['new_proposals'][0]['pilot_TRAIN_signature']) for r in p['proposals'] if r['task']==task]
    return task,s,cap,logical,physical_groups(task,logical)

def test_only_independently_identical_physics_is_shared(case):
    task,_,_,logical,groups=case
    assert len(logical)==10 and len(groups)=={'3class':6,'4class':8}[task]
    assert sorted(o['context'] for g in groups for o in g['owners'])==sorted(v['context'] for v in logical)
    for g in groups:
        for o in g['owners']:
            actual=next(x for x in logical if x['context']==o['context'])['candidate']
            assert {n:v for n,v in actual.items() if n!='id'}=={n:v for n,v in g['setting'].items() if n!='id'}

def test_physical_and_logical_coverage_are_distinct_paired_R3(case):
    task,s,cap,logical,groups=case;physical=views=0;names=set()
    for shard in range(3):
        plan=make_plan(cap,task,s['reference_candidate'],groups,shard);dispatch(plan);c=plan['coverage']
        assert not names.intersection(c['candidate_ids']);names.update(c['candidate_ids']);physical+=c['native_data_paths'];views+=c['logical_context_path_views']
        seen={}
        for b in plan['batches']:
            if b['phase']!=DATA_PHASE:continue
            for slot,item in enumerate(b['items']):
                if item is None:continue
                seen.setdefault((b['setting']['id'],item['index']),[]).append((item['repeat'],slot))
        assert all(len(v)==3 and {r for r,_ in v}=={0,1,2} and len({s for _,s in v})==3 for v in seen.values())
        bad=deepcopy(plan);bad['physical_groups'][0]['owners'].pop();bad.pop('plan_sha256');bad['plan_sha256']=fingerprint(bad)
        with pytest.raises(ValueError):dispatch(bad)
    assert physical==len(groups)*60*int(task[0])*3 and views==10*60*int(task[0])*3

def test_every_neuron_and_execution_function_is_byte_semantically_retained():
    old=(ROOT/'behavioral/research/wang_bo_gpu_v2.py').read_bytes();new=derive_gpu(old)
    assert new==(ROOT/'behavioral/research/wang_bo_adaptive_gpu.py').read_bytes()
    functions=lambda v:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(v).body if isinstance(n,ast.FunctionDef)}
    assert functions(old)==functions(new)
