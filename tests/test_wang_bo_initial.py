from pathlib import Path
from copy import deepcopy
import ast
import numpy as np
import pytest
from scipy.stats import qmc
from behavioral.pilot.common import read,fingerprint
from behavioral.research.wang_bo_plan import initial_candidates,UNIT_POINTS,PARAMETERS,make_plan,dispatch,DATA_PHASE
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.wang_bo_source import derive_gpu

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module',params=['3class','4class'])
def case(request):
    task=request.param;s=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')['tasks'][task];b=s['capsule_manifest']
    return task,s,FrozenCaseEvidenceCapsule(Path(b['path']).parent,b['sha256'],task,s['identity']['checkpoint_sha256'])

def test_explicit_sobol_is_exact():
    np.testing.assert_array_equal(UNIT_POINTS,qmc.Sobol(4,scramble=True,seed=0).random_base2(3))

def test_only_registered_parameters_change(case):
    _,s,_=case;ref=s['reference_candidate'];points=initial_candidates(ref)
    assert len(points)==8 and len({fingerprint(p) for p in points})==8
    for p in points:
        assert p['mapping_sha256']==ref['mapping_sha256'] and p['window_ms']==ref['window_ms']
        for n in ('tau_nmda_ms','background_scale','excitatory_tau_ms','selective_recurrence_scale'):
            assert p['circuit'][n]==ref['circuit'][n]
        assert 1/16<=p['contrast']<=1 and ref['gain']/4<=p['gain']<=ref['gain']*2

def test_shards_keep_all_points_paired_R3_and_own_controls(case):
    task,s,cap=case;points=set();paths=0
    for shard in range(3):
        p=make_plan(cap,task,s['reference_candidate'],shard);dispatch(p)
        assert not points.intersection(p['coverage']['candidate_ids']);points.update(p['coverage']['candidate_ids'])
        data=[(b['setting']['id'],i['index'],i['repeat'],slot) for b in p['batches'] if b['phase']==DATA_PHASE for slot,i in enumerate(b['items']) if i is not None]
        assert len(data)==p['coverage']['native_data_paths'];paths+=len(data)
        for name in p['coverage']['candidate_ids']:
            for i in p['coverage']['image_indices']:
                rows=[r for r in data if r[0]==name and r[1]==i]
                assert {r[2] for r in rows}=={0,1,2} and len({r[3] for r in rows})==3
        for c in range(int(task[0])):
            ids=[i for i in p['coverage']['image_indices'] if cap.samples['test_noisy'][i]['label']==c]
            assert len(ids)==60 and len({cap.samples['test_noisy'][i]['source_id'] for i in ids})==12
        bad=deepcopy(p);bad['batches'][-1]['setting']['gain']*=1.001;bad.pop('plan_sha256');bad['plan_sha256']=fingerprint(bad)
        with pytest.raises(ValueError):dispatch(bad)
    assert len(points)==8 and paths==8*60*int(task[0])*3

def test_neuron_functions_unchanged():
    raw=(ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes();new=derive_gpu(raw)
    assert new==(ROOT/'behavioral/research/wang_bo_gpu.py').read_bytes()
    functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    a,b=functions(raw),functions(new)
    assert {n for n in a if a[n]!=b[n]}=={'run_stage'}
    assert b'optimized_circuit_parameters=[\'w_plus\',\'inhibition_scale\']' in new
