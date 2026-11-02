from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from behavioral.pilot.common import fingerprint
from behavioral.research import background_drive_plan as plan
from behavioral.research.background_drive_validation import check_background_arrays,evidence
from decision.extended import ExtendedCircuit
from tools.background_drive_source import PARENTS,derive


def fake_reference(capsule,task,candidate,**_):
    k=int(task[0]);batches=[]
    for phase in ('background_control','rotating_control'):
        batches.append(dict(index=len(batches),phase=phase,setting=candidate,
            items=[dict(control='background' if phase=='background_control' else 'equal') for _ in range(20)]))
    items=[]
    for i in range(180*k):
        label=(i//5)//36;source=i//5
        items.append(dict(index=i,split='test_noisy',source_id=f'{label}/{source}',label=label,
            noise_level=(.68,.74,.8,.86,.92)[i%5],repeat=0,expected_slot=i%20))
    for start in range(0,len(items),20):
        values=items[start:start+20];batches.append(dict(index=len(batches),phase='old_data',setting=candidate,items=values+[None]*(20-len(values))))
    result=dict(batches=batches);result['plan_sha256']=fingerprint(result);return result


def baseline(k):
    return dict(id='old',evidence_case='causal-kernel',gain={3:16.,4:8.}[k],contrast=1.,window_ms=1000.,
                mapping_sha256='a'*64,circuit=ExtendedCircuit().to_dict())


@pytest.mark.parametrize('k',[3,4])
def test_complete_paired_plan_changes_only_background_and_excludes_technical_anchors(monkeypatch,k):
    monkeypatch.setattr(plan,'reference_plan',fake_reference)
    b=baseline(k);p=plan.make_plan(None,f'{k}class',b);allocation=plan.dispatch(p)
    assert sorted(allocation['batches_by_gpu']['0']+allocation['batches_by_gpu']['1'])==list(range(len(p['batches'])))
    assert p['batches'][2]['setting']['circuit']==b['circuit']
    assert p['coverage']['native_data_paths']==360*k
    assert len([b for b in p['batches'] if b['phase']=='parameter_effect_anchor'])==2
    for c in p['candidates']:
        original=deepcopy(c);original.pop('background_drive');original['id']=b['id'];original['circuit']=ExtendedCircuit().to_dict()
        assert original==b
        rows=[(s,i) for q in p['batches'] if q['phase']==plan.DATA_PHASE and q['setting']==c for s,i in enumerate(q['items']) if i is not None]
        assert len(rows)==180*k and {i['index'] for s,i in rows}==set(range(180*k))
        assert all(i['expected_slot']==s for s,i in rows)
    bad=deepcopy(p);bad['batches'][4]['setting']['gain']=1.
    bad.pop('plan_sha256');bad['plan_sha256']=fingerprint(bad)
    with pytest.raises(ValueError):plan.dispatch(bad)


def test_independent_evidence_is_unchanged_zero_preserving_and_causal():
    x=np.arange(90,dtype=float).reshape(30,3)
    assert np.array_equal(evidence(x,{'scale':.975},{},'3class',range(3),2.),x)
    assert not evidence(np.zeros_like(x),{'scale':1.025},{},'3class',range(3),2.).any()
    with pytest.raises(ValueError):evidence(x,{'scale':.5},{},'3class',range(3),2.)


@pytest.mark.parametrize('k',[3,4])
def test_independent_argument_geometry_rejects_silent_or_misassigned_rate_changes(k):
    scale=1.025
    e=np.tile(np.where(np.arange(1600)<240*k,2392.,2400.),20)*scale
    arrays={'background_e_hz':e,'background_i_hz':np.full(8000,2400.*scale)}
    check_background_arrays(arrays,k,scale)
    bad={n:v.copy() for n,v in arrays.items()};bad['background_e_hz'][0]=2392.
    with pytest.raises(ValueError):check_background_arrays(bad,k,scale)
    bad={n:v.astype(np.float32) for n,v in arrays.items()}
    with pytest.raises(ValueError):check_background_arrays(bad,k,scale)


def test_generated_executor_and_independent_collector_match_scoped_qualified_parent():
    root=Path(__file__).resolve().parents[1]
    for kind,(name,_) in PARENTS.items():
        assert (root/name.replace('input_reliability','background_drive')).read_bytes()==derive((root/name).read_bytes(),kind)
