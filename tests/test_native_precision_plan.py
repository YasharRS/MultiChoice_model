from copy import deepcopy
from types import SimpleNamespace
import pytest
import behavioral.research.native_precision_plan as p
from behavioral.pilot.common import fingerprint
from tools.native_precision_source import derive_gpu,ROOT

def fixture(monkeypatch,k=3,reuse=False):
    task=f'{k}class';family='drive_time' if k==3 else 'full'
    samples=[dict(source_id=f'{c}/s{j}',label=c,noise_level=n) for c in range(k) for j in range(4) for n in (.68,.74,.8,.86,.92)]
    names=[f'source_{i}__{family}' for i in range(5)]
    cap=SimpleNamespace(classes=list(range(k)),samples={'test_noisy':samples},
       human_contexts={n:dict(allowed_TRAIN_source_ids=sorted({s['source_id'] for s in samples})) for n in names},
       cases={n:dict(mapping_sha256='frozen-'+n) for n in names})
    ref=dict(id='case-gain',gain=16. if k==3 else 8.,contrast=1.,window_ms=1000.,evidence_case='causal-kernel',mapping_sha256='visual',circuit=dict(w_plus=1.6))
    batches=[dict(index=i,phase='background_control' if i==0 else 'rotating_control',setting=deepcopy(ref),items=[None]*20) for i in range(2)]
    for r in range(10):
        for first in range(0,len(samples),20):
            items=[None]*20
            for i in range(first,min(first+20,len(samples))):
                slot=(i+(0 if reuse else r))%20
                items[slot]=dict(samples[i],index=i,repeat=r,expected_slot=slot,split='test_noisy')
            batches.append(dict(index=len(batches),phase='reference',setting=deepcopy(ref),items=items))
    monkeypatch.setattr(p,'reference_plan',lambda *a,**kw:dict(batches=batches,plan_sha256='frozen-reference'))
    return cap,task,ref,names

def reseal(plan):
    plan.pop('plan_sha256');plan['plan_sha256']=fingerprint(plan)

def test_exact_new_repeat_uses_rotated_slots_and_never_claims_R10(monkeypatch):
    cap,task,ref,names=fixture(monkeypatch)
    plan=p.make_plan(cap,task,ref,names,{n:16. for n in names},repeat=1,gain_rule='original')
    items=[(slot,i) for b in plan['batches'] if b['phase']==p.DATA_PHASE for slot,i in enumerate(b['items']) if i is not None]
    assert all(i['repeat']==1 and slot==(i['index']+1)%20 for slot,i in items)
    assert plan['coverage']['native_data_paths']==225
    assert not plan['coverage']['full_presented_noisy_coverage'] and not plan['coverage']['final_R10_confirmation']
    assert plan['coverage']['combined_R3_requires_cached_R1_and_both_extensions']

@pytest.mark.parametrize('repeat',[0,3])
def test_only_two_predeclared_new_repeats_are_permitted(monkeypatch,repeat):
    cap,task,ref,names=fixture(monkeypatch)
    with pytest.raises(ValueError,match='repeats1/2'):p.make_plan(cap,task,ref,names,{n:16. for n in names},repeat=repeat,gain_rule='original')

def test_same_stream_cannot_be_relabelled_as_three_repetitions(monkeypatch):
    cap,task,ref,names=fixture(monkeypatch,reuse=True)
    with pytest.raises(ValueError,match='distinct'):p.make_plan(cap,task,ref,names,{n:16. for n in names},repeat=1,gain_rule='original')

@pytest.mark.parametrize('field,value',[('repeat',0),('expected_slot',99)])
def test_metadata_tampering_is_rejected_even_after_hash_reseal(monkeypatch,field,value):
    cap,task,ref,names=fixture(monkeypatch);plan=p.make_plan(cap,task,ref,names,{n:16. for n in names},repeat=2,gain_rule='original')
    item=next(i for b in plan['batches'] if b['phase']==p.DATA_PHASE for i in b['items'] if i is not None);item[field]=value;reseal(plan)
    with pytest.raises(ValueError,match='stream|R1'):p.dispatch(plan)

def test_gains_for_new_four_class_point_are_not_searched(monkeypatch):
    cap,task,ref,names=fixture(monkeypatch,k=4);seen=[]
    monkeypatch.setattr(p,'verify_training_gain',lambda cap,name,ref,g:seen.append((name,g)))
    plan=p.make_plan(cap,task,ref,names,{n:1.3 for n in names},repeat=1,gain_rule='mean_matched')
    assert len(seen)==5 and plan['coverage']['native_data_paths']==300
    with pytest.raises(ValueError,match='gain variants'):p.make_plan(cap,task,ref,names,{n:8. for n in names},repeat=1,gain_rule='original')

def test_all_qualified_neuronal_and_worker_function_ASTs_are_preserved():
    raw=(ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes()
    assert derive_gpu(raw)==(ROOT/'behavioral/research/native_precision_gpu.py').read_bytes()
