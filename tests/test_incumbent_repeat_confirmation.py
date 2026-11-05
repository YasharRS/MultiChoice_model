from copy import deepcopy
from pathlib import Path
import pytest
from behavioral.pilot.common import fingerprint
from behavioral.research import incumbent_repeat_plan as planmod
from behavioral.research.incumbent_repeat_gpu import merge_worker_results
from behavioral.research.incumbent_repeat_validation import validate_rows
from behavioral.research.case_locked_readout import row_metadata
from behavioral.research.current_noisy_r10 import make_plan as reference_plan
from behavioral.research.wang_bo_plan import reference_items
from tools.assemble_incumbent_repeat_confirmation import validate_union
from tools.incumbent_repeat_sources import verify
from test_class_shared_coupling_plan import setup


def setup_repeat(repeat=1):
    cap,base_design,base,_=setup(4)
    current=deepcopy(base['batches'][6])
    spec=dict(base_design=base_design,repeat=repeat,current_anchor=dict(batch=current,mapping_sha256=base['candidates'][0]['mapping_sha256']))
    return cap,spec,planmod.make_plan(cap,'4class',spec),base


@pytest.mark.parametrize('repeat',[1,2])
def test_all720_slots_equal_exact_cached_reference_and_no_R0_data(repeat):
    cap,spec,plan,base=setup_repeat(repeat);allocation=planmod.dispatch(plan)
    old=planmod.original_items(base)
    reference=reference_plan(cap.base,'4class',spec['base_design']['reference_candidate'],shard_index=0,shard_count=1)
    exact=reference_items(reference,repeat,720);seen=set()
    for b in plan['batches']:
        if b['phase']!=planmod.DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            i=item['index'];seen.add(i)
            assert item['repeat']==repeat and slot==item['expected_slot']==exact[i]['expected_slot']
            assert slot==(old[i]['expected_slot']+repeat)%20 and slot!=old[i]['expected_slot']
            assert all(item[n]==exact[i][n] for n in (*planmod.FIELDS,'repeat','expected_slot'))
    assert seen==set(range(720)) and len(plan['batches'])==43
    assert plan['batches'][6]['phase']==planmod.CURRENT_PHASE
    assert all(i['repeat']==0 for i in plan['batches'][6]['items'] if i is not None)
    assert set(allocation['batches_by_gpu']['0']).isdisjoint(allocation['batches_by_gpu']['1'])
    assert set(allocation['batches_by_gpu']['0'])|set(allocation['batches_by_gpu']['1'])==set(range(43))
    assert not plan['connector_weights_changed'] and not plan['observer_fitting']


def refresh(p):
    p['plan_sha256']=fingerprint({n:v for n,v in p.items() if n!='plan_sha256'});return p


def test_old_R0_guards_and_fixed_identity_cannot_be_relaxed():
    cap,spec,plan,_=setup_repeat()
    for repeat in (0,3,10):
        wrong=deepcopy(spec);wrong['repeat']=repeat
        with pytest.raises(ValueError):planmod.make_plan(cap,'4class',wrong)
    for change in (
        lambda p:p['batches'][7]['items'][0].update(expected_slot=1),
        lambda p:p['batches'][7]['items'][0].update(repeat=0),
        lambda p:p['candidates'][0]['circuit'].update(tau_nmda_ms=120.),
        lambda p:p.update(neural_seed=2026110202),
        lambda p:p['batches'].pop(),
    ):
        wrong=deepcopy(plan);change(wrong)
        with pytest.raises(ValueError):planmod.dispatch(refresh(wrong))


def native_rows(plan,ref):
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    rows=[]
    for b in plan['batches']:
        if b['phase']!=planmod.DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            rows.append(dict(task='4class',candidate=b['setting']['id'],setting=b['setting'],phase=planmod.DATA_PHASE,
                batch=b['index'],slot=slot,**item,threshold_hz=20.,readout_gate_fraction=0.,**row_metadata(policy),
                native_seed=planmod.NATIVE_SEED,physical_native_path=dict(ref=ref,version=1,batch=b['index'],slot=slot,seed=planmod.NATIVE_SEED)))
    return rows,policy


def test_new_row_verifier_rejects_missing_paths_and_seed_slot_permutations():
    _,_,plan,_=setup_repeat();rows,policy=native_rows(plan,'owner/r1')
    assert validate_rows(rows,plan,policy)['native_data_paths']==720
    with pytest.raises(ValueError):validate_rows(rows[:-1],plan,policy)
    for change in (lambda r:r[0]['physical_native_path'].update(seed=1),lambda r:r[0].update(slot=1),
                   lambda r:r[0].update(repeat=0),lambda r:r.append(deepcopy(r[0]))):
        wrong=deepcopy(rows);change(wrong)
        with pytest.raises(ValueError):validate_rows(wrong,plan,policy)


def test_native_worker_ownership_and_numerical_child_are_exact():
    _,_,plan,_=setup_repeat();allocation=planmod.dispatch(plan);workers=[]
    for gpu in (0,1):
        indices=allocation['batches_by_gpu'][str(gpu)]
        batches=[dict(index=i,candidate=plan['batches'][i]['setting']['id'],phase=plan['batches'][i]['phase'],
            n=sum(x is not None for x in plan['batches'][i]['items'])) for i in indices]
        workers.append(dict(gpu=gpu,assigned_batches=indices,batches=batches,status='complete'))
    assert len(merge_worker_results(plan,workers,complete=True))==43
    wrong=deepcopy(workers);wrong[1]['batches'].append(wrong[0]['batches'][0])
    with pytest.raises(ValueError):merge_worker_results(plan,wrong,complete=True)
    assert verify(Path(__file__).resolve().parents[1])['numerical_child_AST_unchanged']


def test_R3_union_never_counts_R0_twice_or_all_R10_as_matched_precision():
    cap,spec,p1,base=setup_repeat(1);_,_,p2,_=setup_repeat(2)
    r1,_=native_rows(p1,'owner/r1');r2,_=native_rows(p2,'owner/r2')
    originals=[]
    for b in base['batches']:
        if b['phase']!='class_shared_coupling_actual_native_R1':continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            originals.append(dict(item,setting=b['setting'],batch=b['index'],slot=slot,native_seed=planmod.NATIVE_SEED,
                physical_native_path=dict(ref='owner/oldr0',version=1,batch=b['index'],slot=slot,seed=planmod.NATIVE_SEED)))
    reference=[deepcopy(r) for r in [*originals,*r1,*r2]]
    union,proof=validate_union(originals,{1:r1,2:r2},reference,p1['candidates'][0])
    assert len(union)==2160 and proof['original_R0_paths_reused']==720 and proof['new_R1_R2_paths']==1440
    assert not proof['final_R10_confirmation']
    with pytest.raises(ValueError):validate_union(originals,{1:originals,2:r2},reference,p1['candidates'][0])
    wrong=deepcopy(r2);wrong[0]['slot']=(wrong[0]['slot']+1)%20
    with pytest.raises(ValueError):validate_union(originals,{1:r1,2:wrong},reference,p1['candidates'][0])
    with pytest.raises(ValueError):validate_union(originals,{1:r1,2:r2},reference+reference,p1['candidates'][0])
