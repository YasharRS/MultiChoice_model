from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint
from behavioral.research import incumbent_repeat_compare_plan as compare
from behavioral.research import incumbent_precision_plan as precision
from behavioral.research.incumbent_repeat_compare_gpu import merge_worker_results
from behavioral.research.incumbent_repeat_compare_validation import validate_rows
from behavioral.research.incumbent_repeat_compare_input import batch_input
from behavioral.research.class_shared_coupling_input import batch_input as static_input
from behavioral.research.case_locked_readout import row_metadata
from tools.incumbent_repeat_compare_sources import verify
from test_incumbent_repeat_confirmation import setup_repeat
from test_class_shared_coupling_capsule import setup as cap_setup
from decision.synaptic_precision import SynapticCircuit


def setup_compare(repeat=1):
    cap,spec,static,_=setup_repeat(repeat)
    old=precision.extend(static['base_plan'],1.5,static['current_input_anchor'])
    variance=dict(batch=deepcopy(old['batches'][7]),mapping_sha256=static['candidates'][0]['mapping_sha256'])
    design=dict(static_design=spec,variance_anchor=variance)
    return cap,design,compare.make_plan(cap,'4class',design),static


@pytest.mark.parametrize('repeat',[1,2])
def test_exact80_batches_two_cases_same_reference_streams_and_R0_is_unscored(repeat):
    _,_,plan,static=setup_compare(repeat);allocation=compare.dispatch(plan)
    assert len(plan['batches'])==80 and plan['coverage']['native_data_paths']==1440
    assert plan['coverage']['full_R3_union_paths_both_conditions']==4320
    assert plan['batches'][6]['phase']==compare.CURRENT_PHASE
    assert plan['batches'][7]['phase']==compare.VARIANCE_ANCHOR_PHASE
    assert all(i['repeat']==0 for b in plan['batches'][6:8] for i in b['items'] if i is not None)
    cases={c['id']:{} for c in plan['candidates']}
    for b in plan['batches'][8:]:
        assert b['phase']==compare.DATA_PHASE
        for slot,i in enumerate(b['items']):
            if i is None:continue
            assert i['repeat']==repeat and i['expected_slot']==slot
            cases[b['setting']['id']][i['index']]=(slot,i['source_id'],i['label'],i['noise_level'])
    first,second=cases.values()
    assert set(first)==set(second)==set(range(720)) and first==second
    a1,a15=plan['candidates'];assert a1==static['candidates'][0]
    assert a15['circuit']['sensory_event_scale']==1.5
    assert dict(a15['circuit'],sensory_event_scale=1.)==a1['circuit']
    assert len(allocation['batches_by_gpu']['0'])==len(allocation['batches_by_gpu']['1'])==40


def test_only_locked_two_conditions_and_original_repeat_allowed():
    _,_,base,_=setup_compare()
    def refreshed(p):
        p['plan_sha256']=fingerprint({n:v for n,v in p.items() if n!='plan_sha256'});return p
    for edit in (
        lambda p:p['candidates'][1]['circuit'].update(sensory_event_scale=2.5),
        lambda p:p['candidates'][1]['circuit'].update(tau_nmda_ms=75.),
        lambda p:p['batches'][8]['items'][0].update(repeat=0),
        lambda p:p['batches'][44]['items'][0].update(expected_slot=1),
        lambda p:p['batches'].pop(),
        lambda p:p['coverage'].update(native_repeats_per_image=10),
    ):
        bad=deepcopy(base);edit(bad)
        with pytest.raises(ValueError):compare.dispatch(refreshed(bad))


def test_mean_matched_input_keeps_same_evidence_and_compensates_once(tmp_path,monkeypatch):
    cap,_,_,cfg=cap_setup(tmp_path,monkeypatch,k=4,settings=dict(mix=.4,gain=1.08,temporal_tilt=-.1))
    point=dict(id='a1',gain=8.,contrast=1.,window_ms=1000.,evidence_case='class-shared-transfer',
        mapping_sha256=cap.manifest['mapping_sha256'],circuit=SynapticCircuit().to_dict())
    items=[dict(index=i,split='test_noisy',repeat=1,expected_slot=i,**cap.samples['test_noisy'][i]) for i in range(3)]+[None]*17
    base=dict(index=8,phase=compare.DATA_PHASE,setting=point,items=items)
    e,g,slots,p,r,a=batch_input(cap,base,cfg)
    oe,og,os,op,orr,oa=static_input(cap,base,cfg)
    np.testing.assert_array_equal(e,oe);np.testing.assert_array_equal(r,orr);assert g==og and slots==os
    changed=deepcopy(base);changed['setting']['circuit']['sensory_event_scale']=1.5
    e2,g2,s2,p2,r2,audit=batch_input(cap,changed,cfg)
    np.testing.assert_array_equal(e2,e);np.testing.assert_array_equal(r2,r/1.5)
    assert g2==g/1.5 and p2.sensory_event_scale==1.5 and s2==slots
    np.testing.assert_allclose(r2*1.5,r,rtol=0,atol=2e-12)
    assert audit['frozen_comparative_precision_condition']==1.5
    changed['setting']['circuit']['sensory_event_scale']=2.5
    with pytest.raises(ValueError):batch_input(cap,changed,cfg)


def test_two_case_path_verifier_and_canonical_workers_keep_real_counts():
    _,_,plan,_=setup_compare();policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    rows=[]
    for b in plan['batches']:
        if b['phase']!=compare.DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            rows.append(dict(task='4class',candidate=b['setting']['id'],setting=b['setting'],phase=compare.DATA_PHASE,
                batch=b['index'],slot=slot,**item,threshold_hz=20.,readout_gate_fraction=0.,**row_metadata(policy),
                native_seed=compare.NATIVE_SEED,physical_native_path=dict(ref='owner/paired',version=1,batch=b['index'],slot=slot,seed=compare.NATIVE_SEED)))
    proof=validate_rows(rows,plan,policy);assert proof['native_data_paths']==1440 and proof['native_conditions_per_image']==2
    with pytest.raises(ValueError):validate_rows(rows[:-1],plan,policy)
    bad=deepcopy(rows);bad[-1]=deepcopy(rows[0])
    with pytest.raises(ValueError):validate_rows(bad,plan,policy)
    allocation=compare.dispatch(plan);workers=[]
    for gpu in (0,1):
        ids=allocation['batches_by_gpu'][str(gpu)]
        records=[dict(index=i,candidate=plan['batches'][i]['setting']['id'],phase=plan['batches'][i]['phase'],
            n=sum(x is not None for x in plan['batches'][i]['items'])) for i in ids]
        workers.append(dict(gpu=gpu,assigned_batches=ids,batches=records,status='complete'))
    assert len(merge_worker_results(plan,workers,complete=True))==80
    bad=deepcopy(workers);bad[1]['batches'].append(bad[0]['batches'][0])
    with pytest.raises(ValueError):merge_worker_results(plan,bad,complete=True)
    proof=verify(Path(__file__).resolve().parents[1]);assert proof['numerical_child_AST_unchanged'] and not proof['execution_ready']
