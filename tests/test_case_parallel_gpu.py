"""Synthetic spike replay tests; these do not simulate or qualify any GPU."""
from copy import deepcopy
import ast,inspect
from pathlib import Path
import numpy as np
import pytest
from behavioral.pilot.common import read,sha,fingerprint,THRESHOLDS
from behavioral.research import parallel_gpu as preserved
from behavioral.research import case_parallel_gpu as prospective
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.dominance_readout import population_order
from behavioral.research.gated_sustained_readout import evaluate_gated
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from decision.readout import causal_rates,threshold_readout
from tools.collect_connected_wang_results import verify_rasters


class Capsule:
    cases={'causal-kernel':dict(mapping_sha256='unchanged-mapping')}


def fixture(rule='gated_sustained_same_winner',window=1000.):
    cfg=WangConfig(3,batch_size=20,seed=20261102,stim_off_ms=50+window)
    clock=np.arange(30000)*.1;counts=np.zeros((20,3,30000),dtype=np.uint16);ticks=np.arange(600,30000)
    counts[0,1,ticks]=1;counts[2,:2,600:]=1
    # Replica-zero E raster exactly reconstructs its saved population counts.
    # Cycling240cells is a synthetic unit fixture, not a neuronal simulation.
    indices=240+np.arange(len(ticks))%240
    raw=dict(pool_counts=counts,time_ms=clock,raster_indices=indices,
        raster_times_ms=clock[ticks],raster_trial_ids=np.zeros(len(ticks),dtype=int),
        raster_pool_ids=np.ones(len(ticks),dtype=int),**{f'raster_i_{n}':np.array([],dtype=float if n=='times_ms' else int) for n in ('indices','times_ms','trial_ids','pool_ids')})
    settings=dict(id='locked',evidence_case='causal-kernel',gain=8.,contrast=1.,window_ms=window,
        mapping_sha256='unchanged-mapping',circuit=ExtendedCircuit().to_dict())
    items=[dict(source_id=f'cow/{s}',label=0,noise_level=.68,split='test_noisy',index=s,repeat=0,expected_slot=s) if s<3 else None for s in range(20)]
    batch=dict(index=2,items=items,setting=settings,phase='full_repeated_evaluation',global_batch_index=0)
    policy=dict(rule=rule,threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.5)
    if rule=='legacy_threshold_gate':policy.update(margin_hz=None,dwell_ms=0.,gate_fraction=.75)
    if rule=='sustained_same_winner':policy['gate_fraction']=0.
    job=dict(evidence_capsule=dict(manifest_sha256='unchanged-capsule'),decision_readout=policy)
    return cfg,raw,batch,job


def save(folder,rule='gated_sustained_same_winner',window=1000.,serializer=prospective.save_batch,change_future=False):
    cfg,raw,batch,job=fixture(rule,window)
    if change_future:raw['pool_counts'][0,0,12000:]=2
    evidence=np.zeros((20,30,3));meta=serializer(folder,batch,raw,evidence,40.,[0,1,2],ExtendedCircuit(),Capsule(),cfg,job)
    return cfg,raw,batch,job,meta


@pytest.mark.parametrize('window,gate_ms,crossing_ms',[(500.,300.,350.),(1000.,550.,600.)])
def test_saved_gated_outcomes_replay_exact_raw_spikes_and_physical_dwell_end(tmp_path,window,gate_ms,crossing_ms):
    folder=tmp_path/'case';cfg,raw,batch,job,meta=save(folder,window=window)
    with np.load(folder/'activity.npz',allow_pickle=False) as a:
        restored={name:a[name].copy() for name in a.files}
    np.testing.assert_array_equal(restored['pool_counts'],raw['pool_counts'])
    assert not restored['input_evidence'].any()
    verify_rasters(restored,restored['pool_counts'],3)
    rates=causal_rates(restored['pool_counts'],dt_ms=.1,pool_size=240,window_ms=50.)
    expected=evaluate_gated(population_order(rates),restored['time_ms'],[dict(job['decision_readout'],id='unit')],window_ms=window,stimulus_on_ms=50.)
    with np.load(folder/'selected_readout.npz',allow_pickle=False) as selected:
        assert set(selected.files)==set(expected)
        for field in expected:np.testing.assert_array_equal(selected[field],expected[field][0])
        assert selected['choice'][0]==1 and selected['availability_gate_ms'][0]==pytest.approx(gate_ms)
        assert selected['dwell_start_ms'][0]==pytest.approx(gate_ms)
        assert selected['crossing_time_ms'][0]==pytest.approx(crossing_ms)
        assert selected['neural_latency_ms'][0]==pytest.approx(crossing_ms-50.)
        assert selected['timeout'][1:3].all() and (selected['choice'][1:3]==-1).all()
    with np.load(folder/'readout.npz',allow_pickle=False) as raw_readout:
        for h in THRESHOLDS:
            values=threshold_readout(rates,restored['time_ms'],threshold_hz=h,stimulus_on_ms=50.)
            for field,value in values.items():np.testing.assert_array_equal(raw_readout[f'h{h:g}_{field}'],value)
    assert meta['decision_readout_policy']==job['decision_readout']
    assert meta['selected_readout_backend']=='exact_case_locked_policy_v1'
    assert meta['valid_slots']==[0,1,2] and meta['padded_slots']==list(range(3,20))
    assert meta['input_window_ms']==[50,50+window] and meta['native_seed']==cfg.seed
    assert meta['circuit_parameters']==ExtendedCircuit().to_dict()
    for name,spec in meta['artifacts'].items():assert sha(folder/name)==spec['sha256']


@pytest.mark.parametrize('rule',['legacy_threshold_gate','sustained_same_winner'])
def test_selected_readout_delegates_exact_existing_rules_without_mutating_old_backend(tmp_path,rule):
    _,raw,_,job,_=save(tmp_path/'new',rule)
    expected=apply_policy(causal_rates(raw['pool_counts']),raw['time_ms'],job['decision_readout'],window_ms=1000.)
    with np.load(tmp_path/'new/selected_readout.npz') as a:
        assert set(a.files)==set(expected)
        for field,value in expected.items():np.testing.assert_array_equal(a[field],value)
    assert preserved.BACKEND=='two_gpu_repeated_v1' and prospective.BACKEND=='two_gpu_case_policy_v1'
    if rule=='legacy_threshold_gate':
        _,_,_,_,old_meta=save(tmp_path/'old',rule,serializer=preserved.save_batch)
        new_meta=read(tmp_path/'new/batch.json')
        assert {k:v for k,v in new_meta.items() if k not in ('artifacts','decision_readout_policy','selected_readout_backend')}=={k:v for k,v in old_meta.items() if k!='artifacts'}
        for name in ('activity.npz','readout.npz','selected_readout.npz'):
            with np.load(tmp_path/'new'/name) as a,np.load(tmp_path/'old'/name) as b:
                assert a.files==b.files
                for field in a.files:np.testing.assert_array_equal(a[field],b[field])


def test_future_spikes_do_not_change_or_backdate_an_already_observed_decision(tmp_path):
    save(tmp_path/'before');save(tmp_path/'future',change_future=True)
    with np.load(tmp_path/'before/selected_readout.npz') as a,np.load(tmp_path/'future/selected_readout.npz') as b:
        for field in a.files:np.testing.assert_array_equal(a[field],b[field])


def test_new_executor_requires_explicit_adoption_and_preserves_canonical_dispatch(tmp_path,monkeypatch):
    _,_,batch,_=fixture();batches=[]
    for i in range(3):
        b=deepcopy(batch);b['index']=i
        if i<2:b['items']=[dict(control='background',source_id='control/background',label=-1,noise_level=0.,repeat=s) for s in range(20)]
        batches.append(b)
    plan=dict(schema='human_pilot_native_plan_v1',stage='robust_full_repeated',task='3class',seed=1729,
        batch_size=20,batches=batches,candidates=[batch['setting']],human_outcomes_included=False)
    plan['plan_sha256']=fingerprint(plan)
    assert prospective.dispatch(plan)==preserved.dispatch(plan)
    import decision.runner
    monkeypatch.setattr(decision.runner,'gpu_preflight',lambda:pytest.fail('No GPU operation is allowed in this unit test'))
    job=dict(native_plan=plan,native_execution=preserved.BACKEND,recurrent_fitting=False,circuit_variant='extended_runtime_v2')
    with pytest.raises(ValueError,match='Explicit'):prospective.run_stage(job,'unused',tmp_path/'invalid',0,'unused')


def test_invalid_policy_or_padding_is_rejected_before_publishing_a_batch(tmp_path):
    cfg,raw,batch,job=fixture();job['decision_readout']['dwell_ms']=25.
    with pytest.raises(ValueError):prospective.save_batch(tmp_path/'invalid',batch,raw,np.zeros((20,30,3)),40.,[0,1,2],ExtendedCircuit(),Capsule(),cfg,job)
    assert not (tmp_path/'invalid').exists()
    job['decision_readout']['dwell_ms']=50.
    with pytest.raises(ValueError,match='slots'):prospective.save_batch(tmp_path/'padding',batch,raw,np.zeros((20,30,3)),40.,[0,1],ExtendedCircuit(),Capsule(),cfg,job)
    assert not (tmp_path/'padding').exists()


def test_neural_worker_device_selection_dispatch_and_replay_code_are_preserved():
    # Static equality protects the actual compiler/run_args/collection path,
    # rather than merely checking a twenty-replica label in metadata.
    for name in ('dispatch','worker_environment','validate_counts','merge_worker_results','physical_device','child'):
        old=ast.dump(ast.parse(inspect.getsource(getattr(preserved,name))),include_attributes=False)
        new=ast.dump(ast.parse(inspect.getsource(getattr(prospective,name))),include_attributes=False)
        assert new==old,name
    new=inspect.getsource(prospective.run_stage)
    new=new.replace("    from behavioral.research.case_locked_readout import validate_policy\n    validate_policy(job['decision_readout'])\n",'')
    assert ast.dump(ast.parse(new),include_attributes=False)==ast.dump(ast.parse(inspect.getsource(preserved.run_stage)),include_attributes=False)
