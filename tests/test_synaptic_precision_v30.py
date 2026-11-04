from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.synaptic_precision import SynapticCircuit,parameter_vectors,mean_matched_schedule
from tools.synaptic_precision_graph_source import verify


def test_graph_retains_all_undeclared_original_neural_operations():
    assert verify(Path(__file__).resolve().parents[1])


def test_replica_parameters_and_background_are_not_mixed():
    cfg=WangConfig(4,batch_size=2)
    a=SynapticCircuit(inhibitory_tau_ms=7.5,gaba_decay_ms=3.,sensory_event_scale=2.)
    b=SynapticCircuit(inhibitory_tau_ms=15.,gaba_decay_ms=8.,sensory_event_scale=.5)
    v=parameter_vectors(cfg,[a,b])
    assert np.all(v['inhibitory_tau_ms'][:400]==7.5) and np.all(v['inhibitory_tau_ms'][400:]==15.)
    assert np.all(v['sensory_event_scale_e'][:1600]==2.) and np.all(v['sensory_event_scale_e'][1600:]==.5)
    assert np.all(v['background_i_hz']==2400.)
    assert np.all(v['background_e_hz'].reshape(2,1600)[:,:960]==2392.)


def test_mean_matching_preserves_sensory_charge_not_each_image_total():
    cfg=WangConfig(3,batch_size=2)
    rates=np.arange(1,37,dtype=float).reshape(6,2,3)
    params=[SynapticCircuit(sensory_event_scale=2.),SynapticCircuit(sensory_event_scale=.5,ampa_decay_ms=3.)]
    physical=mean_matched_schedule(RateSchedule(rates),cfg,params).rates_hz
    for slot,p in enumerate(params):
        np.testing.assert_allclose(physical[:,slot]*p.sensory_event_scale*p.ampa_decay_ms,rates[:,slot]*2.,rtol=0,atol=1e-12)
    assert not np.allclose(physical.sum(axis=2),physical.sum(axis=2)[0])
    assert np.array_equal(mean_matched_schedule(np.zeros_like(rates),cfg,params).rates_hz,np.zeros_like(rates))


def test_future_bins_do_not_modify_earlier_rates_or_other_replicas():
    cfg=WangConfig(3,batch_size=2)
    reference=np.ones((30,2,3))*200.;changed=reference.copy();changed[20:,1]=800.
    params=[SynapticCircuit(sensory_event_scale=2.),SynapticCircuit(sensory_event_scale=3.)]
    a=mean_matched_schedule(reference,cfg,params).rates_hz
    b=mean_matched_schedule(changed,cfg,params).rates_hz
    assert np.array_equal(a[:20],b[:20]) and np.array_equal(a[:,0],b[:,0])


def test_invalid_rates_and_parameters_fail_without_silent_clipping():
    cfg=WangConfig(3,batch_size=1)
    with pytest.raises(ValueError):mean_matched_schedule(np.ones((5,1,3))*10000,cfg,SynapticCircuit(sensory_event_scale=.5))
    for key,value in [('gaba_decay_ms',.1),('inhibitory_tau_ms',100.),('sensory_event_scale',float('nan')),('ampa_decay_ms',0.)]:
        with pytest.raises(ValueError):replace(SynapticCircuit(),**{key:value})


def test_canary_preserves_parent_physics_and_reads_back_real_parameters():
    from tools.synaptic_precision_canary_source import derive
    root=Path(__file__).resolve().parents[1]
    generated=derive(root)
    assert generated==(root/'behavioral/research/synaptic_precision_nominal.py').read_bytes()
    text=generated.decode('utf-8')
    assert 'run_verified_argument_transport(br.device,model.run_args(schedule,ExtendedCircuit())' in text
    assert 'physical=mean_matched_schedule(RateSchedule(reference),cfg,p)' in text
    assert 'decision.synaptic_precision_validation' in text
    assert 'original=native_equal(reference,arrays[0,\'sequential\'])' in text


def test_independent_review_and_finite_monitor_derivations_are_frozen():
    from tools.synaptic_precision_review_sources import receipt,collector,controller
    root=Path(__file__).resolve().parents[1]
    for name,fn in [('tools/review_synaptic_precision_readback.py',receipt),
                    ('tools/collect_synaptic_precision_nominal.py',collector),
                    ('tools/monitor_synaptic_precision_nominal.py',controller)]:
        assert (root/name).read_bytes()==fn(root)


def test_actual_readback_rejects_wrong_inhibitory_tau_and_wrong_sensory_tape(tmp_path):
    import hashlib,json
    from tools.review_synaptic_precision_readback import verify_receipt
    cfg=WangConfig(3,batch_size=2)
    parameters=[SynapticCircuit(inhibitory_tau_ms=6.,ampa_decay_ms=1.5,gaba_decay_ms=3.,sensory_event_scale=.6).to_dict(),
                SynapticCircuit(inhibitory_tau_ms=16.,ampa_decay_ms=3.,gaba_decay_ms=8.,sensory_event_scale=2.5).to_dict()]
    rates=np.arange(36,dtype=np.float64).reshape(6,2,3)
    fields={'fit_tau_ampa':lambda p:p['ampa_decay_ms']/1000.,
        'fit_tau_gaba':lambda p:p['gaba_decay_ms']/1000.,'fit_sensory_jump':lambda p:p['sensory_event_scale']}
    arrays={};records=[]
    for owner,n in [('wang_e',1600),('wang_i',400)]:
        getters=dict(fields,tau=lambda p:p['inhibitory_tau_ms' if owner=='wang_i' else 'excitatory_tau_ms']/1000.)
        for field,getter in getters.items():
            name=owner+'.'+field;value=np.repeat([getter(p) for p in parameters],n).astype(np.float64)
            arrays[name]=value
            records.append(dict(variable=name,kind='VariableView',filename=name.lower()+'.dat',sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    packed=np.concatenate((rates,np.zeros((6,2,1))),axis=2).reshape(6,-1)
    records.append(dict(variable='stimulus',kind='TimedArray',shape=list(packed.shape),sha256=hashlib.sha256(packed.tobytes()).hexdigest()))
    payload=tmp_path/'arguments.readback.npz';np.savez_compressed(payload,**arrays)
    record=dict(status='device_run_completed_readback_verified',original_variable_names_preserved=True,
        no_physical_parameter_or_equation_change=True,arrays=records,
        readback_payload=dict(file_name=payload.name,bytes=payload.stat().st_size,sha256=hashlib.sha256(payload.read_bytes()).hexdigest()),
        parameter_readback=[dict(passed=True) for name in arrays])
    path=tmp_path/'arguments.json';path.write_text(json.dumps(record))
    class Inventory:
        def json(self,name):return json.loads((tmp_path/name).read_text())
        def get(self,name):return tmp_path/name
    assert verify_receipt(Inventory(),path.name,parameters,rates)['passed']
    wrong=[dict(p,inhibitory_tau_ms=20.) for p in parameters]
    with pytest.raises(AssertionError):verify_receipt(Inventory(),path.name,wrong,rates)
    with pytest.raises(ValueError,match='sensory schedule'):verify_receipt(Inventory(),path.name,parameters,rates+1.)


def test_child_path_fix_only_propagates_the_same_source_and_cannot_loop():
    import ast
    from tools.build_synaptic_precision_jobs import PARENT_BOOT
    from tools.repair_synaptic_precision_child_path import repaired_bootstrap
    fixed=repaired_bootstrap(PARENT_BOOT)
    assert "os.environ['PYTHONPATH']=str(code)" in fixed
    restored=fixed.replace("\nos.environ['PYTHONPATH']=str(code)",'').replace('threading,os','threading')
    assert ast.dump(ast.parse(restored))==ast.dump(ast.parse(PARENT_BOOT))
    with pytest.raises(ValueError):repaired_bootstrap(fixed)


def test_v30_dashboard_explicitly_distinguishes_probe_from_a_behavioral_fit():
    from datetime import datetime,timezone
    from tools.watch_research import current_wang_bo,enrich
    job=dict(job='probe',account='aahm18766',n_choices=3,kernel_slug='aahm18766/probe',
        current_synaptic_precision_v30=True)
    assert current_wang_bo(job)
    assert not current_wang_bo(dict(job,current_synaptic_precision_v30=False))
    row=dict(account=job['account'],job='probe',version=1,status='COMPLETE',lines=[],gpu=None,
        stage_line='Waiting for progress logs',progress_history=[])
    entry=dict(job=job,state_path=Path('absent/deployment.json'))
    value=enrich(row,entry,datetime.now(timezone.utc))
    assert 'no human fit' in value['role'] and 'review required' in value['stage_line']
