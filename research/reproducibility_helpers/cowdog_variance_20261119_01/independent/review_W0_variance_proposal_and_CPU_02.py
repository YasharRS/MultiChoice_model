"""Independently admit only the registered event variance and physical fixture."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,importlib.util,json,sys,time


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256']
    return json.loads(Path(receipt['path']).read_bytes())


def fixture_config(value):
    from dataclasses import fields
    from decision.config import WangConfig
    allowed={field.name for field in fields(WangConfig) if field.init}
    cfg=WangConfig(**{key:item for key,item in value.items() if key in allowed})
    assert cfg.to_dict()==value, 'Complete derived geometry and clock must round-trip exactly'
    return cfg


def run(regpath):
    reg=json.loads(regpath.read_bytes());cpu,wall=time.process_time(),time.monotonic()
    assert pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    sys.path.insert(0,reg['repo'])
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    out=Path(reg['output']);assert not out.exists()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        from decision.synaptic_precision import SynapticCircuit,mean_matched_schedule
        from decision.config import WangConfig
        from decision.inputs import RateSchedule
        from decision.validation import compare_snapshots,_trial_snapshot
        plan=checked(reg['proposal']);bridge=checked(reg['bridge_lock'])
        assert bridge['geometry']['total_neurons']==4000 and bridge['DT_slope']==1.
        assert bridge['DT_offset_s']==plan['fixed_DT_offset_s']==.40484409904298024
        assert plan['head_sha256']==bridge['selected_head_sha256']
        assert plan['evidence_sha256']==bridge['base_evidence_sha256']
        reference=bridge['current_intrinsic_parameters'];candidate=dict(reference,sensory_event_scale=1.5)
        assert plan['parameters_by_role']==dict(reference=reference,candidate=candidate)
        assert reference['sensory_event_scale']==1. and plan['class_log_gains']==[0.,0.,0.,0.]
        assert {k for k in reference if reference[k]!=candidate[k]}=={'sensory_event_scale'}
        assert SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.).to_dict()==reference
        CPU=checked(reg['CPU_receipt']);report=checked(CPU['fixture_report'])
        assert CPU['CPU_fixture_passed'] and CPU['GPU_validation_still_required'] and not CPU['behavioral_fit']
        assert report['full_neurons_per_replica']==4000 and report['batch_size']==2
        assert report['passed'] and report['cpu_cuda_validated'] is False
        cases=report['cases'];assert set(cases)=={'default','mixed_ab','mixed_ba','variance_ab','variance_ba','variance_pair'}
        assert cases['variance_ab']['parameters']==[reference,candidate]
        assert cases['variance_ba']['parameters']==[candidate,reference]
        assert cases['variance_pair']['parameters']==[candidate,candidate]
        root=Path(CPU['fixture_report']['path']).parent
        for name,h in report['artifacts'].items():
            assert Path(name).name==name and pin(root/name)['sha256']==h
        cfg=fixture_config(report['config']);assert cfg.n_choices==4 and cfg.total_neurons==4000
        for name in cases:
            assert cases[name]['cpu']['passed']
        isolation=0
        for name in ['mixed_ab','variance_ab','variance_ba','variance_pair']:
            with np.load(root/f'cpu_{name}.npz',allow_pickle=False) as value:batch=dict(value)
            for slot in range(2):
                assert cases[name][f'isolated_slot_{slot}']['passed']
                with np.load(root/f'cpu_{name}_isolated_{slot}.npz',allow_pickle=False) as value:single=dict(value)
                assert compare_snapshots(single,_trial_snapshot(batch,slot,cfg))['passed'];isolation+=1
        with np.load(root/'fixture.npz',allow_pickle=False) as value:rates=np.asarray(value['rates_hz'])
        # The physical fixture uses deterministic p=0/1 pulses; dose matching is
        # a separate calculation and cannot replace CPU/CUDA array agreement.
        expected=RateSchedule(rates,dt_ms=cfg.dt_ms)
        params=[SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.),
                SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.,sensory_event_scale=1.5)]
        physical=mean_matched_schedule(expected,cfg,params).rates_hz
        jumps=np.asarray([1.,1.5])[None,:,None]
        assert np.allclose(physical*jumps,rates,rtol=8*np.finfo(float).eps,atol=0)
        assert np.array_equal(physical[rates==0],np.zeros_like(physical[rates==0]))
        assert np.all(physical>=0) and np.all(physical*cfg.dt_ms/1000<=1)
        assert np.array_equal(physical[:,0,:],rates[:,0,:])
        scope=checked(reg['cache_scope_audit'])
        assert scope['matching_nonunit_event_scale_nodes']==[]
        result=dict(schema='independent_W0_sensory_variance_proposal_CPU_review_v1',status='passed',
            registered_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),registration=pin(regpath),
            proposal=reg['proposal'],CPU_receipt=reg['CPU_receipt'],cache_scope_audit=reg['cache_scope_audit'],
            class_log_gains=[0.,0.,0.,-0.],proposed_intrinsic_parameters=candidate,reference_parameters=reference,
            only_one_intrinsic_parameter_changed=True,original_three_physical_cases_retained=True,
            six_CPU_cases_passed=True,eight_saved_isolated_cases_independently_compared=isolation,
            every_CPU_fixture_artifact_rehashed=len(report['artifacts']),mean_event_increment_preserved=True,
            zero_input_remains_zero=True,unclipped_physical_probability_domain_passed=True,
            reference_rate_program_bit_exact=True,finite_Bernoulli_variance_formula='p*(1.5-p) vs p*(1-p)',
            old_2000neuron_precision_results_not_new_model_measurements=True,
            metadata_audit_is_bounded_not_an_exhaustive_claim_no_noise_model_was_ever_tested=True,
            GPU_CPU_CUDA_technical_replay_and_full_native_scoring_still_required=True,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    out.mkdir()
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='proposal_and_CPU_physics_independently_passed',report=pin(out/'report.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True)
    run(parser.parse_args().registration)
