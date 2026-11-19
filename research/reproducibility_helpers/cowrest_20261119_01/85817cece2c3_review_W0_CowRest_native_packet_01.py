"""Independently rebuild the full prepared W0 packet, actual loader and routing."""
import copy,hashlib,io,json,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def run(registration):
    reg=read(registration);assert reg['source']==pin(__file__)
    for v in reg['pins']:assert pin(v['path'])['sha256']==v['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        from tools import collect_shared_W0_CowRest_wang as collector,shared_W0_CowRest_wang_native as native
        from tools import review_shared_W0_CowRest_native as core
        d=Path(reg['deployment']['path']);assert pin(d)['sha256']==reg['deployment']['sha256']
        ctx=collector.intake(reg['approved_repo'],d,allow_prepared=True);uploaded=ctx['uploaded'];model=ctx['inputs'];request=ctx['request'];identity=request['input_identity']
        a=Path(reg['approved_repo'])
        for name in ['decision/config.py','decision/synaptic_precision_graph.py','behavioral/research/roshan_native_protocol.py','behavioral/research/wang_accuracy_dt_stage.py','behavioral/research/control_eligibility.py']:
            assert uploaded[name]==(a/name).read_bytes(),name
        oldreview=checked(reg['prior_same_physics_GPU_review']);assert oldreview['status']=='passed' and oldreview['full_raw_auditor_replayed_in_RAM']
        oldbank=checked(oldreview['verified_bank']);old=checked(oldbank['deployment']);oldoverlay=ctx['audit'].verified_uploaded_overlay(old)
        assert uploaded['decision/sized_kinetic_validation.py']==oldoverlay['decision/sized_kinetic_validation.py']
        assert oldbank['records'][0]['intrinsic_parameters']==identity['intrinsic_parameters']
        assert set(k for k in uploaded if k.endswith('.npy'))=={'candidate_evidence.npy','candidate_head.npy'}
        for name,raw in uploaded.items():
            if name.endswith('.py'):compile(raw,name,'exec')
        job=json.loads(uploaded['base_job.json']);scratch=Path(reg['loader_fixture_root']).resolve();scratch.mkdir(exist_ok=False)
        relative=Path(job['descriptive_evidence']['relative_directory']);target=(scratch/relative).resolve();assert target.is_relative_to(scratch);target.mkdir(parents=True,exist_ok=False)
        with zipfile.ZipFile(model['manifest']['pins']['original_capsule']['path']) as z:
            for name in ['manifest.json','evidence.npz']:(target/name).write_bytes(z.read((relative/name).as_posix()))
        for name in [native.REQUEST_FILE,native.ASSET_FILE,native.HEAD_FILE]:(scratch/name).write_bytes(uploaded[name])
        loaded=native.load_inputs(scratch,SimpleNamespace(evidence=model['original_evidence'],gain=model['gain_hz']),job,identity['geometry'],identity['native_protocol'],model['plan'])
        ratios=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)));rates={}
        for role,expected in [('reference',model['original_evidence']),('candidate',model['candidate_evidence'])]:
            routed=np.stack([native.route_evidence('data',model['original_evidence'][i],i,role,loaded) for i in range(720)])
            assert np.array_equal(routed,expected)
            native.validate_stage(request,role,identity['class_gain_spec'],identity['intrinsic_parameters'],[0],'all',[25.])
            native.validate_command(request,'technical-anchor','anchor',identity['geometry']['center'],identity['class_gain_spec'])
            assert all(np.array_equal(native.route_evidence('anchor',model['original_evidence'][i],i,'technical-anchor',loaded),model['original_evidence'][i]) for i in [0,359,719])
            assert native.proof_metadata(request,role,'control')['effective_DATA_head_file_sha256'] is None
            actual=routed*identity['gain_hz']*ratios[None,:,None];assert np.isfinite(actual).all() and actual.min()>=0 and actual.max()*.0001<1
            rates[role]=float(actual.max()*.0001)
        failures=[]
        def rejects(name,call):
            try:call()
            except (ValueError,AssertionError):failures.append(name)
            else:raise AssertionError('Negative contract accepted: '+name)
        wrong=copy.deepcopy(identity['intrinsic_parameters']);wrong['nmda_conductance_scale']=1.
        rejects('default_anchor_parameters_cannot_replace_actual_DATA',lambda:native.validate_command(request,'candidate','data',wrong,identity['class_gain_spec']))
        rejects('actual_DATA_parameters_cannot_replace_original_anchors',lambda:native.validate_command(request,'technical-anchor','anchor',identity['intrinsic_parameters'],identity['class_gain_spec']))
        rejects('R1_cannot_be_labeled_R3',lambda:native.validate_stage(request,'candidate',identity['class_gain_spec'],identity['intrinsic_parameters'],[0,1,2],'all',[25.]))
        rejects('foreign_image_index',lambda:native.route_evidence('data',model['original_evidence'][0],720,'candidate',loaded))
        rejects('nominal_controls_cannot_use_DATA_tensor',lambda:native.route_evidence('control',model['original_evidence'][0],0,'candidate',loaded))
        wrong_request=copy.deepcopy(request);wrong_request['accepted']=True
        rejects('no_acceptance_from_request',lambda:native.validate_request(wrong_request))
        headpath=scratch/native.HEAD_FILE;raw=headpath.read_bytes();headpath.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        rejects('candidate_weight_corruption',lambda:native.load_inputs(scratch,SimpleNamespace(evidence=model['original_evidence'],gain=model['gain_hz']),job,identity['geometry'],identity['native_protocol'],model['plan']))
        headpath.write_bytes(raw)
        oldrows,target_human=collector.reference_rows(ctx);assert len(oldrows)==720 and target_human['observations']==14324
        rejects('missing_native_image',lambda:core.verify_streams(oldrows[:-1],model['plan'],[0]))
        duplicate=oldrows[:-1]+[oldrows[0]];rejects('duplicate_native_image',lambda:core.verify_streams(duplicate,model['plan'],[0]))
        assert set(core.ADAPTED_FUNCTION_SOURCES)=={'verify_python_overlay','arm_identities','verify_streams','raw_trial_core'}
        assert 'range(36)' in core.ADAPTED_FUNCTION_SOURCES['raw_trial_core'] and 'zero_gain_spec(4)' in core.ADAPTED_FUNCTION_SOURCES['arm_identities']
        assert uploaded['candidate_evidence.npy']==Path(model['manifest']['payloads']['candidate_DATA_evidence']['path']).read_bytes()
        assert uploaded['candidate_head.npy']==Path(model['manifest']['payloads']['candidate_shared_head']['path']).read_bytes()
        # The frozen original visual capsule and its guards are still the source
        # of every original anchor; the new supervised head is a distinct DATA model.
        assert identity['frozen_visual_model_changed'] is False and identity['human_target_data_uploaded'] is False
        proto=identity['native_protocol'];assert (proto['stimulus_onset_ms'],proto['stimulus_duration_ms'],proto['threshold_hz'],proto['rate_window_ms'])==(50.,500.,25.,50.)
        assert identity['DT_slope']==1. and identity['DT_offset_s']==.40484409904298024 and identity['global_gain']==8. and identity['contrast']==1.
        assert identity['static_q95']==1.1304641207245285 and identity['geometry']['total_neurons']==4000
        result=dict(schema='independent_complete_W0_CowRest_native_packet_review_v1',status='passed_local_packet_only',reviewed_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(registration),deployment=reg['deployment'],prepared_source_fingerprint=ctx['sealed']['source_fingerprint'],
            all720_role_input_values_and_actual_loader_verified=True,shared_candidate_weight_and_evidence_bytes_exact=True,
            full_bootstrap_and_complete_source_model_allowlist_verified=True,raw_auditor_adaptation_explicit_4class_720_36_batches=True,
            original_reference_and_anchors_unchanged=True,stored_default_geometry_center_and_actual_DATA_parameters_bound_separately=True,
            original_neural_equations_protocol_dt_and_DT_offset_unchanged=True,six_physical_cases_reused_from_exact_terminal_GPU_verified_source=True,
            fresh_CPU_CUDA_both_GPU_replay_is_still_required=True,all468_reference_array_checks_required=True,
            negative_contract_tests=failures,negative_tests_passed=len(failures),maximum_step_probability=rates,
            no_new_human_or_target_upload=True,no_per_image_fitted_weights=True,CPU_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
    out=Path(reg['output']);out.mkdir(exist_ok=False)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],negative_tests_passed=len(failures),report=pin(out/'report.json'))))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
