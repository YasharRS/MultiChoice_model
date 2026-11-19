"""Admit the complete concrete variance notebook without running its model."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,inspect,io,json,os,sys,time,zipfile
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
A=R.parent/'Multichoice_goal38_approved_c119e37'


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256']
    return json.loads(Path(receipt['path']).read_bytes())


def run(regpath):
    reg=json.loads(regpath.read_bytes());cpu,wall=time.process_time(),time.monotonic()
    assert pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    sys.path.insert(0,str(A))
    from tools import deploy_wang_accuracy_dt as deploy,review_wang_accuracy_dt_native as audit
    assert Path(deploy.__file__).resolve()==A/'tools/deploy_wang_accuracy_dt.py'
    assert Path(audit.__file__).resolve()==A/'tools/review_wang_accuracy_dt_native.py'
    sys.path.insert(0,str(R))
    import numpy as np
    from tools import w0_sensory_variance_contract as native,w0_sensory_variance_fixture as fixture
    from tools import intrinsic_filtered_wang_gpu as original
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        doc=checked(reg['deployment']);study=checked(reg['study'])
        assert doc['status']=='prepared_local' and doc['parents']==[] and 'submission' not in doc
        assert doc['job']['account']==doc['job']['profile']=='yasharkhiabanian'
        assert doc['job']['expected_version_number']==1
        directory=Path(reg['deployment']['path']).parent
        metadata=json.loads((directory/'kernel-metadata.json').read_bytes())
        assert metadata['is_private'] and metadata['enable_gpu'] and metadata['enable_tpu'] is False
        assert metadata['machine_shape']=='NvidiaTeslaT4' and metadata['kernel_sources']==[]
        overlay=audit.verified_uploaded_overlay(doc)
        request=json.loads(overlay['accuracy_dt_native_request.json'])
        assert request==doc['request']==checked(study['request'])['native_request']
        proposal=checked(study['proposal_review']);assert proposal['status']=='passed'
        assert study['proposal_review']['sha256']==native.PROPOSAL_REVIEW_SHA256
        bridge=checked(study['bridge_lock']);reference,candidate=native.parameter_pair()
        native.validate_trials(request,reference,bridge['selected_class_gain_spec'],bridge['mode'])
        assert {key for key in reference if reference[key]!=candidate[key]}=={'sensory_event_scale'}
        assert candidate['sensory_event_scale']==1.5 and native.candidate_spec()==native.zero_gain_spec(4)
        prep=json.loads((directory/'local_preparation.json').read_bytes())
        oldprep=checked(reg['prior_actual_preparation'])
        changes={key for key in prep['physics_source_sha256'] if prep['physics_source_sha256'][key]!=oldprep['physics_source_sha256'][key]}
        assert changes=={'tools/final_wang_kaggle_gpu.py'}
        assert set(prep['physics_source_sha256'])==set(original.adaptive.PHYSICS)
        assert overlay['decision/sized_kinetic_validation.py']==fixture.overlay((A/'decision/sized_kinetic_validation.py').read_bytes().decode()).encode()
        for name,h in prep['physics_source_sha256'].items():
            raw=overlay[name]
            if name=='tools/final_wang_kaggle_gpu.py':raw=raw.replace(original.adaptive.TELEMETRY.encode(),b'')
            assert hashlib.sha256(raw).hexdigest()==h
        for name in ['intrinsic_filtered_wang_native.py','intrinsic_filtered_wang_hosted_entry.py',
                     'w0_sensory_variance_contract.py','w0_sensory_variance_hosted_entry.py','w0_sensory_variance_fixture.py']:
            assert overlay['tools/'+name]==(R/'tools'/name).read_bytes()
        assert not [name for name in overlay if any(word in name.lower() for word in ['target.json','human.csv','credentials','kaggle.json'])]
        from tools import w0_sensory_variance_admission as admission
        from tools import w0_sensory_variance_runtime_fix as runtime
        from tools import w0_sensory_variance_fixed_hosted_entry as fixed_entry
        from tools import w0_sensory_variance_fixed_gpu as fixed_packet
        from decision.synaptic_precision import SynapticCircuit
        old_doc=checked(reg['failed_deployment']);old_overlay=audit.verified_uploaded_overlay(old_doc)
        assert request==old_doc['request']
        assert overlay['tools/final_wang_kaggle_gpu.py']==admission.worker_overlay(old_overlay['tools/final_wang_kaggle_gpu.py'].decode()).encode()
        assert overlay['tools/staged_wang_native_runner.py']==old_overlay['tools/staged_wang_native_runner.py']
        for name in fixed_packet.EXTRA_FILES:
            assert overlay['tools/'+name]==(R/'tools'/name).read_bytes()
        assert overlay['tools/accuracy_dt_wang_hosted_entry.py']==b'from tools.w0_sensory_variance_fixed_hosted_entry import run\n'
        assert fixed_entry.run.__globals__['StagedNativeRunner'] is runtime.RegisteredVarianceRunner
        runner=runtime.RegisteredVarianceRunner.__new__(runtime.RegisteredVarianceRunner)
        runner.center=SynapticCircuit().to_dict()
        for point in (reference,candidate):
            assert runner._checked_parameters(point)==point
            projected=admission.parameters_for_original_guard(point,runner.center,'data')
            assert projected==dict(point,sensory_event_scale=1.)
        _,collector_source=fixed_packet.collector_function()
        assert 'replay_with_registered_fixture' in collector_source
        for name,data in overlay.items():
            if name.endswith('.py'):compile(data,name,'exec')
        job=json.loads(overlay['base_job.json']);plan=json.loads(overlay['paired_plan.json'])
        from tools.final_wang_kaggle_gpu import native_geometry,protocol_for_job
        geometry=native_geometry(job,'4class');protocol=protocol_for_job(job,geometry)
        assert geometry['total_neurons']==4000 and geometry['geometry_sha256']==bridge['geometry']['geometry_sha256']
        assert protocol==bridge['native_protocol'] and protocol['stimulus_duration_ms']==500. and protocol['threshold_hz']==25.
        assert plan==checked(bridge['paired_plan']) and plan['repeats'][0]['seed']==2026110201
        binding=json.loads(overlay['adaptive_execution_binding.json'])
        assert binding['total_data_batches']==binding['fresh_data_batches']==72 and binding['cached_data_batches']==0
        assert binding['ref']==doc['job']['kernel_slug'] and binding['version_number']==1
        assert native.identity_extra(request,binding)['connection_weights_and_class_strengths_unchanged'] is True
        # Rebuild the entire approved code cell in RAM. No temporary notebook,
        # optional source fragments, or merely matching embedded archive suffice.
        source=inspect.getsource(deploy.notebook)
        marker='    with path.open("x", encoding="utf-8") as out:'
        assert source.count(marker)==1
        source=source[:source.index(marker)]+"    return package, source\n"
        namespace=dict(deploy.__dict__)
        exec(compile(source,__file__+':RAM_bootstrap','exec'),namespace)
        capsule=prep['source_capsule'];assert pin(capsule['path'])['sha256']==capsule['sha256']
        package,expected=namespace['notebook'](Path('RAM_ONLY_NEVER_WRITTEN.ipynb'),capsule,overlay,'4class',geometry)
        book=checked(doc['notebook']);cells=[cell['source'] for cell in book['cells'] if cell['cell_type']=='code']
        assert len(cells)==1 and ''.join(cells[0])==expected and package==doc['package_sha256']
        with zipfile.ZipFile(capsule['path']) as archive:raw=archive.read('final_wang_frozen_inputs/evidence.npz')
        with np.load(io.BytesIO(raw),allow_pickle=False) as value:
            evidence=value['input_evidence'];index=value['index'];gain=float(value['gain_hz'])
        assert evidence.shape==(720,30,4) and evidence.dtype==np.float64 and np.array_equal(index,np.arange(720))
        assert np.isfinite(evidence).all() and evidence.min()>=0
        oldwidth=np.diff(np.rint(np.linspace(500,10500,31)))
        width=np.diff(np.rint(np.linspace(500,5500,31)))
        rates=evidence*gain*(oldwidth/width)[None,:,None]
        physical=rates/1.5
        assert np.allclose(physical*1.5,rates,rtol=8*np.finfo(float).eps,atol=0)
        assert np.array_equal(physical[rates==0],np.zeros_like(physical[rates==0]))
        maximum=float(rates.max());assert maximum*.0001<1. and float(physical.max())*.0001<1.
    out=Path(reg['output']);out.mkdir()
    result=dict(schema='independent_complete_W0_sensory_variance_fixed_packet_review_v1',status='passed_local_packet_only',
        reviewed_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),registration=pin(regpath),deployment=reg['deployment'],
        complete_bootstrap_and_embedded_package_match=True,only_native_worker_source_change_is_scoped_parameter_admission=True,unchanged_stage_guard_plus_exact_pair_subclass=True,both_parameter_admission_gates_verified=True,
        all_DATA_equations_scheduler_and_readout_sources_unchanged=True,only_sensory_event_scale_parameter_changed=True,
        shared_class_weights_and_frozen_evidence_unchanged=True,parameters_by_role=dict(reference=reference,candidate=candidate),
        CPU_proposal_review=study['proposal_review'],maximum_reference_Hz=maximum,maximum_candidate_Hz=maximum/1.5,
        maximum_reference_step_probability=maximum*.0001,exact_zero_preserved=True,mean_expected_input_increment_preserved=True,
        all720stimuli_R1_per_arm_required=True,full_neurons=4000,full_DATA_paths=1440,fresh_canonical_DATA_batches=72,
        mandatory_fresh_both_GPU_fixture_cases=sorted(fixture.CASES),original_anchor_raster_and_selected_R0_raw_replay_required=True,
        legacy_private_aggregate_members_skipped_by_authenticated_bootstrap=True,new_raw_human_or_filtered_targets_uploaded=False,
        actual_GPU_access_controls_and_native_DATA_pending=True,no_new_fits=True,no_API=True,no_new_native_run=True,
        accepted=False,process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],report=pin(out/'report.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True)
    run(parser.parse_args().registration)
