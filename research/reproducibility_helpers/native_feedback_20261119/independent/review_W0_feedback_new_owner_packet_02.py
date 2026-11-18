"""Independently inspect a concrete fresh W0 feedback packet before submission."""
import argparse
from datetime import datetime,timezone
import hashlib,io,json,os
from pathlib import Path
import sys,time,zipfile
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
sys.dont_write_bytecode=True
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R))
import numpy as np
from tools import review_wang_accuracy_dt_native as audit
from tools import w0_native_feedback_contract as native
from tools import intrinsic_filtered_wang_gpu as previous

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])

def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for receipt in reg['pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
    cpu,wall=time.process_time(),time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        doc=checked(reg['deployment']);study=checked(reg['study'])
        assert doc['status']=='prepared_local' and doc['parents']==[] and 'submission' not in doc
        assert doc['job']['account']==doc['job']['profile']=='mehrdaddolatabadi' and doc['job']['expected_version_number']==1
        metadata=read(Path(reg['deployment']['path']).with_name('kernel-metadata.json'))
        assert metadata['is_private'] is True and metadata['enable_gpu'] is True and metadata['enable_tpu'] is False
        assert metadata['machine_shape']=='NvidiaTeslaT4' and metadata['kernel_sources']==[]
        overlay=audit.verified_uploaded_overlay(doc)
        previous_doc=checked(reg['old_unsubmitted_deployment'])
        previous_overlay=audit.verified_uploaded_overlay(previous_doc)
        assert set(previous_overlay)==set(overlay)
        for name in overlay:
            if name!='adaptive_execution_binding.json':assert overlay[name]==previous_overlay[name],name
        old_binding=json.loads(previous_overlay['adaptive_execution_binding.json'])
        new_binding=json.loads(overlay['adaptive_execution_binding.json'])
        assert {k:v for k,v in old_binding.items() if k!='ref'}=={k:v for k,v in new_binding.items() if k!='ref'}
        request=json.loads(overlay['accuracy_dt_native_request.json'])
        assert request==doc['request']==checked(study['request'])['native_request']
        proposal=checked(study['proposal_review']);assert proposal['status']=='passed'
        assert study['proposal_review']['sha256']==native.PROPOSAL_REVIEW_SHA256
        bridge=checked(study['bridge_lock']);reference,candidate=native.parameter_pair()
        native.validate_trials(request,reference,bridge['selected_class_gain_spec'],bridge['mode'])
        for name in ('intrinsic_filtered_wang_native.py','intrinsic_filtered_wang_hosted_entry.py',
                     'w0_native_feedback_contract.py','w0_native_feedback_hosted_entry.py'):
            assert overlay['tools/'+name]==(R/'tools'/name).read_bytes()
        # Circuit, kinetics, old anchors, device scheduling and raw collector
        # remain the same reviewed implementation; no new neural code path.
        preparation=read(Path(reg['deployment']['path']).with_name('local_preparation.json'))
        old_preparation=checked(reg['prior_actual_preparation'])
        assert preparation['physics_source_sha256']==old_preparation['physics_source_sha256']
        assert set(preparation['physics_source_sha256'])==set(previous.adaptive.PHYSICS)
        for name,sha in preparation['physics_source_sha256'].items():
            raw=overlay[name]
            if name=='tools/final_wang_kaggle_gpu.py':raw=raw.replace(previous.adaptive.TELEMETRY.encode(),b'')
            assert hashlib.sha256(raw).hexdigest()==sha,name
        for name,payload in overlay.items():
            if name.endswith('.py'):compile(payload,name,'exec')
        forbidden=[n for n in overlay if any(x in n.lower() for x in ('target.json','human.csv','kaggle.json','credentials'))]
        assert not forbidden,forbidden
        job=json.loads(overlay['base_job.json']);plan=json.loads(overlay['paired_plan.json'])
        from tools.final_wang_kaggle_gpu import native_geometry,protocol_for_job
        geometry=native_geometry(job,'4class');protocol=protocol_for_job(job,geometry)
        assert geometry['total_neurons']==4000 and geometry['geometry_sha256']==bridge['geometry']['geometry_sha256']
        assert protocol==bridge['native_protocol'] and protocol['stimulus_duration_ms']==500. and protocol['threshold_hz']==25.
        assert hashlib.sha256(overlay['paired_plan.json']).hexdigest()==request['paired_plan_sha256']
        assert plan==checked(bridge['paired_plan']) and plan['repeats'][0]['seed']==2026110201
        binding=json.loads(overlay['adaptive_execution_binding.json'])
        assert binding['total_data_batches']==72 and binding['fresh_data_batches']==72 and binding['cached_data_batches']==0
        assert binding['ref']==doc['job']['kernel_slug'] and binding['version_number']==1
        identity=native.identity_extra(request,binding)
        assert identity['effective_input_gains_are_human_native_feedback'] is True
        prep=read(Path(reg['deployment']['path']).with_name('local_preparation.json'))
        capsule=prep['source_capsule'];assert pin(capsule['path'])['sha256']==capsule['sha256']
        with zipfile.ZipFile(capsule['path']) as archive:
            payload=archive.read('final_wang_frozen_inputs/evidence.npz')
        with np.load(io.BytesIO(payload),allow_pickle=False) as evidence:
            original=evidence['input_evidence'];index=evidence['index'];gain=float(evidence['gain_hz'])
        assert original.shape==(720,30,4) and original.dtype==np.float64
        assert np.array_equal(index,np.arange(720)) and np.isfinite(original).all() and original.min()>=0
        u=np.array(proposal['class_log_gains']);expected=original*np.exp(u)
        actual=original*np.array(native.candidate_spec()['multipliers'])
        assert np.array_equal(expected,actual) and np.array_equal(actual[...,[0,2]],original[...,[0,2]])
        assert np.array_equal(np.zeros_like(original)*np.exp(u),np.zeros_like(original))
        widths0=np.diff(np.rint(np.linspace(500,10500,31)));widths1=np.diff(np.rint(np.linspace(500,5500,31)))
        maximum=float(np.max(actual*gain*(widths0/widths1)[None,:,None]))
        assert maximum*.0001<1. and abs(float(u.sum()))<1e-14
        result=dict(schema='independent_concrete_W0_feedback_packet_review_v1',status='passed_local_packet_only',
            created_at=datetime.now(timezone.utc).isoformat(),registration=pin(regpath),deployment=reg['deployment'],
            proposal_review=study['proposal_review'],new_scientific_scope_explicit=True,
            effective_input_gains_are_human_native_feedback=True,frozen_visual_parent_not_relabelled=True,
            full_images_per_arm=720,fresh_DATA_batches=72,new_native_paths=1440,actual_repeats=1,
            geometry=geometry,native_protocol=protocol,reference_parameters=reference,candidate_parameters=candidate,
            candidate_class_log_gains=native.candidate_spec()['class_log_gains'],
            maximum_scheduled_rate_Hz=maximum,maximum_dt_times_Hz=maximum*.0001,
            all_numerical_worker_source_hashes_unchanged=True,
            fresh_GPU_fixture_replay_and_native_DATA_still_pending=True,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        out=Path(reg['output']);out.mkdir(exist_ok=False)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),status=result['status'],CPU_seconds=result['process_CPU_seconds'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    main(p.parse_args().registration)
