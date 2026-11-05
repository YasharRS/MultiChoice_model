"""Independent full-physics, input, raw-spike and selected-readout image review."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from pathlib import Path
import json
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.incumbent_repeat_compare_input import batch_input,metadata_capsule,compare_fixed_parent
from behavioral.research.incumbent_repeat_compare_plan import load_capsule,reconstruct_plan,DATA_PHASE,PARENT_PHASE,CURRENT_PHASE,VARIANCE_ANCHOR_PHASE
from behavioral.research.incumbent_repeat_compare_validation import verify_parallel,verify_old_anchor,validate_rows
from behavioral.research.case_locked_readout import apply_policy,row_metadata
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates,threshold_readout
from decision.config import WangConfig
from tools.collect_connected_wang_results import verify_rasters
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from behavioral.research.goal32_native_objective import bound
from tools.review_incumbent_repeat_compare_nominal import verify_prior_nominal
from tools.protected_kinetic_api import bind,read,sha
from tools.review_synaptic_precision_readback import verify_receipt
from behavioral.research.incumbent_repeat_compare_contract import SOURCE_CONTRACT as NATIVE_SOURCES


def require(value,message):
    if not value:raise ValueError(message)


def resolve_design(manifest,design_path=None):
    """Every finite batch owns an immutable registration, never a global grid."""
    spec=manifest.get('native_measurement_design')
    if design_path is None:
        if not isinstance(spec,dict) or set(spec)!= {'path','sha256'}:
            raise ValueError('Explicit immutable native batch design required')
        design_path=spec['path']
    design_path=Path(design_path).resolve()
    if spec is not None and bind(design_path)!=spec:
        raise ValueError('Native measurement registration binding changed')
    return design_path,read(design_path)


def collect(jobs,state,output,design_path=None):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent image review')
    cpu,tick=time.process_time(),time.monotonic();manifest=read(jobs);deployment=read(state)
    design_path,design=resolve_design(manifest,design_path)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])>=1,'Complete registered six-intrinsic measurement batch required')
    require(set(design['jobs'])=={j['job'] for j in manifest['jobs']},'Only the registered distinct parameter-point jobs may enter collection')
    require(len(manifest['jobs'])==2 and {j['incumbent_repeat_compare_design']['static_design']['repeat'] for j in manifest['jobs']}=={1,2},'Exactly two registered paired repeat jobs required')
    registration=bound(design['registration']);nominal=verify_prior_nominal(registration)
    output.mkdir(parents=True);results=[];entries=[]
    nominal_path=output/'prior_a1p5_nominal_controls.json';write_json(nominal_path,nominal);nominal_binding=bind(nominal_path)
    for job in manifest['jobs']:
        saved=deployment['jobs'][job['job']];task=job['tasks'][0];k=job['n_choices']
        require(saved['status']=='COMPLETE' and saved['version_number']==1 and saved['ref']==job['kernel_slug'],'Exact complete privatev1 required')
        require(job['incumbent_repeat_compare_design']==design['jobs'][job['job']],'Prospective source/arm ownership differs')
        inv=WindowsArtifactInventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
        require(inv.value['backup_complete'] and not inv.unavailable,'Back up every published artifact first')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Canonical source capsule changed')
        with zipfile.ZipFile(job['bundle_path']) as source:
            code='wang_code/'+job['bundle_sha256'][:16]+'/'
            sm=json.loads(source.read('source_manifest.json'))
            require(inv.json(code+'source_manifest.json')==sm,'Published source manifest differs')
            for name,digest in sm['files'].items():
                if name.startswith('wheelhouse/'):
                    with source.open(name) as stream:
                        import hashlib
                        require(hashlib.file_digest(stream,'sha256').hexdigest()==digest,'Original dependency wheel changed')
                else:require(sha(inv.get(code+name))==digest,'Published code/feature/fixture changed: '+name)
        report=inv.json('human_outputs/report.json')
        require(report['status']=='complete' and report['job']=={n:v for n,v in job.items() if n!='notebook_sha256'},'Published completed job differs')
        cfg=WangConfig(k,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
        require(report['config']==cfg.to_dict(),'Actual full2000-neuron configuration differs')
        caproot=Path(job['evidence_origin_manifest']).parent
        local_roots={job['evidence_capsule']['relative_directory'].rstrip('/')+'/':caproot}
        parent_directory=read(caproot/'manifest.json')['parent']['directory']
        local_roots[parent_directory+'/']=caproot.parent/parent_directory
        if task=='3class':
            base_directory=read(caproot.parent/parent_directory/'manifest.json')['reference_directory']
            local_roots[base_directory+'/']=caproot.parent/base_directory
        for prefix,local_root in local_roots.items():
            for name,digest in sm['files'].items():
                if name.startswith(prefix):require(sha(local_root/name[len(prefix):])==digest,'Local frozen cache differs')
        for name in sm['files']:
            if name.startswith(('evidence_inputs/','human_evidence/','coupling_evidence/','class_shared_evidence/')):
                require(any(name.startswith(prefix) for prefix in local_roots),'Undeclared frozen evidence source included')
        capsule=load_capsule(caproot,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        plan=reconstruct_plan(job,capsule)
        require(plan['candidates'][1]==nominal['candidate'] and job['decision_readout']==nominal['decision_readout'],'Reused a1.5 controls differ from executed condition/readout')
        require(plan==inv.json('human_outputs/native_plan.json'),'Executed native plan differs')
        directory=code+job['synaptic_CPU_reference']['relative_directory']+'/'
        original=inv.json(directory+'report.json');index=inv.json(directory+'index.json')
        require(sha(inv.get(directory+'report.json'))==job['synaptic_CPU_reference']['manifest_sha256']==index['original_report']['sha256']
            and sha(inv.get(directory+'index.json'))==job['CPU_portable_index_sha256']
            and original['source_hashes']==index['source_hashes'],'Original CPU report or portable index changed')
        taskref=index['tasks'][str(k)];files={'fixture.npz':dict(path=taskref['fixture']['relative_path'],sha256=taskref['fixture']['sha256'])}
        for name,case in taskref['cases'].items():files[name+'.npz']=dict(path=case['snapshot']['relative_path'],sha256=case['snapshot']['sha256'])
        reference=dict(source_hashes=index['source_hashes'],parameter_cases={n:c['parameters'] for n,c in taskref['cases'].items()},cases={str(k):dict(files=files)})
        require(all(any(p==candidate['circuit'] for parameters in reference['parameter_cases'].values() for p in parameters) for candidate in plan['candidates']),'Each fixed a1/a1.5 physical circuit needs an exact CPU fixture case')
        parallel=verify_parallel(inv,job,plan,cfg,reference,code)
        old_anchor=verify_old_anchor(inv,job,code)
        for gpu in (0,1):
            worker=inv.json(f'human_outputs/parallel_workers/gpu{gpu}/result.json')
            gate=inv.json('human_outputs/'+worker['gate_path']+'/report.json')
            require(gate['schema']=='protected_kinetic_full_neuron_gpu_v30'
                and gate['CPU_reference_sha256']==job['synaptic_CPU_reference']['manifest_sha256'],
                'All registered full-neuron recurrence CPU/CUDA cases required per device')
            ref_prefix=code+job['synaptic_CPU_reference']['relative_directory']+'/'
            fixture_spec=reference['cases'][str(k)]['files']['fixture.npz']
            with np.load(inv.get(ref_prefix+fixture_spec['path']),allow_pickle=False) as archive:fixture_rates=archive['rates'].copy()
            for name,parameters in reference['parameter_cases'].items():
                verify_receipt(inv,'human_outputs/'+worker['gate_path']+'/'+name+'_arguments.json',parameters,fixture_rates)
        rows=[];controls={};parent_proof=None;current_proof=None;variance_proof=None
        for batch in plan['batches']:
            path=f"human_outputs/batches/batch_{batch['index']:04d}/"
            meta=inv.json(path+'batch.json')
            require(all(meta[n]==batch[n] for n in ('index','items','setting','phase')),'Saved image/slot/parameter plan differs')
            e,gain,slots,physical,schedule,audit=batch_input(capsule,batch,cfg)
            require(meta['circuit_parameters']==physical.to_dict() and meta['valid_slots']==slots
                and meta['native_seed']==cfg.seed and meta['decision_readout_policy']==job['decision_readout'],
                'Actual parameters/slots/seed/readout differ')
            require(inv.json(path+'human_bridge.json')==audit,'Frozen input/training provenance differs')
            require(meta['model_sha256']==metadata_capsule(capsule,batch).cases[batch['setting']['evidence_case']]['mapping_sha256'],'Actual selected output head changed')
            receipt=meta['runtime_argument_receipt'];receipt_path='human_outputs/'+receipt['relative_path']
            require(sha(inv.get(receipt_path))==receipt['sha256'],'Actual parameter receipt changed')
            verify_receipt(inv,receipt_path,[physical.to_dict()]*20,schedule)
            for name,spec in meta['artifacts'].items():inv.bound(path+name,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as saved_raw:
                raw={n:saved_raw[n] for n in saved_raw.files}
                counts,clock=raw['pool_counts'],raw['time_ms']
                require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui'
                    and np.all(counts<=240) and np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8),'Physical counts/clock differs')
                verify_rasters(raw,counts,k)
                require(np.array_equal(raw['input_evidence'],e) and float(raw['gain_hz'])==gain,'Actual frozen sensory evidence/rates differ')
                if batch['phase']==PARENT_PHASE:
                    ps=job['parent_anchor']
                    require(ps==plan['parent']['anchor'] and sha(inv.get(code+ps['relative_path']))==ps['sha256'],
                        'Fixed parent fixture ownership differs')
                    with np.load(inv.get(code+ps['relative_path']),allow_pickle=False) as z:
                        fixed={n:z[n] for n in z.files}
                    check=compare_fixed_parent(fixed,raw,e,gain)
                    parent_proof=dict(status='verified',anchor_sha256=ps['sha256'],checks=check,
                        source_ref=ps['ref'],source_version=1,source_batch=ps['batch'],
                        technical_anchor_not_a_scored_new_trial=True)
                    require(inv.json(path+'fixed_parent_verification.json')==parent_proof,
                        'Worker fixed-parent raw input/count/raster proof differs')
                if batch['phase']==CURRENT_PHASE:
                    ps=job['repeat_input_anchor']
                    require(sha(inv.get(code+ps['relative_path']))==ps['sha256'],'Current anchor bytes changed')
                    with np.load(inv.get(code+ps['relative_path']),allow_pickle=False) as z: fixed={n:z[n] for n in z.files}
                    current_proof=dict(status='verified',anchor_sha256=ps['sha256'],checks=compare_fixed_parent(fixed,raw,e,gain),source_ref=ps['ref'],source_version=1,source_batch=ps['batch'],technical_anchor_not_a_scored_new_trial=True)
                    require(inv.json(path+'current_input_verification.json')==current_proof,'Current input native replay differs')
                if batch['phase']==VARIANCE_ANCHOR_PHASE:
                    ps=job['repeat_compare_variance_anchor']
                    require(sha(inv.get(code+ps['relative_path']))==ps['sha256'],'Measured a1.5 R0 anchor bytes changed')
                    with np.load(inv.get(code+ps['relative_path']),allow_pickle=False) as z: fixed={n:z[n] for n in z.files}
                    variance_proof=dict(status='verified',anchor_sha256=ps['sha256'],checks=compare_fixed_parent(fixed,raw,e,gain),source_ref=ps['ref'],source_version=1,source_batch=ps['batch'],technical_anchor_not_a_scored_new_trial=True,precision_condition=1.5)
                    require(inv.json(path+'variance_R0_verification.json')==variance_proof,'Measured a1.5 R0 input/count/raster replay differs')
                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
            decoded=apply_policy(rates,clock,job['decision_readout'],window_ms=1000.)
            with np.load(inv.get(path+'selected_readout.npz'),allow_pickle=False) as a:
                require(set(a.files)==set(decoded) and all(np.allclose(a[n],v,rtol=1e-10,atol=1e-8,equal_nan=True) for n,v in decoded.items()),'Locked causal/dwell/gate readout differs')
            with np.load(inv.get(path+'readout.npz'),allow_pickle=False) as a:
                from behavioral.pilot.common import THRESHOLDS
                for threshold in THRESHOLDS:
                    r=threshold_readout(rates,clock,threshold_hz=threshold,stimulus_on_ms=50)
                    require(all(np.allclose(a[f'h{threshold:g}_{n}'],v,rtol=1e-10,atol=1e-8,equal_nan=True) for n,v in r.items()),'Diagnostic threshold replay differs')
            if batch['setting']['id']==plan['candidates'][0]['id']:
                if batch['phase']=='background_control':controls['background_crossings']=int(np.count_nonzero(~decoded['timeout']))
                if batch['phase']=='rotating_control':controls['preferred']=preferred_response(batch['items'],decoded['choice'],k)
            for slot in slots:
                item=batch['items'][slot];number=lambda n:float(decoded[n][slot]) if np.isfinite(decoded[n][slot]) else None
                rows.append(dict(task=task,candidate=batch['setting']['id'],setting=batch['setting'],threshold_hz=job['decision_readout']['threshold_hz'],
                    phase=batch['phase'],batch=batch['index'],slot=slot,**item,choice=int(decoded['choice'][slot]),tie=bool(decoded['tie'][slot]),timeout=bool(decoded['timeout'][slot]),
                    L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000.,gap_hz=number('confidence_rate_gap_hz'),
                    input_mean_hz=np.mean(schedule[500:10500,slot,:],axis=0).tolist(),native_seed=cfg.seed,readout_gate_fraction=job['decision_readout']['gate_fraction'],**row_metadata(job['decision_readout']),
                    physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=batch['index'],slot=slot,seed=cfg.seed)))
        paths=validate_rows(rows,plan,job['decision_readout'])
        require(parent_proof is not None and current_proof is not None and variance_proof is not None,
            'Original fixed-parent/currenta1/currenta1.5 native replays are all required')
        for condition,point in zip(('a1','a1p5'),plan['candidates']):
            selected=[r for r in rows if r['phase']==DATA_PHASE and r['candidate']==point['id']]
            require(len(selected)==720 and {r['index'] for r in selected}==set(range(720)),
                'Every locked condition needs all720 actual additional paths')
            path=output/(job['job']+'_'+condition+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in selected:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            if condition=='a1':
                background=controls['background_crossings'];preferred=controls['preferred']
                provenance=dict(scope='current_job_replay_of_same_nominal_streams',job=job['job'],
                    actual_control_executions=40,new_independent_controls=0)
            else:
                background=nominal['background_crossings'];preferred=nominal['preferred_control']
                provenance=dict(scope='reused_verified_prior_a1p5_R0_nominal_controls',proof=nominal_binding,
                    reused_control_paths=40,new_independent_controls=0,new_native_paths=0)
            eligible=background<=1 and preferred['eligible']
            results.append(dict(task=task,context='source_0',job=job['job'],condition=condition,candidate=point,
                actual_model_identity=point['id'],endpoint_path=str(path),endpoint_sha256=sha(path),
                native_paths=720,image_indices=list(range(720)),native_repeats_per_image_per_condition=1,
                registered_additional_repeat=plan['additional_repeat'],native_conditions_in_job=2,
                readout_eligible=eligible,background_crossings=background,preferred_control=preferred,
                nominal_control_provenance=provenance,human_supervised_connector=True,
                sensory_event_scale=point['circuit']['sensory_event_scale'],connector_weights_changed=False,
                intrinsic_parameters_changed=False,full_presented_stimulus_coverage=True,final_R10_confirmation=False))
        entries.append(dict(job=job['job'],fixed_parent_anchor=parent_proof,current_input_anchor=current_proof,
            variance_input_anchor=variance_proof,status='verified',inventory=bind(inv.path),parallel=parallel,
            old_anchor=old_anchor,published_files=len(inv.files),native_data_paths=paths['native_data_paths']))
    expected=sum(j['native_plan']['coverage']['native_data_paths'] for j in manifest['jobs'])
    require(sum(c['native_paths'] for c in results)==expected,'Incomplete actual paired image coverage')
    result=dict(schema='verified_incumbent_paired_precision_additional_repeat_bank_v34',status='verified',jobs_manifest=bind(jobs),terminal_state=bind(state),design=bind(design_path),jobs=entries,candidates=results,
        collector_source_sha256={name:sha(ROOT/name) for name in NATIVE_SOURCES},
        native_data_paths=expected,prior_a1p5_nominal_controls=nominal_binding,new_independent_reused_controls=0,new_human_fits=0,no_best_promotion=True,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'comparison.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--design',type=Path)
    args=parser.parse_args();result=collect(args.jobs,args.state,args.output,args.design)
    print(json.dumps(dict(status=result['status'],native_data_paths=result['native_data_paths'])))
