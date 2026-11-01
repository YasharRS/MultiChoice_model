"""Independently verify the registered two-parameter full-Wang R1 screen.

Only raw native paths enter the bank. Other thresholds remain replay checks,
not extra simulations. Technical eligibility and human-fit acceptance differ.
"""
from __future__ import annotations
import argparse,json,os,sys,zipfile
from pathlib import Path
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_name,'1')
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.protocol import contrast
from behavioral.research.staged_intrinsic_plan import reconstruct_plan,STAGE,NATIVE_SEED,PARAMETERS
from behavioral.research.case_locked_readout import apply_policy,row_metadata
from behavioral.research.control_eligibility import preferred_response
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from decision.validation import compare_snapshots
from decision.readout import causal_rates,threshold_readout
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_connected_wang_results import verify_rasters
from tools.collect_locked_full_pilot import require,sensory_reconstruction
from tools.build_staged_intrinsic_jobs import extended_overlay,PARENT


def registered_scope(job):
    require(job.get('staged_intrinsic') is True and job.get('recurrent_fitting') is True
            and job.get('snn_training') is False and job['native_plan']['stage']==STAGE,
            'Actual staged intrinsic optimization with frozen SNN required')
    require(job['varied_intrinsic_dimensions']==list(PARAMETERS) and job['native_seed']==NATIVE_SEED,
            'Registered dimensions or seed changed')
    spec=job['design'];require(sha(spec['path'])==spec['sha256'],'Registered design changed')
    design=read(spec['path']);protocol=design['protocol']
    require(sha(protocol['path'])==protocol['sha256']==job['protocol_sha256'],'Original human protocol changed')
    require(job['source_fold_map']==read(protocol['path'])['tasks'][job['tasks'][0]]['fold_maps']['source'],
            'Original source folds changed')
    lock_path=job['deployment_lock']
    require(sha(lock_path)==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Locked model changed')
    lock=read(lock_path);view=lock['view_spec']
    require(lock['snn_case_identity']==job['snn_case_identity'] and lock['snn_case']==job['snn_case']=='trained',
            'SNN case identity changed')
    require(job['staged_baseline_setting']==view['setting'],'Frozen baseline input/circuit anchor changed')
    require(ExtendedCircuit.from_dict(view['setting']['circuit'])==ExtendedCircuit(),'Original reference circuit required')
    policy={n:view[n] for n in ('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')}
    require(policy==job['decision_readout'],'Fixed readout changed')
    parent=job['parent_full_reference'];require(sha(parent['path'])==parent['sha256'],'Full reference proof changed')
    require(read(parent['path'])['status']=='verified','Verified complete current reference required')
    return design


def verify_parameter_vectors(arrays,cfg,parameters):
    expected={'w_plus':(cfg.batch_size*cfg.n_e,parameters.w_plus*parameters.selective_recurrence_scale),
        'w_minus':(cfg.batch_size*cfg.n_e,parameters.w_minus*parameters.selective_recurrence_scale),
        'tau_nmda_ms':(cfg.batch_size*cfg.n_e,parameters.tau_nmda_ms),
        'inhibition_e':(cfg.batch_size*cfg.n_e,parameters.inhibition_scale),
        'inhibition_i':(cfg.batch_size*cfg.n_i,parameters.inhibition_scale),
        'excitatory_tau_ms':(cfg.batch_size*cfg.n_e,parameters.excitatory_tau_ms)}
    require(set(arrays)==set(expected),'Actual parameter vector fields differ')
    for name,(size,value) in expected.items():
        a=np.asarray(arrays[name])
        require(a.shape==(size,) and a.dtype==np.float64 and np.isfinite(a).all()
                and np.allclose(a,value,rtol=0,atol=1e-12),'Actual runtime parameter differs: '+name)
    return {name:dict(neurons=size,value=float(value)) for name,(size,value) in expected.items()}


def validate_coverage(rows,plan,policy):
    """Require one fixed-policy endpoint per planned nonpadding native slot."""
    expected={(b['index'],slot):(b,item) for b in plan['batches'] for slot,item in enumerate(b['items']) if item is not None}
    observed={}
    for row in rows:
        key=(row['batch'],row['slot']);require(key in expected and key not in observed,'Extra or duplicate physical native path')
        batch,item=expected[key];require(all(row[n]==v for n,v in item.items()),'Image/fold/noise/slot metadata changed')
        require(row['candidate']==batch['setting']['id'] and row['setting']==batch['setting']
                and row['phase']==batch['phase'],'Candidate/native path alignment changed')
        require(row['threshold_hz']==policy['threshold_hz'] and row['native_seed']==NATIVE_SEED
                and row['physical_native_path']['seed']==NATIVE_SEED,'Extra readout view or native seed changed')
        require(row['physical_native_path']['batch']==row['batch'] and row['physical_native_path']['slot']==row['slot']
                and row['physical_native_path']['version']==1,'Physical path identity changed')
        observed[key]=row
    require(observed.keys()==expected.keys(),'Planned nonpadding native endpoints missing')
    for point in plan['candidates']:
        data=[r for r in rows if r['candidate']==point['id'] and r['phase']=='staged_intrinsic_evaluation']
        require(len(data)==plan['coverage']['noisy_images'],'Wrong per-point stimulus count')
        pairs={(r['source_id'],r['noise_level']) for r in data}
        require(len(pairs)==len(data) and pairs=={(s,n) for s in plan['sources'] for n in (.68,.74,.8,.86,.92)},
                'Incomplete or repeated source/noise coverage')
    return dict(plan['coverage'],physical_native_paths=len(rows),readout_views_per_path=1,
                final_R10_confirmation=False,full_human_fit_acceptance_met=False)


def verify(job,saved,root,output):
    task=job['tasks'][0];k=job['n_choices'];prefix='human_outputs/';rows=[]
    summary=dict(task=task,ref=job['kernel_slug'],version=1,status='invalid',errors=[],verified_batches=0,native_trials=0)
    try:
        registered_scope(job)
        require(saved.get('version_number')==1 and saved.get('status')=='COMPLETE','Completed exact-v1 worker required')
        inv=Inventory(root/'artifact_inventory'/(job['job']+'.json'),job,saved,root)
        require(inv.value['backup_complete'],'Every published file must be backed up')
        report=inv.json(prefix+'report.json');remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
        require(report['job']==expected and remote['kernel_slug']==job['kernel_slug']
                and remote['bundle_sha256']==job['bundle_sha256'],'Submitted job/source identity differs')
        require(all(report.get(n) is False for n in ('snn_training','human_fitting','human_data_uploaded','cpu_fallback'))
                and report['recurrent_fitting'] is True,'Scientific scope differs')
        require(report['optimized_circuit_parameters']==list(PARAMETERS) and report['sensory_kind']=='prepared_evidence_capsule'
                and report['circuit_variant']=='extended_runtime_v2','Actual circuit parameter scope differs')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Scientific source ZIP changed')
        parent=read(ROOT/'dist/kaggle_parallel_vision'/PARENT/'jobs_manifest.json')
        old=next(j for j in parent['jobs'] if j['tasks']==[task]);expected_source=extended_overlay(old)['source_manifest']
        portable=output/(task+'_capsule');portable.mkdir()
        code='wang_code/'+job['bundle_sha256'][:16]+'/'
        with zipfile.ZipFile(job['bundle_path']) as z:
            source=json.loads(z.read('source_manifest.json'))
            require(source==expected_source==remote['source_manifest'],'Registered source overlay differs')
            require(set(z.namelist())==set(source['files'])|{'source_manifest.json'},'Unbound source ZIP payload')
            for group in ('retained_neuronal_sha256','retained_evidence_sha256','retained_runtime_sha256'):
                require(all(source['files'][n]==d for n,d in source[group].items()),'Protected source changed: '+group)
            for name,digest in source['files'].items():
                require(sha(inv.get(code+name))==digest,'Published code/evidence differs: '+name)
                if name.startswith('evidence_inputs/'):
                    p=(portable/Path(name).relative_to('evidence_inputs')).resolve()
                    require(p.is_relative_to(portable.resolve()),'Unsafe portable evidence path')
                    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
            cpu=json.loads(z.read('validation_evidence/tunable/report.json'))
        for name in ('decision/readout.py','behavioral/research/staged_intrinsic_plan.py',
                     'behavioral/research/case_locked_readout.py','behavioral/research/gated_sustained_readout.py',
                     'behavioral/research/sustained_readout.py','behavioral/research/gated_readout.py',
                     'behavioral/research/locked_readout.py','behavioral/research/dominance_readout.py'):
            require(sha(ROOT/name)==source['files'][name],'Local replay implementation changed: '+name)
        capsule=FrozenCaseEvidenceCapsule(portable,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        summary['sensory_reconstruction']=sensory_reconstruction(job,capsule)
        gate=inv.json(prefix+'gpu_validation/report.json')
        require(gate['passed'] and cpu['passed'] and gate['source_hashes']==cpu['source_hashes']
                and gate['batch_size']==2 and gate['full_neurons_per_replica']==2000
                and gate['runtime_parameter_replacement'] is True,'Full native CPU/CUDA gate differs')
        checks={}
        for name in ('default','mixed_ab','mixed_ba','excitation_only','membrane_only'):
            spec=cpu['cases'][str(k)]['files'][name+'.npz']
            with np.load(inv.get(code+'validation_evidence/tunable/'+spec['path']),allow_pickle=False) as a:reference={n:a[n] for n in a.files}
            with np.load(inv.get(prefix+'gpu_validation/'+name+'.npz'),allow_pickle=False) as a:actual={n:a[n] for n in a.files}
            checks[name]=compare_snapshots(reference,actual)
            require(checks[name]['passed']==gate['cases'][name]['passed'] is True,'Independent CUDA parity failed')
        summary['independent_gpu_parity']=checks
        plan=reconstruct_plan(job,capsule);require(plan==inv.json(prefix+'native_plan.json'),'Native plan changed')
        cfg=WangConfig(k,batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
        require(report['config']==cfg.to_dict() and cfg.stim_off_ms==job['stimulus_envelope_ms'],'Full-neuron configuration differs')
        result=inv.json(prefix+'result.json')
        require(result==report['result'] and result['status']=='complete'
                and len(result['batches'])==result['planned_batches']==len(plan['batches'])
                and result['evidence_capsule_sha256']==job['evidence_capsule']['manifest_sha256'],'Native coverage incomplete')
        background={};preferred={};vectors={};policy=job['decision_readout'];h=policy['threshold_hz']
        for batch in plan['batches']:
            setting=batch['setting'];name=setting['evidence_case'];case=capsule.cases[name]
            index=batch['index'];path=prefix+f'batches/batch_{index:04d}/';meta=inv.json(path+'batch.json')
            require(all(meta[n]==batch[n] for n in ('index','items','setting','phase')),'Native batch identity differs')
            parameters=ExtendedCircuit.from_dict(setting['circuit']);gain=capsule.gain_hz(name,setting['gain'])
            require(meta['circuit_parameters']==parameters.to_dict() and meta['native_seed']==NATIVE_SEED
                    and meta['model_sha256']==case['mapping_sha256']
                    and meta['evidence_capsule_sha256']==job['evidence_capsule']['manifest_sha256'],'Native model/circuit provenance differs')
            with np.load(inv.get(prefix+f'parameter_vectors/batch_{index:04d}.npz'),allow_pickle=False) as a:
                vectors[str(index)]=verify_parameter_vectors({n:a[n] for n in a.files},cfg,parameters)
            valid=[];e=np.zeros((20,30,k));kinds={'control' in item for item in batch['items'] if item is not None}
            require(len(kinds)==1,'Control and image trials mixed');control=next(iter(kinds))
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                valid.append(slot)
                if control:
                    hz=np.zeros(k) if item['control']=='background' else np.full(k,40.)
                    if item['control']=='preferred':hz[:]=40*(1-.256/(k-1));hz[item['preferred']]=40*(1+.256)
                    e[slot]=hz/gain
                else:e[slot]=capsule.evidence(name,item)
            if not control:e=contrast(e,setting['contrast'])
            boundaries=np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1
            require(meta['valid_slots']==valid and meta['padded_slots']==[i for i in range(20) if i not in valid], 'Padding changed')
            require(meta['input_window_ms']==[50,50+setting['window_ms']]
                    and np.allclose(meta['bin_boundaries_ms'],boundaries,rtol=0,atol=1e-8),'Sensory envelope changed')
            require(np.isfinite(e).all() and np.all(e>=0) and e.max()*gain*.0001<=1,'Sensory source outside valid Poisson domain')
            for file,spec in meta['artifacts'].items():inv.bound(path+file,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:
                counts=a['pool_counts'];t=a['time_ms']
                require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui' and np.all(counts<=240),'Full-neuron activity invalid')
                require(np.allclose(t,np.arange(30000)*.1,rtol=0,atol=1e-8),'Native clock changed')
                require(np.allclose(a['input_evidence'],e,rtol=1e-10,atol=1e-12)
                        and np.isclose(a['gain_hz'],gain,rtol=1e-12),'Actual sensory input changed')
                verify_rasters(a,counts,k);rates=causal_rates(counts)
            with np.load(inv.get(path+'readout.npz'),allow_pickle=False) as a:
                for diagnostic_h in THRESHOLDS:
                    diagnostic=threshold_readout(rates,t,threshold_hz=diagnostic_h,stimulus_on_ms=50)
                    for field,value in diagnostic.items():
                        require(np.allclose(a[f'h{diagnostic_h:g}_{field}'],value,equal_nan=True,rtol=1e-10,atol=1e-8),'Diagnostic readout differs')
            selected=apply_policy(rates,t,policy,window_ms=setting['window_ms'])
            with np.load(inv.get(path+'selected_readout.npz'),allow_pickle=False) as a:
                for field,value in selected.items():require(np.allclose(a[field],value,equal_nan=True,rtol=1e-10,atol=1e-8),'Fixed selected readout differs')
            if batch['phase']=='background_control':background[setting['id']]=int(np.count_nonzero(~selected['timeout']))
            if batch['phase']=='rotating_control':preferred[setting['id']]=preferred_response(batch['items'],selected['choice'],k)
            means=np.average(e,axis=1,weights=np.diff(boundaries))*gain
            for slot in valid:
                number=lambda field:float(selected[field][slot]) if np.isfinite(selected[field][slot]) else None
                rows.append(dict(task=task,candidate=setting['id'],setting=setting,threshold_hz=h,phase=batch['phase'],batch=index,slot=slot,
                    **batch['items'][slot],choice=int(selected['choice'][slot]),tie=bool(selected['tie'][slot]),timeout=bool(selected['timeout'][slot]),
                    L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,
                    gap_hz=number('confidence_rate_gap_hz'),input_mean_hz=means[slot].tolist(),native_seed=NATIVE_SEED,
                    readout_gate_fraction=policy['gate_fraction'],**row_metadata(policy),
                    physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=index,slot=slot,seed=NATIVE_SEED)))
            summary['verified_batches']+=1;summary['native_trials']+=len(valid)
        require(summary['native_trials']==result['trial_count'],'Native path count differs')
        coverage=validate_coverage(rows,plan,policy)
        ids={p['id'] for p in plan['candidates']}
        require(set(background)==set(preferred)==ids,'Control coverage incomplete')
        eligible={n:background[n]<=1 and preferred[n]['eligible'] for n in ids}
        destination=output/(task+'_endpoints.jsonl')
        with destination.open('x',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        summary.update(status='verified',endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),
            inventory_sha256=sha(inv.path),source_bundle_sha256=job['bundle_sha256'],plan_sha256=plan['plan_sha256'],
            staged_intrinsic_coverage=coverage,background_crossings=background,preferred_controls=preferred,
            technical_eligibility=eligible,actual_parameter_vectors=vectors,decision_readout=policy,
            snn_case=job['snn_case'],snn_case_identity=job['snn_case_identity'],native_seed=NATIVE_SEED,
            full_human_fit_acceptance_met=False,full_presented_stimulus_evaluation=False,final_R10_confirmation=False)
    except (ValueError,KeyError,TypeError,OSError,IndexError,StopIteration) as exc:
        summary['errors']=[type(exc).__name__+': '+str(exc)]
    return summary


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent verification attempt')
    manifest=read(jobs);deployment=read(state);require(manifest['run_id']==deployment['run_id'],'Deployment differs')
    output.mkdir(parents=True)
    cohorts={j['cohort_sha256'] for j in manifest['jobs']};require(len(cohorts)==1,'Human cohorts differ')
    result=dict(schema='staged_intrinsic_native_bank_v1',run_id=manifest['run_id'],cohort_sha256=next(iter(cohorts)),
        jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),
        replay_helpers_sha256=sha(ROOT/'tools/collect_locked_full_pilot.py'),
        jobs=[verify(j,deployment['jobs'][j['job']],state.parent,output) for j in manifest['jobs']],goal_complete=False)
    result['status']='verified' if len(result['jobs'])==2 and all(j['status']=='verified' for j in result['jobs']) else 'incomplete_or_invalid'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();result=collect(args.jobs,args.state,args.output)
    print(json.dumps(dict(status=result['status'],jobs=[{k:j.get(k) for k in ('task','status','native_trials','errors')} for j in result['jobs']])))
    raise SystemExit(0 if result['status']=='verified' else 1)
