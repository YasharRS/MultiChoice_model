"""Independently verify the16-point full-Wang technical-control grid.

No noisy image paths or human fits are allowed. The complete native source,
parent lineage, full-neuron CPU/CUDA fixtures and every saved spike/readout
batch must verify before a control endpoint is published as valid.
"""
from __future__ import annotations
import argparse,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.research.case_intrinsic_control_grid import STAGE,candidates,make_plan
from behavioral.research.control_eligibility import preferred_response
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from decision.extended_validation import source_hashes
from decision.validation import compare_snapshots
from decision.readout import causal_rates,threshold_readout
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_connected_wang_results import verify_rasters

PLAN_MODULE='behavioral/research/case_intrinsic_control_grid.py'
GPU_CASES=('default','mixed_ab','mixed_ba','excitation_only','membrane_only')


def require(condition,message):
    if not condition:raise ValueError(message)


def controls_scope(job):
    task=job['tasks'][0];plan=job['native_plan'];k=int(task[0])
    require(task in ('3class','4class') and job['tasks']==[task] and job['n_choices']==k,'Wrong explicit control task')
    require(job.get('case_intrinsic_controls') is True and job.get('stage')=='research_case_intrinsic_controls'
            and job.get('frozen_case_comparison') is False and job.get('kernel_comparison') is False,'Only the new technical-control scope is allowed')
    require(job.get('recurrent_fitting') is True and job['varied_intrinsic_dimensions']==['w_plus','inhibition_scale']
            and job['varied_sensory_dimensions']==[],'Unregistered intrinsic/sensory search dimensions')
    require(all(job.get(f) is False for f in ('snn_training','human_data_uploaded','human_fitting')),'Human fitting or SNN learning cannot enter a control-only job')
    require(plan['stage']==STAGE and plan['task']==task and plan['seed']==1729 and plan['batch_size']==20,'Wrong actual control stage/seed/replicas')
    require(plan['candidates']==candidates('causal-kernel') and len(plan['batches'])==32,'Exactly16registered settings and32batches required')
    require(plan['sources']==[] and plan['sources_per_class']==0 and plan['coverage']['image_trials']==0
            and plan['coverage']['native_control_paths']==640,'Image paths or legacy12-point coverage are forbidden')
    require(job['new_unique_intrinsic_parameter_points']==14 and job['total_current_case_intrinsic_points']==17,
            'Rechecked versus new intrinsic-point accounting changed')
    require(all(len(b['items'])==20 and all(item is not None and 'control' in item and item['label']==-1
        and item['noise_level']==0 and 'split' not in item and 'index' not in item for item in b['items']) for b in plan['batches']),
        'Every executed item must be a real, label-independent control')
    return dict(scope='case_intrinsic_feasibility',candidates=16,batches=32,native_control_paths=640,image_trials=0,
        actual_varied_intrinsic_dimensions=['w_plus','inhibition_scale'],sensory_mean_hz=40.,human_fitting_allowed=False)


def retained_source_check(parent_files,new_files,retained):
    require(retained==parent_files,'The complete parent source inventory changed')
    require(set(new_files)==set(parent_files)|{PLAN_MODULE},'Only the new control-plan module may be added')
    require(all(new_files[n]==digest for n,digest in parent_files.items()),'A parent neuronal/runtime/evidence byte changed')


def control_evidence(items,k,gain):
    require(k in (3,4) and np.isfinite(gain) and gain>0 and len(items)==20,'Twenty control slots and a positive physical gain required')
    evidence=np.zeros((20,30,k))
    for slot,item in enumerate(items):
        require(item is not None and item.get('control') in ('background','equal','preferred') and item.get('label')==-1
                and item.get('noise_level')==0 and 'split' not in item and 'index' not in item,'An image row cannot masquerade as a control')
        if item['control']=='background':rates=np.zeros(k)
        elif item['control']=='equal':rates=np.full(k,40.)
        else:
            target=item['preferred'];require(isinstance(target,int) and 0<=target<k,'Invalid preferred control population')
            rates=np.full(k,40*(1-.256/(k-1)));rates[target]=40*(1+.256)
        evidence[slot]=rates/gain
    require(evidence.max()*gain*.0001<=1,'Actual control source probability is outside its valid domain')
    return evidence


def parent_lineage(job,source):
    parent=Path(job['native_parent_bundle_path']);jobs=Path(job['native_parent_jobs_manifest']);proof=Path(job['native_parent_proof'])
    require(sha(parent)==job['native_parent_bundle_sha256'] and sha(jobs)==job['native_parent_jobs_manifest_sha256']
            and sha(proof)==job['native_parent_proof_sha256'],'Native parent provenance changed')
    manifest=read(jobs);review=read(proof)
    require(review['status']=='verified' and review['jobs_manifest_sha256']==sha(jobs),'Independently verified native parent required')
    base=next(j for j in manifest['jobs'] if j['kernel_slug']==job['native_parent_ref'])
    reviewed=next(r for r in review['jobs'] if r['ref']==base['kernel_slug'])
    require(reviewed['status']=='verified' and reviewed['version']==1 and reviewed.get('errors')==[]
        and reviewed['source_bundle_sha256']==job['native_parent_bundle_sha256'],'Parent native verification differs')
    require(base['bundle_sha256']==job['native_parent_bundle_sha256'] and base['tasks']==job['tasks']
        and base['expected_checkpoint_sha256']==job['expected_checkpoint_sha256'] and base['evidence_capsule']==job['evidence_capsule']
        and base['snn_case_identity']==job['snn_case_identity'],'Control capsule/task/checkpoint differs from its preserved parent')
    with zipfile.ZipFile(parent) as z:
        original=json.loads(z.read('source_manifest.json'))
        require(set(z.namelist())==set(original['files'])|{'source_manifest.json'},'Uninventoried parent archive bytes')
        import hashlib
        require(all(hashlib.sha256(z.read(n)).hexdigest()==d for n,d in original['files'].items()),'Parent ZIP payload differs from its manifest')
    retained_source_check(original['files'],source['files'],source['control_retained_files_sha256'])
    return dict(parent_ref=base['kernel_slug'],parent_bundle_sha256=sha(parent),parent_proof_sha256=sha(proof),
        entire_parent_source_preserved=True,preserved_parent_files=len(original['files']))


def budget_scope(job):
    binding=job['phase_budget_authorization'];path=Path(binding['path']);record=read(path)
    require(sha(path)==binding['sha256'] and record==binding['record'] and record['user_approved'] is True,'Budget authorization changed')
    require(record['phase']==job['round_id'] and record['related_budget_rounds']==job['budget_related_rounds'],
            'Budget authorization belongs to another retained phase')
    require(record['account_cap_seconds']==job['round_account_budget_seconds']==18000 and job['account'] in record['accounts']
        and 0<job['wall_seconds']<=record['per_notebook_cap_seconds']==3600
        and job['prior_gpu_wall_seconds']+job['wall_seconds']<=18000
        and record['reserved_save_seconds']==job['reserved_save_seconds']==300,'Authorized retained account/notebook budget exceeded')


def verify(job,saved,root,output):
    task=job['tasks'][0];k=job['n_choices'];prefix='human_outputs/';rows=[]
    summary=dict(task=task,ref=job['kernel_slug'],version=1,status='invalid',errors=[],verified_batches=0,native_trials=0,
        image_trials=0,human_fitting_allowed=False,full_human_fit_acceptance_met=False)
    try:
        summary['scope']=controls_scope(job);budget_scope(job)
        require(saved.get('version_number')==1 and saved.get('status')=='COMPLETE','Completed exact version1 required')
        inv=Inventory(root/'artifact_inventory'/(job['job']+'.json'),job,saved,root)
        require(inv.value['backup_complete'],'Every available native artifact must be backed up first')
        report=inv.json(prefix+'report.json');remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
        require(report['job']==expected and remote['kernel_slug']==job['kernel_slug'] and remote['bundle_sha256']==job['bundle_sha256'],'Published job/source identity differs')
        require(all(report.get(f) is False for f in ('snn_training','human_fitting','human_data_uploaded','cpu_fallback'))
            and report['recurrent_fitting'] is True and report['sensory_kind']=='prepared_evidence_capsule'
            and report['circuit_variant']=='extended_runtime_v2','Wrong executed scientific scope')
        require(report['optimized_circuit_parameters']==['w_plus','inhibition_scale','tau_nmda_ms','background_scale','selective_recurrence_scale','excitatory_tau_ms'],
            'Native available-parameter interface changed')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'New native source ZIP changed')
        portable=output/(job['job']+'_capsule');portable.mkdir()
        with zipfile.ZipFile(job['bundle_path']) as archive:
            source=json.loads(archive.read('source_manifest.json'));code='wang_code/'+job['bundle_sha256'][:16]+'/'
            require(remote['source_manifest']==source,'Published source manifest differs')
            require(set(archive.namelist())==set(source['files'])|{'source_manifest.json'},'Uninventoried new source bytes')
            summary['parent_lineage']=parent_lineage(job,source)
            for name in (PLAN_MODULE,'bridge/frozen_case_capsule.py','decision/readout.py','decision/validation.py'):
                require(source['files'][name]==sha(ROOT/name),'Local interpretation source changed: '+name)
            for name,digest in source['files'].items():
                require(sha(inv.get(code+name))==digest,'Published source payload differs: '+name)
                if name.startswith('evidence_inputs/'):
                    dest=(portable/Path(name).relative_to('evidence_inputs')).resolve()
                    require(dest.is_relative_to(portable.resolve()),'Unsafe capsule path');dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(archive.read(name))
            cpu=json.loads(archive.read('validation_evidence/tunable/report.json'))
        capsule=FrozenCaseEvidenceCapsule(portable,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        require(capsule.manifest['identity']==job['snn_case_identity'],'Frozen capsule activation/checkpoint identity differs')
        summary['capsule_identity']=capsule.manifest['identity']
        gate=inv.json(prefix+'gpu_validation/report.json')
        require(gate['passed'] and cpu['passed'] and gate['source_hashes']==cpu['source_hashes']==source_hashes()
            and gate['batch_size']==2 and gate['full_neurons_per_replica']==2000 and gate['runtime_parameter_replacement'] is True,'Full-neuron CPU/CUDA runtime-parameter validation failed')
        checks={}
        for name in GPU_CASES:
            spec=cpu['cases'][str(k)]['files'][name+'.npz']
            with np.load(inv.get(code+'validation_evidence/tunable/'+spec['path']),allow_pickle=False) as a:reference={n:a[n] for n in a.files}
            with np.load(inv.get(prefix+'gpu_validation/'+name+'.npz'),allow_pickle=False) as a:actual={n:a[n] for n in a.files}
            checks[name]=compare_snapshots(reference,actual)
            require(checks[name]['passed']==gate['cases'][name]['passed'] is True,'Independent CUDA state/raster/delay verification failed')
        summary['independent_gpu_parity']=checks
        plan=make_plan(capsule,task)
        require(plan==job['native_plan']==inv.json(prefix+'native_plan.json'),'Registered control circuit/slot plan differs')
        cfg=WangConfig(k,batch_size=20,seed=1729,stim_on_ms=50,stim_off_ms=1050)
        require(report['config']==cfg.to_dict() and job['stimulus_envelope_ms']==1050,'Full2000x20native configuration/envelope differs')
        result=inv.json(prefix+'result.json')
        require(report['result']==result and result['status']=='complete' and len(result['batches'])==result['planned_batches']==32
            and result['trial_count']==640 and result['evidence_capsule_sha256']==job['evidence_capsule']['manifest_sha256'],'Complete640control-path coverage required')
        background={};preferred={}
        for batch in plan['batches']:
            setting=batch['setting'];name=setting['evidence_case'];gain=capsule.gain_hz(name,setting['gain']);index=batch['index']
            path=prefix+f'batches/batch_{index:04d}/';meta=inv.json(path+'batch.json');parameters=ExtendedCircuit.from_dict(setting['circuit'])
            require(all(meta[f]==batch[f] for f in ('index','items','setting','phase')),'Actual batch/slot plan differs')
            require(meta['circuit_parameters']==parameters.to_dict() and meta['native_seed']==1729
                and meta['model_sha256']==capsule.cases[name]['mapping_sha256'] and meta['evidence_capsule_sha256']==job['evidence_capsule']['manifest_sha256'],'Runtime circuit/capsule parameters differ')
            evidence=control_evidence(batch['items'],k,gain)
            require(meta['valid_slots']==list(range(20)) and meta['padded_slots']==[],'Controls may not be padded or omitted')
            boundaries=np.rint(np.linspace(50,1050,31)/.1)*.1
            require(np.allclose(meta['bin_boundaries_ms'],boundaries,rtol=0,atol=1e-8) and meta['input_window_ms']==[50,1050],'Control bin/window boundaries differ')
            require(set(meta['artifacts'])=={'activity.npz','readout.npz'},'Native batch artifact set changed')
            for file,spec in meta['artifacts'].items():inv.bound(path+file,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:
                counts=a['pool_counts'];clock=a['time_ms']
                require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui' and np.all(counts>=0) and np.all(counts<=240),'Full-neuron population counts invalid')
                require(clock.shape==(30000,) and np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8),'Actual0.1msnative clock differs')
                require(a['input_evidence'].shape==evidence.shape and a['gain_hz'].shape==()
                    and np.allclose(a['input_evidence'],evidence,rtol=1e-10,atol=1e-12) and np.isclose(a['gain_hz'],gain,rtol=1e-12),'Actual known-Hzcontrol input differs')
                verify_rasters(a,counts,k);rates=causal_rates(counts)
            with np.load(inv.get(path+'readout.npz'),allow_pickle=False) as a:
                for h in THRESHOLDS:
                    r=threshold_readout(rates,clock,threshold_hz=h,stimulus_on_ms=50)
                    for f,value in r.items():require(np.allclose(a[f'h{h:g}_{f}'],value,rtol=1e-10,atol=1e-8,equal_nan=True),'Saved threshold outcome differs from raw spikes')
                    if batch['phase']=='background_control':background.setdefault(setting['id'],{})[str(h)]=int(np.count_nonzero(~r['timeout']))
                    elif batch['phase']=='rotating_control':preferred.setdefault(setting['id'],{})[str(h)]=preferred_response(batch['items'],r['choice'],k)
                    else:raise ValueError('A noncontrol phase was executed')
                    for slot,item in enumerate(batch['items']):
                        finite=lambda f:float(r[f][slot]) if np.isfinite(r[f][slot]) else None
                        latency=finite('neural_latency_ms')
                        rows.append(dict(task=task,candidate=setting['id'],setting=setting,threshold_hz=h,phase=batch['phase'],batch=index,slot=slot,**item,
                            choice=int(r['choice'][slot]),tie=bool(r['tie'][slot]),timeout=bool(r['timeout'][slot]),L_s=None if latency is None else latency/1000,
                            gap_hz=finite('confidence_rate_gap_hz'),input_mean_hz=(evidence[slot].mean(0)*gain).tolist(),
                            human_fitting_allowed=False,physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=index,slot=slot,seed=1729)))
            summary['verified_batches']+=1;summary['native_trials']+=20
        require(summary['verified_batches']==32 and summary['native_trials']==640 and len(rows)==640*7,'Actual control/endpoint coverage incomplete')
        require(set(background)==set(preferred)=={c['id'] for c in plan['candidates']}
            and all(len(v)==7 for v in background.values()) and all(len(v)==7 for v in preferred.values()),'Complete background/preferred threshold diagnostics required')
        destination=output/(job['job']+'_endpoints.jsonl')
        with destination.open('x') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        summary.update(status='verified',endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),inventory_sha256=sha(inv.path),
            source_bundle_sha256=job['bundle_sha256'],plan_sha256=plan['plan_sha256'],background_crossings=background,preferred_controls=preferred,
            threshold_eligibility={c:{h:background[c][h]<=1 and preferred[c][h]['eligible'] for h in background[c]} for c in background},
            control_coverage=plan['coverage'],full_evaluation=False,
            interpretation='Technical feasibility only:16intrinsic points,32full-neuron batches,640control executions. Paired seed/slot streams; no image/human fit or new independent controls per readout view.')
    except (ValueError,KeyError,TypeError,OSError,IndexError,StopIteration) as exc:summary['errors']=[type(exc).__name__+': '+str(exc)]
    return summary


def collect(jobs,state,output):
    jobs,state,output=(Path(p).resolve() for p in (jobs,state,output))
    if output.exists():raise FileExistsError('Keep every native verification immutable')
    manifest,deploy=read(jobs),read(state);require(manifest['run_id']==deploy['run_id'],'Deployment belongs to another native run');output.mkdir(parents=True)
    result=dict(schema='case_intrinsic_controls_verified_bank_v1',run_id=manifest['run_id'],jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),
        image_trials=0,human_fitting_allowed=False,full_human_fit_acceptance_met=False,
        jobs=[verify(j,deploy['jobs'][j['job']],state.parent,output) for j in manifest['jobs']])
    result['status']='verified' if all(j['status']=='verified' for j in result['jobs']) else 'incomplete_or_invalid'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[{k:j.get(k) for k in ('task','status','native_trials','errors')} for j in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 1)
