# Paired-learning native audit; immutable parent tools/collect_frozen_case_wang.py SHA256 160e59013a96c6b41a7a3df38dbfb313144f49bb2084e81e1056bb3db866dac7.
"""Independent matched-SNN native screen collector.
Original kernel producer/collector remain unchanged; copied native audit SHA256 ae07d73dc1d18dbe65735bea1153f38b4f1a7454bedaf942ae75a348ee10f200.
"""
from __future__ import annotations
import argparse,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,BASE_RUN,THRESHOLDS
from behavioral.pilot.diagnostics import frozen_inputs
from behavioral.pilot.protocol import contrast
from behavioral.research.connector_plan import make_plan
from bridge.paired_learning_capsule import PairedLearningEvidenceCapsule as EvidenceCapsule
from bridge.paired_learning_data import load_case
from tools.build_paired_learning_wang import candidates as registered_candidates
from tools.verify_paired_parallel_native import verify_parallel
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from bridge.augmented_evidence import RobustEvidenceModel
from bridge.temporal_evidence import TemporalEvidenceModel
from bridge.causal_calibration import CausalCalibratedEvidenceModel
from bridge.threshold_data import load_threshold_cache
from bridge.activation_data import load_activation_test
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from decision.validation import compare_snapshots
from decision.readout import causal_rates,threshold_readout
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_connected_wang_results import verify_rasters
from behavioral.research.repeated_scope import STAGES, reconstruct_repeated_plan


def require(value,message):
    if not value:raise ValueError(message)


def reconstruct_plan(job,capsule):
    supplied=job['native_plan']
    if supplied['stage'] in STAGES:return reconstruct_repeated_plan(job,capsule)
    if supplied['stage']=='robust_intrinsic_screen_r3':
        from behavioral.research.parameter_screen import make_plan as screen_plan
        return screen_plan(capsule,job['tasks'][0],supplied['candidates'],supplied['sources_per_class'])
    if supplied['stage']=='intrinsic_balance_controls':
        from behavioral.research.intrinsic_control_grid import make_plan as control_plan
        return control_plan(capsule,job['tasks'][0],supplied['candidates'])
    require('repeated' not in supplied['stage'],'Unknown repeated scope cannot become a search plan')
    return make_plan(capsule,job['tasks'][0],supplied['candidates'],supplied['sources_per_class'])


def dense_kernel_transform(model, array):
    """Independent dense forward pass, without the model's sparse transform."""
    x = np.asarray(array, dtype=float).reshape(len(array), 30, -1)
    require(x.shape[2] == len(model.inverse_rms), 'Kernel feature count differs')
    omega = np.random.default_rng(model.seed).normal(size=(x.shape[2], model.weights.shape[0] // 2))
    projection = np.cumsum((x * model.inverse_rms) @ omega, axis=1)
    angle = np.sqrt(2 * model.gamma) * projection
    phi = np.concatenate((np.cos(angle) - 1., np.sin(angle)), axis=2) / np.sqrt(omega.shape[1])
    return np.maximum(phi @ model.weights, 0.)


def verify_portable_cases(local, capsule):
    require(local.cases.keys() == capsule.cases.keys(), 'Portable sensory cases changed')
    for name, entry in local.cases.items():
        # The existing source builder omits mapping NPZ bytes deliberately.
        # Its immutable SHA and metadata still travel; actual local weights
        # and feature arrays are reconstructed below. No other difference is
        # allowed, including thresholds, TRAIN scale or model hashes.
        expected = dict(entry, mapping_bytes_embedded=False)
        require(capsule.cases[name] == expected, 'Portable kernel/linear metadata changed')


def dense_temporal_transform(model, array):
    mode = model.fit_manifest['drive_mode']
    require(mode in ('instant', 'signed_integrated'), 'Unknown reference temporal drive')
    x = np.asarray(array, dtype=float).reshape(len(array), 30, -1)
    signed = np.einsum('ntf,tkf->ntk', x / model.rms, model.weights)
    # Match the TRAIN-locked mode: integrate signed scores BEFORE clipping.
    # K3's existing reference is integrated; K4's reference is instantaneous.
    return np.maximum(np.cumsum(signed, axis=1) if mode == 'signed_integrated' else signed, 0.)


def sensory_reconstruction(job, capsule):
    origin=Path(job['evidence_origin_manifest'])
    require(sha(origin)==job['evidence_origin_manifest_sha256'], 'Frozen SNN case bank changed')
    m=read(origin);task=job['tasks'][0];case=job['snn_case']
    local=EvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
    require(m==capsule.manifest and m['identity']==job['snn_case_identity'] and m['case']==case,
            'Exact SNN weight/activation/mapping transport differs')
    proof=read(local.bound('training_review.json',local.cases['causal-kernel']['training_review_sha256']))
    protocol_path=Path(proof['study'])/'protocol.json'
    require(sha(protocol_path)==proof['protocol_sha256'], 'Reviewed TRAIN protocol changed')
    protocol=read(protocol_path);paths=protocol['proofs']
    require(len({v['sha256'] for v in paths.values()})==1, 'Visual feature proofs differ')
    spec=paths['global_sum'];cache=Path(spec['path'])
    require(sha(cache)==spec['sha256']==m['cache_proof_sha256'], 'Actual frozen spike source differs')
    model=CumulativeKernelEvidenceModel.load(local.bound('mapping.npz',local.cases['causal-kernel']['mapping_sha256']))
    checked={}
    for split in ('test_clean','test_noisy'):
        data=load_case(cache,case,split,model.representation);saved=capsule.arrays['causal-kernel'][split]
        require(np.array_equal(saved,local.arrays['causal-kernel'][split]), 'Transported evidence changed')
        f=len(model.inverse_rms);error=0.
        for start in range(0,len(saved),64):
            ids=np.arange(start,min(start+64,len(saved)))
            dense=data['matrices']['times'][(ids[:,None]*30+np.arange(30)).ravel()].toarray().reshape(len(ids),30,f)
            actual=dense_kernel_transform(model,dense)
            require(np.allclose(actual,saved[ids],rtol=1e-10,atol=1e-10), 'Sensory evidence is not from actual matched frozen spikes')
            error=max(error,float(np.max(np.abs(actual-saved[ids]))))
        checked[split]=dict(images=len(saved),max_absolute_error=error)
    return dict(case=case,identity=m['identity'],splits=checked,regenerated_from_verified_spike_caches=True,
                cache_proof_sha256=sha(cache),human_outcomes_used=False)


def controlled_coupling_scope(job):
    require(job.get('stage')=='research_paired_learning_wang' and job.get('snn_case') in ('sg','class_stdp')
            and job.get('required_GPU_workers')==2 and job.get('readout_kind')=='all_registered_thresholds',
            'Explicit paired-learning two-device R1 scope required')
    require(job.get('paired_learning_comparison') is True and job.get('frozen_case_comparison') is False and job.get('kernel_comparison') is False,
            'Explicit matched frozen SNN comparison required')
    require(job.get('recurrent_fitting') is True and job['varied_intrinsic_dimensions']==['w_plus','inhibition_scale'],
            'Actual intrinsic parameter search scope differs')
    require(job['native_plan']['candidates']==registered_candidates(), 'Prespecified matched physical settings changed')
    require(job['native_plan']['sources_per_class']==10 and job['native_plan']['stage']=='robust_connector_search', 'Balanced R1 source coverage changed')
    return dict(intrinsic_optimization_performed=True,snn_training_performed_in_this_job=False,
                original_full_neuron_count_preserved=True,case=job['snn_case'],
                actual_varied_factors=['sensory gain','w_plus','inhibition_scale'],
                worker_scope_label='Two-device paired learning R1 screen; all raw posthoc thresholds; no fixed human readout')


def verify(job,saved,root,output):
    task=job['tasks'][0];k=job['n_choices'];prefix='human_outputs/';rows=[]
    summary=dict(task=task,ref=job['kernel_slug'],version=1,status='invalid',errors=[],verified_batches=0,native_trials=0)
    try:
        scope=controlled_coupling_scope(job)
        if scope is not None:summary['controlled_coupling_scope']=scope
        require(saved.get('version_number')==1 and saved.get('status')=='COMPLETE','Completed exact v1 is required')
        inv=Inventory(root/'artifact_inventory'/(job['job']+'.json'),job,saved,root);require(inv.value['backup_complete'],'All published files must be preserved first')
        report=inv.json(prefix+'report.json');remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
        require(report['job']==expected and remote['kernel_slug']==job['kernel_slug'] and remote['bundle_sha256']==job['bundle_sha256'],'Remote job/source differs')
        repeated=job['native_plan']['stage'] in STAGES
        require(not repeated and report.get('native_execution')=='two_gpu_paired_learning_R1_v1' and report.get('diagnostic_readout_only') is True, 'Explicit qualified R1 parallel execution required')
        require(all(report.get(f) is False for f in ('snn_training','human_fitting','human_data_uploaded','cpu_fallback')) and report['recurrent_fitting'] is (not repeated),'Scientific scope differs')
        require(report['sensory_kind']=='prepared_evidence_capsule' and report['circuit_variant']=='extended_runtime_v2','Sensory/circuit provider differs')
        require(report['optimized_circuit_parameters']==['w_plus','inhibition_scale'],'Actual circuit search dimensions differ')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Source ZIP changed')
        portable=output/(task+'_capsule');portable.mkdir()
        with zipfile.ZipFile(job['bundle_path']) as archive:
            source=json.loads(archive.read('source_manifest.json'));code='wang_code/'+job['bundle_sha256'][:16]+'/'
            require(remote['source_manifest']==source,'Source manifest differs')
            require(source['files'].get('bridge/paired_learning_capsule.py') == sha(ROOT/'bridge/paired_learning_capsule.py'), 'Frozen SNN case reader interpretation changed')
            require(source['files'].get('behavioral/research/paired_learning_gpu.py')==sha(ROOT/'behavioral/research/paired_learning_gpu.py'), 'Paired native executor interpretation changed')
            retained = source['retained_runtime_sha256']
            base_jobs=read(ROOT/'dist/kaggle_parallel_vision/20261031t201300z-kernel-c1/jobs_manifest.json')
            base=next(j for j in base_jobs['jobs'] if j['tasks']==[task])
            require(sha(base['bundle_path'])==base['bundle_sha256'], 'Completed native base ZIP changed')
            with zipfile.ZipFile(base['bundle_path']) as b:
                original=json.loads(b.read('source_manifest.json'))
            expected_retained={n:d for n,d in original['files'].items() if not n.startswith('evidence_inputs/') and n!='bridge/evidence_capsule.py'}
            require(retained==expected_retained and all(source['files'][n]==d for n,d in retained.items()), 'A completed neuronal/runtime/validation byte changed')
            for name,digest in source['files'].items():
                require(sha(inv.get(code+name))==digest,'Published source differs: '+name)
                if name.startswith('evidence_inputs/'):
                    p=(portable/Path(name).relative_to('evidence_inputs')).resolve()
                    require(p.is_relative_to(portable.resolve()),'Unsafe capsule path');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(archive.read(name))
            cpu=json.loads(archive.read('validation_evidence/tunable/report.json'))
        if repeated:
            interpretation=['decision/readout.py','behavioral/research/gated_readout.py','behavioral/research/repeated_plan.py']
            if job['decision_readout'].get('rule')=='sustained_same_winner':
                interpretation+=['behavioral/research/locked_readout.py','behavioral/research/sustained_readout.py','behavioral/research/dominance_readout.py']
            if job['native_plan']['stage']=='robust_subset_repeated':interpretation+=['behavioral/research/repeated_subset_plan.py','behavioral/research/repeated_subset_validation.py']
            for name in interpretation:
                require(sha(ROOT/name)==source['files'][name],'Confirmation interpretation source changed: '+name)
            expected_scope=job['native_plan']['coverage'].get('scope','full_clean_noisy_evaluation')
            require(report['repeated_scope']==expected_scope,'Declared native repeated scope differs')
        capsule=EvidenceCapsule(portable,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        summary['sensory_reconstruction']=sensory_reconstruction(job,capsule)
        gate=inv.json(prefix+'gpu_validation/report.json')
        require(gate['passed'] and cpu['passed'] and gate['source_hashes']==cpu['source_hashes'] and gate['batch_size']==2 and gate['full_neurons_per_replica']==2000 and gate['runtime_parameter_replacement'] is True,'Native CUDA parameter gate differs')
        checks={}
        for name in ('default','mixed_ab','mixed_ba','excitation_only','membrane_only'):
            spec=cpu['cases'][str(k)]['files'][name+'.npz']
            with np.load(inv.get(code+'validation_evidence/tunable/'+spec['path']),allow_pickle=False) as a:reference={key:a[key] for key in a.files}
            with np.load(inv.get(prefix+'gpu_validation/'+name+'.npz'),allow_pickle=False) as a:actual={key:a[key] for key in a.files}
            checks[name]=compare_snapshots(reference,actual);require(checks[name]['passed']==gate['cases'][name]['passed'] is True,'Independent full-neuron CUDA parity failed')
        summary['independent_gpu_parity']=checks
        supplied=job['native_plan'];plan=reconstruct_plan(job,capsule)
        require(plan==supplied==inv.json(prefix+'native_plan.json'),'Sensory/circuit/source/native-slot plan differs')
        cfg=WangConfig(k,batch_size=20,seed=job.get('native_seed',1729),stim_on_ms=50,stim_off_ms=50+max(c['window_ms'] for c in plan['candidates']))
        require(report['config']==cfg.to_dict() and cfg.stim_off_ms==job['stimulus_envelope_ms'],'Full circuit/envelope configuration differs')
        result=inv.json(prefix+'result.json');require(report['result']==result and result['status']=='complete' and len(result['batches'])==result['planned_batches']==len(plan['batches']) and result['evidence_capsule_sha256']==job['evidence_capsule']['manifest_sha256'],'Native coverage incomplete')
        summary['parallel_native_verification']=verify_parallel(inv,job,cpu,code,cfg,result,prefix)
        background={};preferred={}
        for batch in plan['batches']:
            setting=batch['setting'];name=setting['evidence_case'];case=capsule.cases[name];gain=capsule.gain_hz(name,setting['gain'])
            index=batch['index'];path=prefix+f'batches/batch_{index:04d}/';meta=inv.json(path+'batch.json');parameters=ExtendedCircuit.from_dict(setting['circuit'])
            require(all(meta[field]==batch[field] for field in ('index','items','setting','phase')),'Saved batch plan differs')
            require(meta['circuit_parameters']==parameters.to_dict() and meta['native_seed']==cfg.seed and meta['model_sha256']==case['mapping_sha256'] and meta['evidence_capsule_sha256']==job['evidence_capsule']['manifest_sha256'],'Native circuit/model identity differs')
            e=np.zeros((20,30,k));valid=[];control=all('control' in item for item in batch['items'] if item is not None)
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
            require(meta['valid_slots']==valid and meta['padded_slots']==[i for i in range(20) if i not in valid],'Native padding differs')
            require(np.allclose(meta['bin_boundaries_ms'],boundaries,atol=1e-8,rtol=0) and meta['input_window_ms']==[50,50+setting['window_ms']],'Native input duration differs')
            require(e.max()*gain*.0001<=1,'Actual sensory source probability outside domain')
            require(meta.get('readout_thresholds_hz')==list(THRESHOLDS) and meta.get('readout_scope')=='posthoc_internal_CV_grid_not_a_locked_policy', 'All-threshold R1 readout scope differs')
            for file,spec in meta['artifacts'].items():inv.bound(path+file,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:
                counts=a['pool_counts'];t=a['time_ms'];require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui' and np.all(counts<=240),'Full-neuron counts invalid')
                require(np.allclose(t,np.arange(30000)*.1,rtol=0,atol=1e-8),'Native clock differs')
                require(np.allclose(a['input_evidence'],e,rtol=1e-10,atol=1e-12) and np.isclose(a['gain_hz'],gain,rtol=1e-12),'Actual sensory input differs')
                verify_rasters(a,counts,k);rates=causal_rates(counts)
            means=np.average(e,axis=1,weights=np.diff(boundaries))*gain
            with np.load(inv.get(path+'readout.npz'),allow_pickle=False) as a:
                for h in THRESHOLDS:
                    r=threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50)
                    for field,value in r.items():require(np.allclose(a[f'h{h:g}_{field}'],value,equal_nan=True,rtol=1e-10,atol=1e-8),'Readout differs from raw spikes')
                    if batch['phase']=='background_control' and not repeated:background.setdefault(setting['id'],{})[str(h)]=int(np.count_nonzero(~r['timeout']))
                    if batch['phase']=='rotating_control':
                        from behavioral.research.control_eligibility import preferred_response
                        preferred.setdefault(setting['id'],{})[str(h)]=preferred_response(batch['items'],r['choice'],k)
                    for slot in ([] if repeated else valid):
                        number=lambda field:float(r[field][slot]) if np.isfinite(r[field][slot]) else None
                        rows.append(dict(task=task,candidate=setting['id'],setting=setting,threshold_hz=h,phase=batch['phase'],batch=index,slot=slot,**batch['items'][slot],
                            choice=int(r['choice'][slot]),tie=bool(r['tie'][slot]),timeout=bool(r['timeout'][slot]),
                            L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,gap_hz=number('confidence_rate_gap_hz'),input_mean_hz=means[slot].tolist(),
                            snn_case=job['snn_case'],snn_case_identity=job['snn_case_identity'],
                            physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=index,slot=slot,seed=cfg.seed)))
            if repeated:
                from behavioral.research.locked_readout import apply_policy,row_metadata
                spec=job['decision_readout'];h=spec['threshold_hz']
                r=apply_policy(rates,t,spec,window_ms=setting['window_ms'])
                with np.load(inv.get(path+'selected_readout.npz'),allow_pickle=False) as a:
                    for field,value in r.items():require(np.allclose(a[field],value,equal_nan=True,rtol=1e-10,atol=1e-8),'Locked readout differs from raw native spikes')
                if batch['phase']=='background_control':background.setdefault(setting['id'],{})[str(h)]=int(np.count_nonzero(~r['timeout']))
                if batch['phase']=='rotating_control':
                    from behavioral.research.control_eligibility import preferred_response
                    preferred.setdefault(setting['id'],{})[str(h)]=preferred_response(batch['items'],r['choice'],k)
                for slot in valid:
                    number=lambda field:float(r[field][slot]) if np.isfinite(r[field][slot]) else None
                    rows.append(dict(task=task,candidate=setting['id'],setting=setting,threshold_hz=h,phase=batch['phase'],batch=index,slot=slot,**batch['items'][slot],
                        choice=int(r['choice'][slot]),tie=bool(r['tie'][slot]),timeout=bool(r['timeout'][slot]),
                        L_s=None if number('neural_latency_ms') is None else number('neural_latency_ms')/1000,gap_hz=number('confidence_rate_gap_hz'),input_mean_hz=means[slot].tolist(),
                        readout_gate_fraction=spec['gate_fraction'],native_seed=cfg.seed,**row_metadata(spec),
                        physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=index,slot=slot,seed=cfg.seed)))
            summary['verified_batches']+=1;summary['native_trials']+=len(valid)
        require(summary['native_trials']==result['trial_count'],'Native trial count differs')
        eligibility={c:{h:n<=1 for h,n in values.items()} for c,values in background.items()}
        require(len(eligibility)==len(plan['candidates']) and all(len(v)==(1 if repeated else 7) for v in eligibility.values()),'Background gate incomplete')
        if job.get('native_execution') is not None:
            from behavioral.research.parallel_validation import verify_parallel
            for name in ('behavioral/research/parallel_gpu.py','behavioral/research/dual_gpu.py'):
                require(sha(ROOT/name)==source['files'][name],'Parallel native execution interpretation source changed')
            summary['parallel_native_verification']=verify_parallel(inv,job,plan,cfg,cpu,code)
        destination=output/(task+'_endpoints.jsonl')
        with destination.open('x') as stream:
            for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        summary.update(status='verified',threshold_eligibility=eligibility,background_crossings=background,endpoint_path=str(destination.resolve()),
            endpoint_sha256=sha(destination),inventory_sha256=sha(inv.path),source_bundle_sha256=job['bundle_sha256'],plan_sha256=plan['plan_sha256'],preferred_controls=preferred,
            snn_case=job['snn_case'],snn_case_identity=job['snn_case_identity'],full_human_fit_acceptance_met=False)
        if plan['stage']=='robust_intrinsic_screen_r3':
            summary.update(parameter_screen_coverage=plan['coverage'],native_seed=cfg.seed,
                full_evaluation=False,full_human_fit_acceptance_met=False,
                available_intrinsic_dimensions=plan['parameter_order'],
                screen_scope='Paired internal R3 intrinsic search; not R10 confirmation or full-image evaluation.')
        if plan['stage']=='intrinsic_balance_controls':
            summary.update(intrinsic_control_coverage=plan['coverage'],native_seed=cfg.seed,
                full_evaluation=False,full_human_fit_acceptance_met=False,human_fitting_allowed=False,
                screen_scope='Actual full2000-neuron control constraints; no human-stimulus trials or human fit score.')
        if repeated:
            require(report['fixed_circuit_parameters']==plan['batches'][0]['setting']['circuit'],'Fixed confirmation circuit differs')
            field,_=STAGES[plan['stage']]
            summary.update(**{field:plan['coverage']},native_seed=cfg.seed,decision_readout=job['decision_readout'],
                locked_candidate=plan['batches'][0]['setting'],evaluation_lock_sha256=job['evaluation_lock_sha256'],
                allowed_confidence=[job['locked_confidence_kind']],search_performed=False,
                preferred_controls=preferred,preferred_control_note='Nominal40 diagnostics retained separately; threshold eligibility excludes spontaneous background decisions.')
    except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:summary['errors']=[type(exc).__name__+': '+str(exc)]
    return summary


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Keep native verification immutable')
    manifest=read(jobs);deployment=read(state);require(manifest['run_id']==deployment['run_id'],'Deployment differs');output.mkdir(parents=True)
    cohort={j['cohort_sha256'] for j in manifest['jobs']};require(len(cohort)==1,'Human cohorts differ')
    result=dict(schema='paired_learning_SNN_wang_verified_bank_v1',run_id=manifest['run_id'],cohort_sha256=next(iter(cohort)),jobs_manifest_sha256=sha(jobs),
        deployment_sha256=sha(state),collector_sha256=sha(__file__),parallel_verifier_sha256=sha(ROOT/'tools/verify_paired_parallel_native.py'),jobs=[verify(j,deployment['jobs'][j['job']],state.parent,output) for j in manifest['jobs']])
    result['status']='verified' if all(j['status']=='verified' for j in result['jobs']) else 'incomplete_or_invalid';write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output);print(json.dumps(dict(status=r['status'],jobs=[{k:j.get(k) for k in ('task','status','native_trials','errors')} for j in r['jobs']])));raise SystemExit(0 if r['status']=='verified' else 1)
