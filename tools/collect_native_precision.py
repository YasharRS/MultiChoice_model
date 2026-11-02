"""Verify six fixed-parameter source-TRAIN precision extensions.

The original current-R10 collector remains unchanged. This stage is R1 input
extension, never a new human fit or accepted R10 confirmation.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.collect_locked_full_pilot import *
from tools.native_precision_inventory import ADDITIONS,PrivateSourceInventory,verify_evidence,executed_cases
from behavioral.research.native_precision_plan import reconstruct_plan,STAGE,DATA_PHASE,NATIVE_SEED
from behavioral.research.native_precision_validation import validate_rows,verify_old_anchor
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule as EvidenceCapsule
from tools.vision_artifacts import _io_path
STAGES={STAGE:('native_precision_TRAIN_coverage',None)}


def parent_job(job):
    path=Path(job['reference_R10_jobs'])
    require(sha(path)==job['reference_R10_jobs_sha256'],'Verified reference jobs changed')
    return next(j for j in read(path)['jobs'] if j['tasks']==job['tasks'] and j['native_plan']['coverage']['shard_index']==0)


def controlled_coupling_scope(job):
    require(job.get('current_native_precision_R3') is True and job.get('current_trained_R10') is False
        and job.get('native_execution')=='two_gpu_fixed_parameter_precision_v1' and job.get('required_GPU_workers')==2
        and job.get('native_seed')==NATIVE_SEED and job.get('recurrent_fitting') is False
        and job.get('snn_training') is False and job.get('human_data_uploaded') is False
        and job.get('human_supervised_connector') is True,'Explicit human-TRAIN full-Wang transfer required')
    parent=parent_job(job)
    for name in ('expected_checkpoint_sha256','snn_case_identity','decision_readout'):
        require(job[name]==parent[name],'Frozen native identity changed: '+name)
    require(job['native_plan']['reference_candidate']==parent['native_plan']['candidates'][0],'Reference changed')
    reg=job['human_bridge_registration'];require(sha(reg['path'])==reg['sha256'],'Preregistered transfer changed')
    require(read(reg['path'])==job['human_bridge_design'],'Transferred head/fallback design differs')
    allocation=[a for a in job['human_bridge_design']['allocation'] if a['account']==job['account']]
    require(len(allocation)==1 and allocation[0]['task']==job['tasks'][0]
        and allocation[0]['profile']==job['profile']
        and allocation[0]['repeat']==job['native_plan']['reference_repeat']
        and allocation[0]['gain_rule']==job['native_plan']['gain_rule'], 'Registered precision allocation differs')
    require(sha(job['deployment_lock'])==job['deployment_lock_sha256']==job['evaluation_lock_sha256'],'Reference lock changed')
    return dict(scope='Frozen human-TRAIN heads and existing parameter points; two distinct native-stream extensions, no raw human upload',
        human_supervision_used=True,no_new_parameter_point=True,frozen_head_weights=True,snn_training=False,
        reference_repeat=job['native_plan']['reference_repeat'],gain_rule=job['native_plan']['gain_rule'],goal_complete=False)


def verify(job,saved,root,output):
    task=job['tasks'][0];k=job['n_choices'];prefix='human_outputs/';rows=[]
    summary=dict(task=task,ref=job['kernel_slug'],version=1,status='invalid',errors=[],verified_batches=0,native_trials=0)
    try:
        scope=controlled_coupling_scope(job)
        if scope is not None:summary['controlled_coupling_scope']=scope
        require(saved.get('version_number')==1 and saved.get('status')=='COMPLETE','Completed exact v1 is required')
        inv=Inventory(root/'artifact_inventory'/(job['job']+'.json'),job,saved,root);require(inv.value['backup_complete'],'All published files must be preserved first')
        inv=PrivateSourceInventory(inv,job,output);summary['private_runtime_source_verification']=inv.proof
        report=inv.json(prefix+'report.json');remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
        require(report['job']==expected and remote['kernel_slug']==job['kernel_slug'] and remote['bundle_sha256']==job['bundle_sha256'],'Remote job/source differs')
        repeated=job['native_plan']['stage'] in STAGES
        require(all(report.get(f) is False for f in ('snn_training','human_fitting','human_data_uploaded','cpu_fallback')) and report['recurrent_fitting'] is (not repeated),'Scientific scope differs')
        require(report['sensory_kind']=='prepared_evidence_capsule' and report['circuit_variant']=='extended_runtime_v2','Sensory/circuit provider differs')
        require(report['optimized_circuit_parameters']==([] if repeated else ['w_plus','inhibition_scale','tau_nmda_ms','background_scale','selective_recurrence_scale','excitatory_tau_ms']),'Actual circuit search dimensions differ')
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Source ZIP changed')
        portable=output/(job['job']+'_capsule');_io_path(portable).mkdir()
        with zipfile.ZipFile(job['bundle_path']) as archive:
            source=json.loads(archive.read('source_manifest.json'));code=inv.prefix
            require(remote['source_manifest']==source,'Source manifest differs')
            require(source['files'].get('bridge/frozen_case_capsule.py') == sha(ROOT/'bridge/frozen_case_capsule.py'), 'Frozen SNN case reader interpretation changed')
            retained = source['retained_runtime_sha256']
            base=Path(job['pilot_base_bundle_path'])
            require(sha(base)==job['pilot_base_bundle_sha256'], 'Immutable private source changed')
            with zipfile.ZipFile(base) as b:original=json.loads(b.read('source_manifest.json'))
            require(source['verified_parent_bundle_sha256']==parent_job(job)['bundle_sha256'], 'Input intervention parent source differs')
            with zipfile.ZipFile(parent_job(job)['bundle_path']) as previous:
                pm=json.loads(previous.read('source_manifest.json'))
            require(source['retained_runtime_sha256']==pm['files'], 'Parent runtime inventory differs')
            require(set(source['files'])==set(pm['files'])|set(ADDITIONS)|{'input_anchor/activity.npz'}|{n for n in source['files'] if n.startswith('human_evidence/')}, 'Undeclared added input source')
            for name in ADDITIONS:require(source['files'][name]==sha(ROOT/name), 'New input interpretation changed: '+name)
            protected={n:d for n,d in original['files'].items() if n.startswith(('decision/','validation_evidence/'))}
            sensory={n:d for n,d in original['files'].items() if n.startswith('evidence_inputs/')}
            require(source['retained_neuronal_sha256']==protected and all(source['files'][n]==d for n,d in protected.items()), 'Wang equations or numerical fixtures changed')
            require(source['retained_evidence_sha256']==sensory and all(source['files'][n]==d for n,d in sensory.items()), 'Frozen SNN evidence or connector changed')
            require(all(source['files'][n]==d for n,d in source['retained_runtime_sha256'].items()), 'Undeclared original runtime change')
            for name,digest in source['files'].items():
                require(inv.source['files'][name]==digest,'Private runtime input source differs: '+name)
                if name.startswith(('evidence_inputs/','human_evidence/')):
                    p=(portable/Path(name)).resolve()
                    require(p.is_relative_to(portable.resolve()),'Unsafe capsule path');_io_path(p).parent.mkdir(parents=True,exist_ok=True);os.link(inv.get(code+name),_io_path(p))
            cpu=json.loads(archive.read('validation_evidence/tunable/report.json'))
        if repeated:
            interpretation=['decision/readout.py','behavioral/research/locked_full_pilot.py','behavioral/research/case_locked_readout.py','behavioral/research/locked_readout.py','behavioral/research/gated_sustained_readout.py','behavioral/research/sustained_readout.py','behavioral/research/dominance_readout.py','behavioral/research/gated_readout.py']
            if job['decision_readout'].get('rule')=='sustained_same_winner':
                interpretation+=['behavioral/research/locked_readout.py','behavioral/research/sustained_readout.py','behavioral/research/dominance_readout.py']
            if job['native_plan']['stage']=='robust_subset_repeated':interpretation+=['behavioral/research/repeated_subset_plan.py','behavioral/research/repeated_subset_validation.py']
            for name in interpretation:
                require(sha(ROOT/name)==source['files'][name],'Confirmation interpretation source changed: '+name)
            expected_scope=job['native_plan']['coverage'].get('scope','full_clean_noisy_evaluation')
            require(report['repeated_scope']==expected_scope,'Declared native repeated scope differs')
        capsule=EvidenceCapsule(_io_path(portable/'human_evidence'),job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        summary['sensory_reconstruction']=verify_evidence(job,capsule)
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
            for file,spec in meta['artifacts'].items():inv.bound(path+file,spec)
            input_audit=inv.json(path+'human_bridge.json')
            require(input_audit['spec']==dict(evidence_case=name,mapping_sha256=case['mapping_sha256']) and meta['human_bridge_sha256']==sha(inv.get(path+'human_bridge.json')), 'Input variability audit binding differs')
            require([r['slot'] for r in input_audit['trials']]==valid, 'Input audit slots differ')
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:
                counts=a['pool_counts'];t=a['time_ms'];require(counts.shape==(20,k,30000) and counts.dtype.kind in 'ui' and np.all(counts<=240),'Full-neuron counts invalid')
                require(np.allclose(t,np.arange(30000)*.1,rtol=0,atol=1e-8),'Native clock differs')
                require(np.allclose(a['input_evidence'],e,rtol=1e-10,atol=1e-12) and np.isclose(a['gain_hz'],gain,rtol=1e-12),'Actual sensory input differs')
                verify_rasters(a,counts,k);rates=causal_rates(counts)
                if control:summary.setdefault('control_stream_signatures',{})[batch['phase']]=hashlib.sha256(counts.tobytes()).hexdigest()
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
                from behavioral.research.case_locked_readout import apply_policy,row_metadata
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
        require(len(eligibility)==1 and all(len(v)==(1 if repeated else 7) for v in eligibility.values()),'Background gate incomplete')
        if job.get('native_execution') is not None:
            from behavioral.research.native_precision_validation import verify_parallel
            for name in ('behavioral/research/case_parallel_gpu.py','behavioral/research/native_precision_gpu.py','behavioral/research/dual_gpu.py','behavioral/research/native_precision_plan.py'):
                require(sha(ROOT/name)==source['files'][name],'Parallel native execution interpretation source changed')
            summary['parallel_native_verification']=verify_parallel(inv,job,plan,cfg,cpu,code)
            summary['old_native_anchor_verification']=verify_old_anchor(inv,job,code)
        destination=output/(job['job']+'_endpoints.jsonl')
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
                allowed_confidence=['parametric','histogram'],search_performed=False,
                preferred_controls=preferred,preferred_control_note='Nominal40 diagnostics retained separately; threshold eligibility excludes spontaneous background decisions.')
        summary['native_precision_TRAIN_coverage']=validate_rows(rows,plan,job['decision_readout'])
        summary.update(full_presented_stimulus_evaluation=False,final_R10_confirmation=False,
                       readout_eligible=eligibility[plan['batches'][0]['setting']['id']][str(job['decision_readout']['threshold_hz'])],
                       goal_complete=False,independent_final_test=False)
    except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:summary['errors']=[type(exc).__name__+': '+str(exc)]
    return summary



def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Retain every independent native review')
    manifest=read(jobs);deployment=read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==6,'Exact six registered TRAIN shards required')
    require(len({j['kernel_slug'] for j in manifest['jobs']})==6,'Duplicate native notebook identity')
    output.mkdir(parents=True);entries=[];candidates=[];seen=set()
    for job in manifest['jobs']:
        entry=verify(job,deployment['jobs'][job['job']],state.parent,output);entries.append(entry)
        if entry['status']!='verified':continue
        rows=[json.loads(line) for line in Path(entry['endpoint_path']).read_text().splitlines() if line.strip()]
        task=job['tasks'][0]
        for c in job['native_plan']['candidates']:
            name=c['evidence_case'];key=task,job['native_plan']['gain_rule'],job['native_plan']['reference_repeat'],name;require(key not in seen,'Duplicated context/family between shards');seen.add(key)
            ids=job['native_plan']['coverage']['image_indices_by_context'][name]
            selected=sorted([r for r in rows if r['phase']==DATA_PHASE and r['candidate']==c['id']],key=lambda r:r['index'])
            require(len(selected)==len(ids) and [r['index'] for r in selected]==ids,'Missing registered ownTRAIN stimulus paths')
            path=output/(task+'_'+job['native_plan']['gain_rule']+'_r'+str(job['native_plan']['reference_repeat'])+'_'+name+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for r in selected:stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            reference=job['native_plan']['reference_candidate']['id'];h=str(job['decision_readout']['threshold_hz'])
            preferred=entry['preferred_controls'][reference][h];background=entry['background_crossings'][reference][h]
            candidates.append(dict(task=task,context=name,gain_rule=job['native_plan']['gain_rule'],reference_repeat=job['native_plan']['reference_repeat'],candidate=c,endpoint_path=str(path),endpoint_sha256=sha(path),
                readout_eligible=background<=1 and preferred['eligible'],native_paths=len(ids),image_indices=ids,
                native_repeats_per_image=1,prospective_ownTRAIN_pilot=True,full_presented_stimulus_coverage=False,
                final_R10_confirmation=False,fold_specific_head=True))
    registration=read(manifest['jobs'][0]['human_bridge_registration']['path'])
    expected={(a['task'],a['gain_rule'],a['repeat'],c) for a in registration['allocation'] for c in executed_cases(registration)[a['task']]}
    valid=all(e['status']=='verified' for e in entries) and seen==expected and sum(c['native_paths'] for c in candidates)==1500
    result=dict(schema='fixed_parameter_source_TRAIN_native_precision_extensions_v1',run_id=manifest['run_id'],jobs_manifest=str(jobs),
        jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),jobs=entries,candidates=candidates,
        status='verified' if valid else 'incomplete_or_invalid',native_data_paths=sum(c['native_paths'] for c in candidates),
        human_fit_accepted=False,full_presented_noisy_coverage=False,final_R10_confirmation=False,
        goal_complete=False,independent_final_test=False)
    write(output/'comparison.json',result);return result



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('jobs','state','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[dict(ref=e['ref'],status=e['status'],errors=e['errors']) for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
