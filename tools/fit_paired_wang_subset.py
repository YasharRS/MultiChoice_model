"""Compare locked intrinsic Wang candidates with a paired full R10 reference.

This is internal model selection on ten sources per class, not a full-data human
fit. Full reference coverage and independently preserved subset shards are
required before any observation calibration. Nothing is uploaded or simulated.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_native,make_target,summary_distance
from behavioral.pilot.comparison import fit_null,null_loss,neural_summary
from behavioral.research import fast_observation
from behavioral.research.study import folds
from behavioral.research.paired_native import paired_streams
from behavioral.research.repeated_scope import merge_coverage
from behavioral.research.selected_report import descriptive
from bridge.evidence_capsule import EvidenceCapsule
from tools.fit_repeated_wang_humans import checked_inputs,METRICS
from decision.extended import ExtendedCircuit


def checked_subset(path,task):
    path=Path(path);proof=read(path)
    if proof['schema']!='robust_wang_subset_repeated_bank_v1' or proof['status']!='verified':
        raise ValueError('A complete independently verified repeated subset is required')
    entries=[];rows=[];capsule=None
    for source in proof['inputs']:
        if source['version']!=1 or sha(source['proof'])!=source['sha256']:raise ValueError('Actual subset shard proof changed')
        raw=read(source['proof']);run=raw['run_id'];jobs=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
        if raw['status']!='verified' or raw['jobs_manifest_sha256']!=sha(jobs):raise ValueError('Subset submitted manifest changed')
        entry=next(e for e in raw['jobs'] if e['task']==task)
        job=next(j for j in read(jobs)['jobs'] if j['kernel_slug']==source['ref'])
        inventory=ROOT.parent/'work/kaggle_parallel_vision'/run/'artifact_inventory'/(job['job']+'.json')
        if (entry['status']!='verified' or entry['ref']!=source['ref'] or entry['version']!=1
                or entry['evaluation_lock_sha256']!=proof['evaluation_lock_sha256']
                or sha(inventory)!=entry['inventory_sha256'] or sha(job['bundle_path'])!=entry['source_bundle_sha256']
                or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):
            raise ValueError('Actual subset source, inventory, model lock or endpoint bytes changed')
        if job.get('native_execution') and entry.get('parallel_native_verification',{}).get('status')!='verified':
            raise ValueError('Actual-image parallel replay has not been independently verified')
        origin=Path(job['evidence_origin_manifest'])
        if sha(origin)!=job['evidence_origin_manifest_sha256'] or entry['sensory_reconstruction']['local_bank_manifest_sha256']!=sha(origin):
            raise ValueError('Frozen sensory evidence changed')
        current=EvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
        if capsule is not None and capsule.manifest!=current.manifest:raise ValueError('Subset shards use different sensory capsules')
        capsule=current;entries.append(entry);rows.extend(read_endpoints(entry['endpoint_path']))
    if not entries:raise ValueError('No actual native shards')
    merged=merge_coverage(entries,rows,capsule);entry=next(e for e in proof['jobs'] if e['task']==task)
    if entry['status']!='verified' or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Merged subset endpoints changed')
    actual=read_endpoints(entry['endpoint_path'])
    if (merged['coverage']!=entry['subset_repeated_coverage'] or len(actual)!=len(merged['data'])
            or {fingerprint(r) for r in actual}!={fingerprint(r) for r in merged['data']}):
        raise ValueError('Subset merge differs from its independently verified native shards')
    return proof,entry,actual


def checked_pair(human_root,reference_proof,candidate_proof,task):
    reference,re,human,rrows=checked_inputs(human_root,reference_proof,task)
    candidate,ce,crows=checked_subset(candidate_proof,task)
    if reference['cohort_sha256']!=candidate['cohort_sha256']:raise ValueError('Human cohorts differ')
    if ExtendedCircuit.from_dict(re['locked_candidate']['circuit'])!=ExtendedCircuit():
        raise ValueError('The comparator must retain original Wang circuit parameters')
    if ExtendedCircuit.from_dict(ce['locked_candidate']['circuit'])==ExtendedCircuit():
        raise ValueError('This intrinsic-parameter confirmation needs an actual circuit change')
    expected={'3class':'464435a46972290e7a4692b1c23d99f43355c738846de4192ea80ddcdd5eb19e',
        '4class':'62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7'}[task]
    for path in (reference_proof,candidate_proof):
        for source in read(path)['inputs']:
            raw=read(source['proof']);entry=next(e for e in raw['jobs'] if e['task']==task)
            if entry['sensory_reconstruction']['original_checkpoint_sha256']!=expected:
                raise ValueError('This confirmation must retain the original saved SNN checkpoint')
    pairing,rrows,crows=paired_streams(rrows,crows,ce['subset_repeated_coverage'],int(task[0]))
    sources=set(pairing['source_ids']);human=[r for r in human if r['source_id'] in sources]
    if len(human)!=1000*int(task[0]) or len({r['subject_id'] for r in human})!=20:raise ValueError('All20 humans on the registered noisy subset required')
    if re['locked_candidate']['id']==ce['locked_candidate']['id']:raise ValueError('Reference/candidate native identities must remain distinct')
    for e in (re,ce):
        if len(e['allowed_confidence'])!=1:raise ValueError('A single previously selected confidence family is required')
    return reference,re,ce,pairing,human,rrows,crows


def prepare(human_root,reference_proof,candidate_proof,task,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Keep each paired preparation immutable')
    reference,re,ce,pairing,human,rrows,crows=checked_pair(human_root,reference_proof,candidate_proof,task)
    sources=set(pairing['source_ids'])
    output.mkdir(parents=True);payload=output/(task+'_paired_endpoints.jsonl')
    with payload.open('x') as stream:
        for row in [*rrows,*crows]:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    result=dict(schema='paired_repeated_subset_derived_bank_v1',status='verified',task=task,
        cohort_sha256=reference['cohort_sha256'],pairing=pairing,
        inputs=[dict(role=role,path=str(Path(path).resolve()),sha256=sha(path)) for role,path in [('reference',reference_proof),('candidate',candidate_proof)]],
        models={role:dict(setting=e['locked_candidate'],threshold_hz=e['decision_readout']['threshold_hz'],
            confidence=e['allowed_confidence'][0],threshold_eligibility=e['threshold_eligibility']) for role,e in [('reference',re),('candidate',ce)]},
        jobs=[dict(task=task,status='verified',endpoint_path=str(payload.resolve()),endpoint_sha256=sha(payload))],
        sources=sorted(sources),full_human_trials=3600*int(task[0]),covered_human_trials=len(human),
        reference_is_derived_view_not_new_simulation=True,scope='internal paired noisy subset, not complete stimulus coverage',goal_complete=False)
    a,b=result['models']['reference'],result['models']['candidate']
    differences={key:dict(reference=a['setting'].get(key),candidate=b['setting'].get(key))
        for key in ('gain','contrast','window_ms','mapping_sha256') if a['setting'].get(key)!=b['setting'].get(key)}
    for key in ('threshold_hz','confidence'):
        if a[key]!=b[key]:differences[key]=dict(reference=a[key],candidate=b[key])
    if a['setting'].get('readout_gate_fraction')!=b['setting'].get('readout_gate_fraction'):
        differences['readout_gate_fraction']=dict(reference=a['setting'].get('readout_gate_fraction'),candidate=b['setting'].get('readout_gate_fraction'))
    result.update(noncircuit_differences=differences,intrinsic_only_comparison=not differences,
        comparison_scope='Locked full pipelines; any input/readout difference prevents attributing improvement solely to intrinsic Wang parameters.',
        reference_note='The preserved locked R10 reference; an earlier differently profiled R1 comparator is not interchangeable with this model.')
    write(output/'comparison.json',result);return result


def choice_screen(human,native,models,maps,k):
    """The choice component needs no observation optimization or new neurons."""
    result={}
    for role,model in models.items():
        rows=[r for r in native if r['candidate']==model['setting']['id']];records=[]
        for kind,mapping in maps.items():
            field='source_id' if kind=='source' else 'subject_id'
            for number in range(5):
                held=[r for r in human if mapping[r[field]]==number]
                values=[r for r in rows if mapping[r['source_id']]==number] if kind=='source' else rows
                target=make_target(held,k);n=make_native(values,k)
                value=summary_distance(target,n.groups,n.matrix,{})['choice_jsd']
                records.append(dict(grouping=kind,fold=number,choice_jsd=value,native_paths=len(values)))
        result[role]=dict(choice_jsd=float(np.mean([r['choice_jsd'] for r in records])),folds=records,
            observer_parameters_used=False,includes_ties_and_timeouts=True)
    return dict(schema='paired_native_choice_only_v1',models=result,
        candidate_minus_reference=result['candidate']['choice_jsd']-result['reference']['choice_jsd'],
        time_and_confidence_not_yet_fitted=True,goal_achieved=False)


def fit(human_root,bank_proof,task,output,benchmark,seconds=2700):
    human_root,bank_proof,output,benchmark=map(Path,(human_root,bank_proof,output,benchmark))
    if output.exists():raise FileExistsError('Keep each paired fit attempt immutable')
    if not 0<seconds<=2700:raise ValueError('At most45minutes per task/stage')
    bank=read(bank_proof)
    if bank['schema']!='paired_repeated_subset_derived_bank_v1' or bank['status']!='verified' or bank['task']!=task:
        raise ValueError('Verified paired native preparation required')
    for source in bank['inputs']:
        if sha(source['path'])!=source['sha256']:raise ValueError('Paired input proof changed')
    sources={s['role']:s['path'] for s in bank['inputs']}
    if set(sources)!={'reference','candidate'} or len(bank['inputs'])!=2:raise ValueError('Exactly the recorded reference and candidate required')
    _,re,ce,pairing,human,rrows,crows=checked_pair(human_root,sources['reference'],sources['candidate'],task)
    if pairing!=bank['pairing'] or pairing['source_ids']!=bank['sources']:raise ValueError('Paired stream/source preparation changed')
    if sha(human_root/'cohort.json')!=bank['cohort_sha256'] or len(human)!=bank['covered_human_trials']:raise ValueError('Human cohort/observations changed')
    entry=bank['jobs'][0]
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Actual paired neural endpoints changed')
    native=read_endpoints(entry['endpoint_path'])
    if len(native)!=len(rrows)+len(crows) or {fingerprint(r) for r in native}!={fingerprint(r) for r in [*rrows,*crows]}:
        raise ValueError('Prepared native responses differ from their real verified shards')
    for role,e in [('reference',re),('candidate',ce)]:
        model=bank['models'][role]
        if (model['setting']!=e['locked_candidate'] or model['threshold_hz']!=e['decision_readout']['threshold_hz']
                or model['confidence']!=e['allowed_confidence'][0] or model['threshold_eligibility']!=e['threshold_eligibility']):
            raise ValueError('A locked intrinsic model/readout was changed after native execution')
    k=int(task[0]);started=time.monotonic();deadline=started+seconds
    maps={kind:folds(human,kind) for kind in ('source','subject')};output.mkdir(parents=True)
    binding=dict(cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        bank_sha256=sha(bank_proof),endpoint_sha256=entry['endpoint_sha256'],folds=maps,
        observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),calibration_sha256=sha(ROOT/'behavioral/research/calibration.py'),
        exact_quantile_backend_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),pipeline_sha256=sha(__file__))
    protocol=dict(binding=binding,subjects=20,full_human_trials=bank['full_human_trials'],covered_human_trials=len(human),
        full_stimulus_evaluation=False,source_fraction=len(bank['sources'])/(36*k),internal_validation=True,independent_final_test=False)
    def stamp(phase,**detail):
        value=dict(status='running',task=task,phase=phase,remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(output/'progress.json',value);print('REPEATED_CPU '+json.dumps(value,separators=(',',':')),flush=True)
    results={};limits=read(benchmark)['thresholds_95']
    immediate=choice_screen(human,native,bank['models'],maps,k)
    immediate.update(bank_sha256=sha(bank_proof),human_choice_bound=limits['choice_jsd'])
    write(output/'choice_before_observation_fit.json',immediate)
    for model_index,(role,model) in enumerate(bank['models'].items()):
        # Unused reference time transfers to the candidate without increasing
        # the registered total task budget.
        now=time.monotonic();role_deadline=min(deadline,now+(deadline-now)/(len(bank['models'])-model_index))
        folder=output/role;setting=model['setting'];h=model['threshold_hz'];ns=[r for r in native if r['candidate']==setting['id']]
        if not model['threshold_eligibility'][setting['id']][str(h)]:
            results[role]=dict(status='ineligible_background_crossing');continue
        case=dict(setting=setting,threshold_hz=h,confidence=model['confidence'],folds=[]);nulls=[]
        for kind,mapping in maps.items():
            field='source_id' if kind=='source' else 'subject_id'
            for number in range(5):
                if time.monotonic()>=role_deadline:raise TimeoutError('Paired model budget exhausted; completed folds retained')
                train=[r for r in human if mapping[r[field]]!=number];held=[r for r in human if mapping[r[field]]==number]
                nf=[r for r in ns if mapping[r['source_id']]!=number] if kind=='source' else ns
                nv=[r for r in ns if mapping[r['source_id']]==number] if kind=='source' else ns
                target=make_target(train,k);validation=make_target(held,k,target.norms)
                stamp('paired_observation_cv',role=role,grouping=kind,fold=number)
                try:
                    calibrated=fast_observation.fit(target,make_native(nf,k),model['confidence'],refine=True,deadline=role_deadline,
                        progress=lambda detail:stamp('paired_observation_cv',role=role,grouping=kind,fold=number,**detail))
                except ValueError as exc:calibrated=dict(status='not_fittable',reason=str(exc))
                record=dict(grouping=kind,fold=number,status=calibrated['status'],calibration=calibrated)
                if calibrated['status']=='converged':record['validation']=fast_observation.score(validation,make_native(nv,k),calibrated)
                case['folds'].append(record);write(folder/'refined/folds'/f'{kind}_{number}.json',record)
                write(folder/'refined/cases_partial.json',dict(binding=binding,cases=[case]))
                null=null_loss(validation,fit_null(train));null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2;nulls.append(null)
        if any(r['status']!='converged' for r in case['folds']):results[role]=dict(status='incomplete_or_nonconverged');continue
        case.update(status='converged',aggregate={m:float(np.mean([f['validation'][m] for f in case['folds']])) for m in METRICS})
        write(folder/'refined/comparison.json',dict(binding=binding,cases=[case],status='complete'))
        selected={key:case[key] for key in ('setting','threshold_hz','confidence','aggregate')}
        result=dict(status='complete',task=task,model_role=role,selected=selected,bank_sha256=sha(bank_proof),coverage=protocol,
            within_human_bounds={m:case['aggregate'][m]<=limits[m] for m in ('choice_jsd','time_quantile','confidence_quantile')},
            noise_only_null={m:float(np.mean([f[m] for f in nulls])) for m in METRICS},native=neural_summary(ns,k),
            initial_criteria_met=False,goal_achieved=False,internal_subset_only=True)
        stamp('paired_subset_pooled_refit',role=role)
        n=make_native(ns,k);target=make_target(human,k)
        calibrated=fast_observation.fit(target,n,model['confidence'],refine=True,deadline=role_deadline,
            progress=lambda detail:stamp('paired_subset_pooled_refit',role=role,**detail))
        pooled=dict(status=calibrated['status'],calibration=calibrated,subjects=20,human_trials=len(human),
            native_paths=len(ns),full_stimulus_evaluation=False,not_cross_validated_fit=True)
        if calibrated['status']=='converged':
            diagnostic,values=descriptive(human,n,calibrated);pooled.update(diagnostics=diagnostic,pooled_training_score=fast_observation.score(target,n,calibrated))
            path=folder/'observation_predictions.npz';np.savez_compressed(path,**values,valid_native_indices=n.valid_indices)
            pooled['predictions']=dict(path=str(path.resolve()),sha256=sha(path))
        write(folder/'pooled_refit.json',pooled);result['pooled_refit_status']=pooled['status'];write(folder/'result.json',result);results[role]=result
    summary=dict(schema='paired_intrinsic_native_subset_fit_v1',task=task,models=results,bank_sha256=sha(bank_proof),
        pairing=bank['pairing'],human_bounds=limits,human_bounds_changed=False,internal_subset_only=True,
        full_stimulus_evaluation=False,goal_achieved=False,wall_seconds=time.monotonic()-started,
        intrinsic_only_comparison=bank['intrinsic_only_comparison'],noncircuit_differences=bank['noncircuit_differences'],
        comparison_scope=bank['comparison_scope'])
    ready=all(results.get(r,{}).get('status')=='complete' and results[r]['pooled_refit_status']=='converged' for r in ('reference','candidate'))
    summary['status']='complete' if ready else 'incomplete_or_invalid'
    if ready:summary['candidate_minus_reference']={m:results['candidate']['selected']['aggregate'][m]-results['reference']['selected']['aggregate'][m] for m in METRICS}
    write(output/'comparison.json',summary);write(output/'progress.json',dict(status=summary['status'],task=task,phase='paired_native_subset_review',goal_complete=False))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--human-root',type=Path,required=True);p.add_argument('--task',choices=('3class','4class'),required=True)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare')
    for name in ('reference-proof','candidate-proof','output'):a.add_argument('--'+name,type=Path,required=True)
    a=sub.add_parser('fit')
    for name in ('bank-proof','output','benchmark'):a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--seconds',type=float,default=2700);args=p.parse_args()
    if args.action=='prepare':value=prepare(args.human_root,args.reference_proof,args.candidate_proof,args.task,args.output)
    else:
        from tools.cpu_fit_slots import reserve
        try:
            with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=args.seconds):value=fit(args.human_root,args.bank_proof,args.task,args.output,args.benchmark,args.seconds)
        except TimeoutError as exc:
            value=dict(schema='paired_intrinsic_native_subset_fit_v1',status='incomplete_budget',task=args.task,
                reason=str(exc),completed_folds_retained=True,goal_achieved=False,internal_subset_only=True)
            write(args.output/'comparison.json',value)
            write(args.output/'progress.json',dict(status='needs_review',task=args.task,phase='paired_fit_budget_exhausted',goal_complete=False))
    print(json.dumps(dict(status=value['status'],goal_achieved=False)))
    raise SystemExit(0 if value['status'] in ('verified','complete') else 2)
