"""Fit the locked full-image R10 model with exact, accelerated summaries.

Only seven observation parameters are fitted here. Circuit, connector, sensory
schedule, threshold, gate and confidence family are already locked. Source and
subject folds are internal validation of the pooled20, not a new population test.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import fit_null,null_loss,neural_summary
from behavioral.research.study import folds
from behavioral.research import fast_observation
from behavioral.research.selected_report import descriptive
from decision.extended import ExtendedCircuit

METRICS=('total','choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile')


def checked_inputs(human_root,bank_proof,task):
    human_root,bank_proof=map(Path,(human_root,bank_proof));proof=read(bank_proof)
    if (proof['schema']!='robust_wang_full_repeated_bank_v1' or proof['status']!='verified'
            or proof['cohort_sha256']!=sha(human_root/'cohort.json')):
        raise ValueError('Complete independently verified full repeated bank required; subsets are insufficient')
    preserved_rows=[]
    for source in proof['inputs']:
        if source['version']!=1 or sha(source['proof'])!=source['sha256'] or read(source['proof'])['status']!='verified':
            raise ValueError('An independent exact-version native shard proof changed')
        native_proof=read(source['proof'])
        original=next(e for e in native_proof['jobs'] if e['task']==task)
        if ('full_repeated_coverage' not in original or original['status']!='verified'
                or original['ref']!=source['ref'] or original['version']!=source['version']
                or original['evaluation_lock_sha256']!=proof['evaluation_lock_sha256']
                or sha(original['endpoint_path'])!=original['endpoint_sha256']):
            raise ValueError('A full native shard or its locked model differs')
        preserved_rows.extend(r for r in read_endpoints(original['endpoint_path']) if r['phase']=='full_repeated_evaluation')
    entry=next(e for e in proof['jobs'] if e['task']==task)
    if entry['status']!='verified' or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
        raise ValueError('Verified native data changed')
    coverage=entry['full_repeated_coverage'];k=int(task[0]);repeats=coverage['repetitions_per_image']
    if (not 10<=repeats<=20 or coverage['clean_images']!=36*k or coverage['noisy_images']!=180*k
            or coverage['native_data_paths']!=216*k*repeats or coverage['fresh_native_seed']==1729):
        raise ValueError('Complete clean/noisy coverage with fresh native repetitions required')
    human=load_rows(human_root,task)
    if len(human)!=3600*k or len({r['subject_id'] for r in human})!=20:
        raise ValueError('All20 subjects and full10800/14400 valid observations required')
    labels={r['source_id']:r['true_label_vision'] for r in human}
    expected={(r['source_id'],float(r['noise_level'])) for r in human}|{(s,0.) for s in labels}
    rows=read_endpoints(entry['endpoint_path']);counts=Counter();streams=defaultdict(set);paths=set();seen=set()
    for row in rows:
        key=row['source_id'],float(row['noise_level']);path=row['physical_native_path']
        image_repeat=key+(row['repeat'],)
        if (key not in expected or row['label']!=labels[row['source_id']] or row['task']!=task
                or not 0<=row['repeat']<repeats or image_repeat in seen
                or row['candidate']!=entry['locked_candidate']['id'] or row['setting']!=entry['locked_candidate']
                or row['threshold_hz']!=entry['decision_readout']['threshold_hz']
                or row['readout_gate_fraction']!=entry['decision_readout']['gate_fraction']):
            raise ValueError('Image, class, repetition or locked-model identity differs')
        native=(path['ref'],path['version'],path['batch'],path['slot'],path['seed'])
        stream=path['seed'],path['slot']
        if (path['version']!=1 or path['seed']!=coverage['fresh_native_seed'] or path['seed']!=row['native_seed']
                or not 0<=path['slot']<20 or path['slot']!=row['slot'] or path['batch']!=row['batch']
                or row['expected_slot']!=row['slot'] or native in paths or stream in streams[key]):
            raise ValueError('A native stream or a readout view was reused as a repetition')
        counts[key]+=1;seen.add(image_repeat);streams[key].add(stream);paths.add(native)
    if set(counts)!=expected or set(counts.values())!={repeats} or len(paths)!=coverage['native_data_paths']:
        raise ValueError('Full native stimulus coverage is incomplete')
    if (len(preserved_rows)!=len(rows) or
            {fingerprint(r) for r in preserved_rows}!={fingerprint(r) for r in rows}):
        raise ValueError('Merged responses differ from the independently verified original native shards')
    return proof,entry,human,[r for r in rows if r['noise_level']>0]


def fit_task(human_root,bank_proof,task,output,benchmark,*,seconds=2700,role='reference',reference_fit=None):
    human_root,bank_proof,output,benchmark=map(Path,(human_root,bank_proof,output,benchmark))
    if not 0<seconds<=2700:raise ValueError('Keep the local stage within its45minute task budget')
    if output.exists():raise FileExistsError('Keep each complete-data fit attempt immutable')
    proof,entry,human,native=checked_inputs(human_root,bank_proof,task)
    setting=entry['locked_candidate'];h=entry['decision_readout']['threshold_hz'];k=int(task[0])
    kinds=entry['allowed_confidence']
    if len(kinds)!=1 or kinds[0] not in ('parametric','histogram'):raise ValueError('One preselected confidence family required')
    if role=='reference' and ExtendedCircuit.from_dict(setting['circuit'])!=ExtendedCircuit():
        raise ValueError('Original-circuit reference may not change recurrent dynamics')
    if role=='candidate' and reference_fit is None:raise ValueError('A complete same-protocol reference fit is required')
    output.mkdir(parents=True);started=time.monotonic();deadline=started+seconds
    def stamp(phase,**detail):
        value=dict(status='running',task=task,phase=phase,elapsed_seconds=time.monotonic()-started,
            remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(output/'progress.json',value);print('REPEATED_CPU '+json.dumps(value,separators=(',',':')),flush=True)
    if not entry['threshold_eligibility'][setting['id']][str(h)]:
        result=dict(status='ineligible_background_crossing',task=task,goal_achieved=False)
        write(output/'result.json',result);write(output/'progress.json',result);return result
    mapping={kind:folds(human,kind) for kind in ('source','subject')}
    binding=dict(cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        bank_sha256=sha(bank_proof),endpoint_sha256=entry['endpoint_sha256'],folds=mapping,
        observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),
        calibration_sha256=sha(ROOT/'behavioral/research/calibration.py'),
        exact_quantile_backend_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),
        pipeline_sha256=sha(Path(__file__)),model_lock=proof['evaluation_lock_sha256'],
        readout_and_confidence_preselected=True,threshold_hz=h,confidence_kind=kinds[0])
    protocol=dict(schema='pooled_internal_cv_v1',binding=binding,subjects=20,
        full_human_trials=len(human),covered_human_trials=len(human),source_fraction=1.,
        covered_sources=len(mapping['source']),former_holdouts_reused=True,independent_final_test=False)
    write(output/'cv_protocol.json',protocol)
    write(output/'refined/cv_protocol.json',protocol)
    case=dict(setting=setting,threshold_hz=h,confidence=kinds[0],folds=[])
    nulls=[]
    for grouping,groups in mapping.items():
        field='source_id' if grouping=='source' else 'subject_id'
        for fold in range(5):
            if time.monotonic()>=deadline:raise TimeoutError('Completed repeated CV folds are retained')
            train=[r for r in human if groups[r[field]]!=fold];held=[r for r in human if groups[r[field]]==fold]
            nf=[r for r in native if groups[r['source_id']]!=fold] if grouping=='source' else native
            nv=[r for r in native if groups[r['source_id']]==fold] if grouping=='source' else native
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            record=dict(grouping=grouping,fold=fold,training_trials=len(train),validation_trials=len(held),
                input_sha256=fingerprint(dict(binding=binding,grouping=grouping,fold=fold)))
            stamp('fixed_model_observation_cv',grouping=grouping,fold=fold)
            calibrated=fast_observation.fit(target,make_native(nf,k),kinds[0],refine=True,deadline=deadline,
                progress=lambda detail:stamp('fixed_model_observation_cv',grouping=grouping,fold=fold,**detail))
            record.update(status=calibrated['status'],calibration=calibrated)
            if calibrated['status']=='converged':record['validation']=fast_observation.score(validation,make_native(nv,k),calibrated)
            write(output/'refined/folds'/f'{grouping}_{fold}.json',record)
            case['folds'].append(record)
            write(output/'refined/cases_partial.json',dict(binding=binding,cases=[case]))
            null=null_loss(validation,fit_null(train));null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2
            nulls.append(dict(grouping=grouping,fold=fold,score=null))
    if any(r['status']!='converged' for r in case['folds']):
        result=dict(status='incomplete_or_nonconverged',task=task,goal_achieved=False,coverage=protocol)
        write(output/'result.json',result)
        write(output/'progress.json',dict(status='needs_review',task=task,phase='nonconverged_observation_folds',goal_complete=False))
        return result
    case.update(status='converged',aggregate={m:float(np.mean([r['validation'][m] for r in case['folds']])) for m in METRICS})
    write(output/'refined/comparison.json',dict(schema='pooled_neural_bank_cv_v1',status='complete',task=task,
        binding=binding,cases=[case],calibration_status='converged',independent_final_test=False))
    selected={key:case[key] for key in ('setting','threshold_hz','confidence','aggregate')}
    null={m:float(np.mean([r['score'][m] for r in nulls])) for m in METRICS}
    limits=read(benchmark)['thresholds_95'];within={m:case['aggregate'][m]<=limits[m]
        for m in ('choice_jsd','time_quantile','confidence_quantile')}
    comparator=None
    if reference_fit is not None:
        reference_fit=Path(reference_fit);reference=read(reference_fit)
        if reference['status']!='complete' or reference['task']!=task:raise ValueError('Complete reference calibration required')
        for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256','exact_quantile_backend_sha256'):
            if reference['coverage']['binding'][key]!=binding[key]:raise ValueError('Reference human/objective protocol differs')
        comparator=dict(path=str(reference_fit.resolve()),sha256=sha(reference_fit),aggregate=reference['selected']['aggregate'])
    result=dict(schema='fixed_repeated_human_fit_v1',status='complete',task=task,model_role=role,
        selected=selected,bank_sha256=sha(bank_proof),coverage=protocol,within_human_bounds=within,
        noise_only_null=dict(aggregate=null,folds=nulls),reference_comparator=comparator,
        better_than_null=case['aggregate']['total']<null['total'],
        better_than_original=None if comparator is None else case['aggregate']['total']<comparator['aggregate']['total'],
        registered_human_bounds=limits,benchmark_sha256=sha(benchmark),native=neural_summary(native,k),
        initial_criteria_met=False,goal_achieved=False,independent_final_test=False,
        interpretation='Summary matching of the same20 subjects, not an exact image likelihood or a fresh population test. Neural latency is not a human timer. Three-class robust and four-class historical SNN weights have different training histories.',
        remaining='Matched reference/candidate evidence, held-out confidence relationships and separate human/native uncertainty remain required.')
    result['initial_criteria_met']=bool(role=='candidate' and all(within.values()) and result['better_than_null'] and result['better_than_original'])
    stamp('all20_observation_refit')
    target=make_target(human,k);n=make_native(native,k)
    calibration=fast_observation.fit(target,n,kinds[0],refine=True,deadline=deadline,
        progress=lambda detail:stamp('all20_observation_refit',**detail))
    pooled=dict(schema='selected_intrinsic_pooled_refit_v1',status=calibration['status'],task=task,
        selected=selected,human_trials=len(human),full_human_trials=len(human),subjects=20,native_paths=len(native),
        calibration=calibration,binding=binding,independent_final_test=False,not_cross_validated_fit=True)
    if calibration['status']=='converged':
        details,values=descriptive(human,n,calibration);pooled.update(diagnostics=details,pooled_training_score=fast_observation.score(target,n,calibration))
        path=output/'observation_predictions.npz';np.savez_compressed(path,**values,valid_native_indices=n.valid_indices)
        pooled['predictions']=dict(path=str(path.resolve()),sha256=sha(path),units=dict(DT='seconds',RT='seconds',C='0_to_100'))
    write(output/'pooled_refit.json',pooled)
    result['pooled_refit']=dict(status=pooled['status'],path=str((output/'pooled_refit.json').resolve()),human_trials=len(human))
    result['all20_refit_complete']=pooled['status']=='converged'
    result['wall_seconds']=time.monotonic()-started;write(output/'result.json',result)
    write(output/'progress.json',dict(status='complete' if result['all20_refit_complete'] else 'needs_pooled_refit',task=task,
        phase='full_repeated_observation_fit',wall_seconds=result['wall_seconds'],goal_complete=False))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','bank-proof','output','benchmark'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--task',choices=('3class','4class'),required=True)
    parser.add_argument('--role',choices=('reference','candidate'),default='reference')
    parser.add_argument('--reference-fit',type=Path)
    parser.add_argument('--seconds',type=float,default=2700)
    args=parser.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=args.seconds):
            result=fit_task(args.human_root,args.bank_proof,args.task,args.output,args.benchmark,
                seconds=args.seconds,role=args.role,reference_fit=args.reference_fit)
    except Exception as exc:
        if not isinstance(exc,FileExistsError):
            write(args.output/'progress.json',dict(status='failed_or_incomplete',task=args.task,error=type(exc).__name__+': '+str(exc)))
        raise
    print({'status':result['status'],'task':args.task,'initial_criteria_met':result.get('initial_criteria_met')})
