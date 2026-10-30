"""Separate human, source and native-stream uncertainty of saved internal CV.

This conditional resampling holds all observation fits and model choices fixed.
It does not measure parameter-selection uncertainty or establish equivalence by
nonsignificance. It needs complete real R10 data, never a partial native shard.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native,summary_distance
from behavioral.pilot.comparison import fit_null,null_loss
from behavioral.research.fast_observation import predicted_quantiles,score
from behavioral.research.native_resampling import NativeResamplingLayout,stratified_counts
from tools.fit_repeated_wang_humans import checked_inputs,METRICS

MODES=('human_subjects','native_streams','stimulus_sources','joint_subject_source_stream')


def load_model(human_root,fit_root,bank_proof,task):
    fit_root,bank_proof=map(Path,(fit_root,bank_proof));result=read(fit_root/'result.json')
    if (result['schema']!='fixed_repeated_human_fit_v1' or result['status']!='complete'
            or result['task']!=task or result['bank_sha256']!=sha(bank_proof)):
        raise ValueError('Complete fixed-model repeated internal CV required')
    _,entry,human,rows=checked_inputs(human_root,bank_proof,task)
    cv=read(fit_root/'refined/comparison.json');binding=cv['binding']
    for key,name in [('cohort_sha256','cohort.json'),('trials_sha256','trials.csv')]:
        if binding[key]!=sha(Path(human_root)/name):raise ValueError('Human inputs changed')
    for key,name in [('observation_sha256','behavioral/pilot/observation.py'),
        ('calibration_sha256','behavioral/research/calibration.py'),
        ('exact_quantile_backend_sha256','behavioral/research/fast_observation.py')]:
        if binding[key]!=sha(ROOT/name):raise ValueError('Saved numerical model changed')
    cases=[c for c in cv['cases'] if c.get('status')=='converged' and all(
        c[key]==result['selected'][key] for key in ('setting','threshold_hz','confidence','aggregate'))]
    if len(cases)!=1:raise ValueError('Exactly the saved selected CV case is required')
    records={(f['grouping'],f['fold']):f for f in cases[0]['folds']}
    if (len(cases[0]['folds'])!=10 or set(records)!={(kind,i) for kind in ('source','subject') for i in range(5)}
            or any(r['status']!='converged' or r['calibration']['status']!='converged' for r in records.values())):
        raise ValueError('Ten real converged held-out calibrations required')
    return dict(result=result,binding=binding,entry=entry,human=human,rows=rows,
        layout=NativeResamplingLayout(rows,int(task[0])),records=records,
        inputs=dict(fit_result=str((fit_root/'result.json').resolve()),fit_sha256=sha(fit_root/'result.json'),
            cv_sha256=sha(fit_root/'refined/comparison.json'),bank=str(bank_proof.resolve()),bank_sha256=sha(bank_proof)))


def contexts(models,k):
    first=models['model'];human=first['human'];maps=first['binding']['folds'];out=[]
    for name,model in models.items():
        for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256','exact_quantile_backend_sha256'):
            if model['binding'][key]!=first['binding'][key]:raise ValueError('Compared human/model protocols differ')
    central={name:[] for name in models};null_scores=[]
    for kind,mapping in maps.items():
        field='source_id' if kind=='source' else 'subject_id'
        for fold in range(5):
            train=[r for r in human if mapping[r[field]]!=fold]
            hi=[i for i,r in enumerate(human) if mapping[r[field]]==fold]
            norms=make_target(train,k).norms;target=make_target([human[i] for i in hi],k,norms)
            case=dict(key=(kind,fold),human_indices=hi,target=target,norms=norms,null=fit_null(train),models={})
            null=null_loss(target,case['null']);null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2;null_scores.append(null)
            for name,model in models.items():
                ni=[i for i,r in enumerate(model['rows']) if kind!='source' or mapping[r['source_id']]==fold]
                native=make_native([model['rows'][i] for i in ni],k)
                record=model['records'][kind,fold];calibration=record['calibration']
                current=score(target,native,calibration)
                if any(abs(current[m]-record['validation'][m])>1e-9 for m in METRICS):
                    raise ValueError('Saved held-out score no longer reconstructs')
                central[name].append(current)
                case['models'][name]=dict(indices=ni,native=native,calibration=calibration,
                    continuous=predicted_quantiles(native,calibration['theta'],calibration['confidence']))
            out.append(case)
    aggregate={name:{m:float(np.mean([r[m] for r in values])) for m in METRICS} for name,values in central.items()}
    aggregate['null']={m:float(np.mean([r[m] for r in null_scores])) for m in METRICS}
    for name,model in models.items():
        if any(abs(aggregate[name][m]-model['result']['selected']['aggregate'][m])>1e-9 for m in METRICS):
            raise ValueError('Central CV aggregate differs from the selected result')
    return out,aggregate


def weighted_humans(rows,source_counts,subject_counts):
    weights=np.array([source_counts[r['source_id']]*subject_counts[r['subject_id']] for r in rows])
    if np.all(weights==1):return rows,False
    return [dict(r,_resample_weight=float(w)) for r,w in zip(rows,weights)],True


def evaluate(models,cases,human,k,source_counts,subject_counts,stream_counts):
    humans,changed_human=weighted_humans(human,source_counts,subject_counts)
    native_rows={};unchanged={}
    for name,model in models.items():
        weights=model['layout'].weights(source_counts,stream_counts[name]);unchanged[name]=bool(np.all(weights==1))
        native_rows[name]=model['rows'] if unchanged[name] else model['layout'].weighted_rows(weights)
    values={name:[] for name in models};values['null']=[]
    for case in cases:
        target=make_target([humans[i] for i in case['human_indices']],k,case['norms']) if changed_human else case['target']
        null=null_loss(target,case['null']);null['time_quantile']=(null['DT_quantile']+null['RT_quantile'])/2;values['null'].append(null)
        for name,model in models.items():
            item=case['models'][name]
            if unchanged[name]:
                n=item['native'];current=summary_distance(target,n.groups,n.matrix,item['continuous'])
                current['time_quantile']=(current['DT_quantile']+current['RT_quantile'])/2
            else:
                n=make_native([native_rows[name][i] for i in item['indices']],k)
                current=score(target,n,item['calibration'])
            values[name].append(current)
    return {name:{m:float(np.mean([r[m] for r in records])) for m in METRICS} for name,records in values.items()}


def run(human_root,fit_root,bank_proof,task,output,*,reference_fit=None,reference_bank=None,
        repetitions=200,seed=0,seconds=2700,resume=False):
    output=Path(output)
    if not 0<seconds<=2700 or repetitions<1:raise ValueError('Positive resamples and at most45minutes/task required')
    if output.exists() and not resume:raise FileExistsError('Keep uncertainty attempts immutable; resume must be explicit')
    if (reference_fit is None)!=(reference_bank is None):raise ValueError('Both reference fit and bank paths are required')
    started=time.monotonic();deadline=started+seconds;k=int(task[0])
    models=dict(model=load_model(human_root,fit_root,bank_proof,task))
    if reference_fit is not None:models['reference']=load_model(human_root,reference_fit,reference_bank,task)
    cases,central=contexts(models,k);first=models['model'];human=first['human'];maps=first['binding']['folds']
    paired=all(first['layout'].paired_with(model['layout']) for model in models.values())
    binding=dict(task=task,repetitions=repetitions,seed=seed,models={n:m['inputs'] for n,m in models.items()},
        source_sha256=sha(Path(__file__)),layout_sha256=sha(ROOT/'behavioral/research/native_resampling.py'),
        scoring_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),modes=MODES)
    identity=fingerprint(binding);output.mkdir(parents=True,exist_ok=True)
    if (output/'binding.json').exists():
        if read(output/'binding.json')['sha256']!=identity:raise ValueError('Saved uncertainty inputs/code changed')
    else:write(output/'binding.json',dict(sha256=identity,binding=binding))
    records=[]
    for mi,mode in enumerate(MODES):
        for rep in range(repetitions):
            path=output/'records'/f'{mode}_{rep:04d}.json'
            if path.exists():
                record=read(path)
                if record['input_sha256']!=identity or record['mode']!=mode or record['rep']!=rep:
                    raise ValueError('A saved resampling record differs')
            elif time.monotonic()<deadline:
                rng=np.random.default_rng(np.random.SeedSequence([seed,mi,rep]))
                source=first['layout'].source_counts(rng,maps['source']) if mode in ('stimulus_sources','joint_subject_source_stream') else dict.fromkeys(first['layout'].source_labels,1)
                subject=stratified_counts(maps['subject'],maps['subject'],rng) if mode in ('human_subjects','joint_subject_source_stream') else dict.fromkeys(maps['subject'],1)
                streams={};redraws={}
                for name,model in models.items():
                    if mode not in ('native_streams','joint_subject_source_stream'):
                        streams[name]=dict.fromkeys(model['layout'].streams,1);redraws[name]=0
                    elif paired and streams:
                        streams[name]=streams['model'];redraws[name]=redraws['model']
                    else:streams[name],redraws[name]=model['layout'].stream_counts(rng)
                values=evaluate(models,cases,human,k,source,subject,streams)
                delta={name:{m:values['model'][m]-values[name][m] for m in METRICS} for name in values if name!='model'}
                record=dict(input_sha256=identity,mode=mode,rep=rep,scores=values,model_minus=delta,
                    effective_subjects=sum(v>0 for v in subject.values()),effective_sources=sum(v>0 for v in source.values()),
                    empty_image_stream_redraws=redraws,new_neural_trials=0)
                write(path,record)
            else:break
            records.append(record)
            write(output/'progress.json',dict(status='running',task=task,phase=mode,
                resamples_done=len(records),resamples_total=len(MODES)*repetitions,
                remaining_seconds=max(0,deadline-time.monotonic())))
        if time.monotonic()>=deadline:break
    summary={}
    def interval(values):
        return dict(mean=float(np.mean(values)),q025=float(np.quantile(values,.025)),median=float(np.median(values)),q975=float(np.quantile(values,.975)))
    for mode in MODES:
        selected=[r for r in records if r['mode']==mode]
        if not selected:continue
        summary[mode]=dict(completed=len(selected),required=repetitions,
            scores={name:{m:interval([r['scores'][name][m] for r in selected]) for m in METRICS} for name in central},
            model_minus={name:{m:interval([r['model_minus'][name][m] for r in selected]) for m in METRICS} for name in central if name!='model'})
    result=dict(schema='fixed_repeated_cv_conditional_uncertainty_v1',status='complete' if len(records)==len(MODES)*repetitions else 'partial',
        task=task,binding=binding,central_cv=central,summary=summary,paired_native_stream_resampling=paired,
        actual_native_paths={n:len(m['rows']) for n,m in models.items()},new_neural_simulations=0,
        conditional_on_saved_model_and_observation_fits=True,selection_and_parameter_refitting_uncertainty_not_measured=True,
        resampling_strata='Class and fixed source fold; fixed subject fold; native clusters keyed by(seed,replica slot), shared across images.',
        normalization='Each resampled image retains its source mass; no source gets extra weight merely because its RNG slots were sampled more often.',
        resampling_does_not_establish_equivalence=True,independent_final_test=False,goal_achieved=False,
        wall_seconds=time.monotonic()-started)
    write(output/'comparison.json',result);write(output/'progress.json',dict(status=result['status'],task=task,phase='conditional_uncertainty',resamples_done=len(records),resamples_total=len(MODES)*repetitions,goal_complete=False))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','fit-root','bank-proof','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--task',choices=('3class','4class'),required=True)
    parser.add_argument('--reference-fit',type=Path);parser.add_argument('--reference-bank',type=Path)
    parser.add_argument('--repetitions',type=int,default=200);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--seconds',type=float,default=2700);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=args.seconds):
        result=run(args.human_root,args.fit_root,args.bank_proof,args.task,args.output,
            reference_fit=args.reference_fit,reference_bank=args.reference_bank,repetitions=args.repetitions,
            seed=args.seed,seconds=args.seconds,resume=args.resume)
    print({'status':result['status'],'task':args.task,'new_neural_simulations':0})
