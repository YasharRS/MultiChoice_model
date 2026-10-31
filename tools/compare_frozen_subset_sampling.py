"""Compare R10 connector pipelines on identical noisy images, without refitting.

The observers were calibrated on these pooled20 observations. This diagnoses
sampling stability and bias, not held-out predictive fit or final acceptance.
Native streams are resampled independently unless their real layouts match.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native
from behavioral.pilot.comparison import neural_summary
from behavioral.research.fast_observation import score
from behavioral.research.native_resampling import NativeResamplingLayout,stratified_counts
from behavioral.research.selected_report import descriptive
from tools.fit_repeated_wang_humans import checked_inputs,METRICS
from tools.fit_paired_wang_subset import checked_subset
from tools.evaluate_locked_wang_sampling import validate_component

MODES=('human_subjects','stimulus_sources','native_streams','joint_subject_source_stream')


def stream_pairing(models):
    left,right=(models[name]['layout'] for name in ('reference','candidate'))
    paired=left.paired_with(right)
    if not paired and set(left.streams)&set(right.streams):
        raise ValueError('Partially shared native streams require an explicit covariance model')
    return paired


def load(reference_report,candidate_report,human_root):
    reference_report,candidate_report,human_root=map(Path,(reference_report,candidate_report,human_root))
    ref,alt=read(reference_report),read(candidate_report)
    if (ref['schema']!='physically_equivalent_reference_subset_v1' or ref['status']!='verified_without_refitting'
            or alt['schema']!='frozen_observer_fresh_native_sampling_v1' or alt['status']!='verified_without_refitting'
            or sha(ref['deployment_lock'])!=ref['deployment_lock_sha256']
            or alt['inputs']['lock_sha256']!=ref['deployment_lock_sha256']
            or sha(ref['full_reference'])!=ref['full_reference_sha256']
            or ref['code_sha256']!=sha(ROOT/'tools/prepare_existing_reference_subset.py')
            or alt['inputs']['code_sha256']!=sha(ROOT/'tools/evaluate_locked_wang_sampling.py')):
        raise ValueError('Unchanged independently verified reference and alternative reports required')
    lock=read(ref['deployment_lock']);task=lock['task'];k=int(task[0]);sources=set(ref['source_ids'])
    if sha(human_root/'cohort.json')!=lock['cohort_sha256'] or sha(human_root/'trials.csv')!=lock['trials_sha256']:
        raise ValueError('Locked human cohort or observations changed')
    _,_,all_human,full_rows=checked_inputs(human_root,ref['full_reference'],task)
    reference=[r for r in full_rows if r['source_id'] in sources];human=[r for r in all_human if r['source_id'] in sources]
    if (sha(ref['endpoint_path'])!=ref['endpoint_sha256'] or read_endpoints(ref['endpoint_path'])!=reference
            or fingerprint(human)!=lock['training_rows_sha256']):raise ValueError('Reused original native paths or covered humans changed')
    if sha(alt['inputs']['bank'])!=alt['inputs']['bank_sha256']:raise ValueError('Alternative merged proof changed')
    proof,entry,candidate=checked_subset(alt['inputs']['bank'],task)
    part=validate_component(lock,entry,alt['component'],ref['deployment_lock_sha256'],proof['evaluation_lock_sha256'])
    if ref['observation']!=lock['calibrations']['reference'] or alt['physical_model']!=part['view']['setting']:
        raise ValueError('Frozen comparison component changed')
    expected={(r['source_id'],r['noise_level'],r['true_label_vision']) for r in human}
    for rows in (reference,candidate):
        if {(r['source_id'],r['noise_level'],r['label']) for r in rows}!=expected or len(rows)!=len(expected)*10:
            raise ValueError('Both models need the same sources, five noises and10 real paths/image')
    models={name:dict(rows=rows,calibration=cal,layout=NativeResamplingLayout(rows,k)) for name,rows,cal in
            [('reference',reference,lock['calibrations']['reference']['calibration']),('candidate',candidate,part['calibration'])]}
    stream_pairing(models)
    target=make_target(human,k);central={name:score(target,make_native(m['rows'],k),m['calibration']) for name,m in models.items()}
    for name,cached in [('reference',ref['frozen_R10_score']),('candidate',alt['fresh_native_score'])]:
        if any(abs(central[name][m]-cached[m])>1e-9 for m in METRICS):raise ValueError('Saved frozen-observer score no longer reconstructs')
    return lock,human,models,central


def resampled_scores(human,models,k,mode,seed,rep,norms):
    if mode not in MODES:raise ValueError('Unknown crossed resampling mode')
    rng=np.random.default_rng(np.random.SeedSequence([seed,MODES.index(mode),rep]));first=models['reference']['layout']
    sources=first.source_counts(rng) if mode in ('stimulus_sources','joint_subject_source_stream') else dict.fromkeys(first.source_labels,1)
    subjects={r['subject_id'] for r in human}
    subject=stratified_counts(subjects,dict.fromkeys(subjects,0),rng) if mode in ('human_subjects','joint_subject_source_stream') else dict.fromkeys(subjects,1)
    h=[dict(r,_resample_weight=float(sources[r['source_id']]*subject[r['subject_id']])) for r in human]
    target=make_target(h,k,norms);paired=stream_pairing(models);streams={};values={}
    for name,model in models.items():
        layout=model['layout']
        if mode not in ('native_streams','joint_subject_source_stream'):stream=dict.fromkeys(layout.streams,1)
        elif paired and streams:stream=streams['reference']
        else:stream,_=layout.stream_counts(rng)
        streams[name]=stream;weighted=layout.weighted_rows(layout.weights(sources,stream))
        measured=score(target,make_native(weighted,k),model['calibration']);values[name]={m:float(measured[m]) for m in METRICS}
    return dict(scores=values,candidate_minus_reference={m:values['candidate'][m]-values['reference'][m] for m in METRICS},
                paired_native_streams=paired,new_neural_trials=0)


def run(reference_report,candidate_report,human_root,output,*,repetitions=200,seed=0,seconds=2700,resume=False):
    reference_report,candidate_report,human_root,output=map(lambda p:Path(p).resolve(),(reference_report,candidate_report,human_root,output))
    if output.exists() and not resume:raise FileExistsError('Preserve each comparison; resume is explicit')
    if not 0<seconds<=2700 or repetitions<1:raise ValueError('Positive repetitions and at most45minutes required')
    started=time.monotonic();deadline=started+seconds;lock,human,models,central=load(reference_report,candidate_report,human_root);k=int(lock['task'][0])
    binding=dict(reference=str(reference_report),reference_sha256=sha(reference_report),candidate=str(candidate_report),candidate_sha256=sha(candidate_report),
        cohort_sha256=lock['cohort_sha256'],trials_sha256=lock['trials_sha256'],repetitions=repetitions,seed=seed,
        code_sha256=sha(__file__),scoring_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),
        layout_sha256=sha(ROOT/'behavioral/research/native_resampling.py'),norms=make_target(human,k).norms)
    identity=fingerprint(binding);output.mkdir(parents=True,exist_ok=True)
    if (output/'binding.json').exists():
        if read(output/'binding.json')['sha256']!=identity:raise ValueError('Comparison source/code/bindings changed')
    else:write(output/'binding.json',dict(sha256=identity,binding=binding))
    central={name:{m:float(v[m]) for m in METRICS} for name,v in central.items()}
    details={}
    for name,model in models.items():
        description,_=descriptive(human,make_native(model['rows'],k),model['calibration'])
        details[name]=dict(neural_by_noise=neural_summary(model['rows'],k),behavioral=description)
    write(output/'point_comparison.json',dict(status='verified_frozen_observers',central=central,
        candidate_minus_reference={m:central['candidate'][m]-central['reference'][m] for m in METRICS},details=details,
        pooled_reproduction_not_new_human_validation=True,new_fits=0,new_neural_trials=0,goal_complete=False))
    records=[]
    for mode in MODES:
        for rep in range(repetitions):
            path=output/'records'/f'{mode}_{rep:04d}.json'
            if path.exists():
                record=read(path)
                if record['input_sha256']!=identity or record['mode']!=mode or record['rep']!=rep:raise ValueError('Resampling record identity changed')
            elif time.monotonic()<deadline:
                values=resampled_scores(human,models,k,mode,seed,rep,binding['norms'])
                record=dict(input_sha256=identity,mode=mode,rep=rep,**values);write(path,record)
            else:break
            records.append(record);write(output/'progress.json',dict(status='running',task=lock['task'],phase=mode,
                done=len(records),total=len(MODES)*repetitions,remaining_seconds=max(0,deadline-time.monotonic())))
        if time.monotonic()>=deadline:break
    def interval(values):
        return dict(median=float(np.median(values)),q025=float(np.quantile(values,.025)),q975=float(np.quantile(values,.975)))
    intervals={mode:{m:interval([r['candidate_minus_reference'][m] for r in records if r['mode']==mode]) for m in METRICS}
               for mode in MODES if any(r['mode']==mode for r in records)}
    result=dict(schema='frozen_subset_sampling_comparison_v1',status='complete' if len(records)==len(MODES)*repetitions else 'partial',task=lock['task'],
        binding=binding,central=central,candidate_minus_reference={m:central['candidate'][m]-central['reference'][m] for m in METRICS},
        conditional_difference_intervals=intervals,resamples_completed=len(records),resamples_required=len(MODES)*repetitions,
        paired_native_streams=models['reference']['layout'].paired_with(models['candidate']['layout']),
        uncertainty_scope='Crossed subjects, class-balanced sources retaining all5noise variants, and real(seed,replica-slot) streams. Fixed fitted observers and model choices.',
        full_stimulus_evaluation=False,pooled_reproduction_not_new_human_validation=True,selection_uncertainty_not_measured=True,
        new_optimized_fits=0,new_neural_trials=0,formal_human_fit_acceptance=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'comparison.json',result);write(output/'progress.json',dict(status=result['status'],task=lock['task'],phase='sampling_comparison_complete',done=len(records),total=len(MODES)*repetitions));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference-report','candidate-report','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--repetitions',type=int,default=200);p.add_argument('--seed',type=int,default=0);p.add_argument('--seconds',type=float,default=2700);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.reference_report,a.candidate_report,a.human_root,a.output,repetitions=a.repetitions,seed=a.seed,seconds=a.seconds,resume=a.resume)
    print(json.dumps({k:r[k] for k in ('status','task','central','candidate_minus_reference','paired_native_streams')}))
