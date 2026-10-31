"""Paired fresh kernel/reference R10; immutable parent SHA256 22a114a98b23af939251cdc5c109fc6ff591b6accbb6f117a0e6160e4fa67401.
Same resampling and observation/scoring equations; new kernel lineage only.
"""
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
from tools.kernel_sampling_data import checked_subset
from tools.evaluate_kernel_sampling import validate_component
from tools.fit_kernel_humans import load_bank

MODES=('human_subjects','stimulus_sources','native_streams','joint_subject_source_stream')


def stream_pairing(models):
    left,right=(models[name]['layout'] for name in ('reference','candidate'))
    paired=left.paired_with(right)
    if not paired and set(left.streams)&set(right.streams):
        raise ValueError('Partially shared native streams require an explicit covariance model')
    return paired


def load(reference_report,candidate_report,human_root):
    reference_report,candidate_report,human_root=map(Path,(reference_report,candidate_report,human_root))
    reports={'reference':read(reference_report),'candidate':read(candidate_report)}
    locks={r['inputs']['lock_sha256'] for r in reports.values()}
    if len(locks)!=1:raise ValueError('The two kernel models use different observation/model locks')
    lock_path=Path(reports['reference']['inputs']['lock']);lock=read(lock_path);task=lock['task'];k=int(task[0])
    if sha(lock_path)!=next(iter(locks)) or sha(human_root/'cohort.json')!=lock['cohort_sha256'] or sha(human_root/'trials.csv')!=lock['trials_sha256']:
        raise ValueError('Locked model/cohort/observations changed')
    _,human,_,_,_=load_bank(lock['bank'],human_root)
    if fingerprint(human)!=lock['training_rows_sha256']:raise ValueError('Covered human rows changed')
    expected={(r['source_id'],r['noise_level'],r['true_label_vision']) for r in human}
    models={};central={};target=make_target(human,k)
    for name,component in [('reference','reference'),('candidate','selected')]:
        r=reports[name]
        if (r['schema']!='frozen_observer_fresh_native_sampling_v1' or r['status']!='verified_without_refitting'
                or r['component']!=component or r['observation_parameters_changed'] or r['optimized_fits']!=0
                or r['inputs']['code_sha256']!=sha(ROOT/'tools/evaluate_kernel_sampling.py')
                or sha(r['inputs']['bank'])!=r['inputs']['bank_sha256']):
            raise ValueError('Unchanged frozen-observer kernel evaluation required')
        proof,entry,rows=checked_subset(r['inputs']['bank'],task)
        part=validate_component(lock,entry,component,sha(lock_path),proof['evaluation_lock_sha256'])
        if ({(x['source_id'],x['noise_level'],x['label']) for x in rows}!=expected or len(rows)!=len(expected)*10):
            raise ValueError('Both models require ten native paths on the identical full locked subset')
        layout=NativeResamplingLayout(rows,k)
        models[name]=dict(rows=rows,calibration=part['calibration'],layout=layout)
        central[name]=score(target,make_native(rows,k),part['calibration'])
        if any(abs(central[name][m]-r['fresh_native_score'][m])>1e-9 for m in METRICS):
            raise ValueError('Frozen kernel score did not reproduce')
    if not stream_pairing(models):raise ValueError('This prespecified kernel confirmation requires paired native streams')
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
