"""Nested confidence-family comparison with the parent neural/time paths fixed.

Saved H0, newly coordinate-refitted H0, and H0/H1 nested selection are reported
separately. An optimizer change is therefore not attributed to a new feature.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.observation import make_target,make_native,moments
from behavioral.research.study import folds
from behavioral.research import fast_observation,timed_confidence
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import mean_scores,METRICS


def load_parent(parent_fit,parent_review,human_root):
    parent_fit,parent_review,human_root=map(Path,(parent_fit,parent_review,human_root))
    result=read(parent_fit/'result.json');review=read(parent_review);b=result['binding']
    if review['status']!='verified' or result['status']!='complete':raise ValueError('A complete independently reviewed parent fit is required')
    kind=result['schema']
    if kind=='nested_subset_R10_dwell_fit_v1':
        if review['fit_sha256']!=sha(parent_fit/'result.json') or review['review_code_sha256']!=sha(ROOT/'tools/review_subset_sustained_humans.py'):
            raise ValueError('Reviewed R10 readout source changed')
        if b['code_sha256']!=sha(ROOT/'tools/fit_subset_sustained_humans.py'):raise ValueError('Parent R10 fitting source changed')
        from tools.fit_subset_sustained_humans import load_bank
        m,views,human,native,controls,_,coverage=load_bank(b['bank'],b['baseline_review'],human_root)
        records=[dict(grouping=r['grouping'],fold=r['fold'],view=r['selected_view'],
            calibration=r['calibration'],confidence=r['selected_confidence'],validation=r['validation']) for r in result['folds']]
    elif kind=='nested_matched_coupling_human_fit_v1':
        if (review['proof']['fit_result_sha256']!=sha(parent_fit/'result.json')
                or review['proof']['code_sha256']!=sha(ROOT/'tools/review_coupling_humans.py')
                or b['code_sha256']!=sha(ROOT/'tools/fit_coupling_humans.py')):
            raise ValueError('Reviewed R1 parent source changed')
        from tools.fit_coupling_humans import load_bank
        m,human,native,controls,coverage=load_bank(b['bank'],human_root);views=m['views']
        records=[dict(grouping=r['grouping'],fold=r['fold'],**{key:r['models']['selected'][key] for key in ('view','calibration','confidence','validation')}) for r in result['folds']]
    else:raise ValueError('Unknown independently reviewed parent fit type')
    if (len(records)!=10 or {(r['grouping'],r['fold']) for r in records}!={(g,f) for g in ('source','subject') for f in range(5)}
            or any(r['calibration']['status']!='converged' for r in records)
            or b['folds']!={g:folds(human,g) for g in ('source','subject')}):
        raise ValueError('Ten converged, aligned parent outer folds required')
    if b['cohort_sha256']!=sha(human_root/'cohort.json') or b['trials_sha256']!=sha(human_root/'trials.csv'):
        raise ValueError('Human cohort or observations changed')
    return m,views,human,native,records,coverage


def pick(records,allowed):
    valid=[r for r in records if r['kind'] in allowed and r['status']=='valid']
    if not valid:raise ValueError('No valid TRAIN confidence comparison')
    low=min(r['aggregate']['total'] for r in valid)
    return min((r for r in valid if r['aggregate']['total']<=low+.001),key=lambda r:timed_confidence.KINDS.index(r['kind']))


def choose_training(human,native,k,grouping,deadline,stamp):
    mapping=folds(human,grouping,n=3);records=[]
    for kind in timed_confidence.KINDS:
        record=dict(kind=kind,status='valid',folds=[]);scores=[]
        for fold in range(3):
            if time.monotonic()>=deadline:raise TimeoutError('Nested confidence selection budget')
            train,nf=partition(human,native,grouping,mapping,fold,False);held,nv=partition(human,native,grouping,mapping,fold,True)
            target=make_target(train,k);validation=make_target(held,k,target.norms);n=make_native(nf,k)
            base=moments(target,n)
            cal=timed_confidence.fit(target,n,kind,base,deadline=deadline,
                progress=lambda detail:stamp('inner_confidence_calibration',confidence=kind,inner_fold=fold,**detail))
            part=dict(fold=fold,status=cal['status'],calibration=cal)
            if cal['status'] in timed_confidence.VALID:
                part['validation']=timed_confidence.score(validation,make_native(nv,k),cal);scores.append(part['validation'])
            else:record['status']='ineligible_or_failed'
            record['folds'].append(part)
        if record['status']=='valid':record['aggregate']=mean_scores(scores)
        records.append(record)
    return dict(candidates=records,selected_kind=pick(records,timed_confidence.KINDS)['kind'],
        gap_refit_kind=pick(records,('parametric','histogram'))['kind'],inner_folds=mapping,
        training_rows_sha256=fingerprint(human),native_training_sha256=fingerprint(native),
        rule='Three inner TRAIN folds; converged confidence coordinates or deterministic TRAIN histogram; original families win total-loss ties within.001',
        inner_time_parameters='TRAIN moments shared by competing confidence families; no held-out time reports enter fitting')


def run(parent_fit,parent_review,human_root,extension_protocol,output,*,seconds=2700):
    parent_fit,parent_review,human_root,extension_protocol,output=map(lambda p:Path(p).resolve(),(parent_fit,parent_review,human_root,extension_protocol,output))
    if output.exists():raise FileExistsError('Preserve every confidence comparison')
    if not 0<seconds<=2700:raise ValueError('At most45minutes per task')
    start=time.monotonic();deadline=start+seconds
    protocol=read(extension_protocol)
    if (protocol['schema']!='confidence_hypotheses_registered_before_next_fit_v1'
            or protocol['hypotheses'][1]['id']!='H1_gap_and_neural_time'
            or protocol['hypotheses'][1]['extra_bounds']!={'bT':[0,5]}):raise ValueError('Registered H1 confidence hypothesis required')
    m,views,human,native,parents,coverage=load_parent(parent_fit,parent_review,human_root);k=int(m['task'][0])
    groups={g:folds(human,g) for g in ('source','subject')}
    binding=dict(parent_fit=str(parent_fit),parent_fit_sha256=sha(parent_fit/'result.json'),parent_review=str(parent_review),parent_review_sha256=sha(parent_review),
        extension_protocol=str(extension_protocol),extension_protocol_sha256=sha(extension_protocol),human_root=str(human_root),
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),folds=groups,
        code_sha256=sha(__file__),confidence_module_sha256=sha(ROOT/'behavioral/research/timed_confidence.py'),
        scoring_sha256=sha(ROOT/'behavioral/research/fast_observation.py'),observation_sha256=sha(ROOT/'behavioral/pilot/observation.py'),
        histogram_sha256=sha(ROOT/'behavioral/research/calibration.py'),confidence_kinds=list(timed_confidence.KINDS),
        coverage=coverage,physical_neural_and_time_parameters_fixed=True)
    output.mkdir(parents=True);write(output/'protocol.json',binding);records=[]
    def stamp(phase,**detail):
        value=dict(status='running',task=m['task'],phase=phase,elapsed_seconds=time.monotonic()-start,
            remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        write(output/'progress.json',value);print('TIMED_CONFIDENCE '+json.dumps(value),flush=True)
    for parent in parents:
        grouping,fold,v=parent['grouping'],parent['fold'],parent['view'];folder=output/f'{grouping}_{fold}';mapping=groups[grouping]
        train,nf=partition(human,native[v],grouping,mapping,fold,False);held,nv=partition(human,native[v],grouping,mapping,fold,True)
        target=make_target(train,k);validation=make_target(held,k,target.norms);n=make_native(nf,k);test=make_native(nv,k)
        replay=fast_observation.score(validation,test,parent['calibration'])
        if any(abs(replay[q]-parent['validation'][q])>1e-9 for q in METRICS):raise ValueError('Parent held-out model no longer reconstructs')
        emit=lambda phase,**detail:stamp(phase,grouping=grouping,fold=fold,**detail)
        selection=choose_training(train,nf,k,grouping,deadline,emit);write(folder/'selection.json',selection)
        record=dict(grouping=grouping,fold=fold,view=v,view_spec=views[v],selection_sha256=sha(folder/'selection.json'),
            training_rows_sha256=fingerprint(train),heldout_rows_sha256=fingerprint(held),parent=parent,models={},status='converged')
        cache={}
        for name,kind in [('gap_refit',selection['gap_refit_kind']),('selected',selection['selected_kind'])]:
            if kind not in cache:
                cache[kind]=timed_confidence.fit(target,n,kind,parent['calibration']['theta'],deadline=deadline,
                    progress=lambda detail:emit('outer_confidence_calibration',model=name,confidence=kind,**detail))
            cal=cache[kind];part=dict(status=cal['status'],confidence=kind,calibration=cal)
            if cal['status'] in timed_confidence.VALID:
                part['validation']=timed_confidence.score(validation,test,cal)
                if any(abs(part['validation'][q]-replay[q])>1e-9 for q in ('choice_jsd','DT_quantile','RT_quantile','time_quantile')):
                    raise ValueError('Confidence refitting changed choices or reported times')
            else:record['status']='incomplete_or_nonconverged'
            record['models'][name]=part;write(folder/'partial.json',record)
        records.append(record);write(folder/'result.json',record);write(output/'partial.json',dict(status='partial',binding=binding,folds=records))
    complete=len(records)==10 and all(r['status']=='converged' for r in records)
    result=dict(schema='nested_fixed_neural_timed_confidence_fit_v1',status='complete' if complete else 'incomplete_or_nonconverged',task=m['task'],
        binding=binding,folds=records,goal_complete=False,full_stimulus_evaluation=False,formal_human_fit_acceptance=False,
        new_neural_trials=0,choices_and_time_reports_unchanged=True,
        interpretation='Conditional confidence calibration; parent input/readout selection remains locked from earlier outer TRAIN. Not an independent end-to-end test.',wall_seconds=time.monotonic()-start)
    if complete:
        result['aggregate']={'reference':mean_scores([r['parent']['validation'] for r in records]),
            **{name:mean_scores([r['models'][name]['validation'] for r in records]) for name in ('gap_refit','selected')}}
        result['selected_minus_reference']={q:result['aggregate']['selected'][q]-result['aggregate']['reference'][q] for q in METRICS}
        result['selected_minus_gap_refit']={q:result['aggregate']['selected'][q]-result['aggregate']['gap_refit'][q] for q in METRICS}
    write(output/'result.json',result);stamp('complete' if complete else 'incomplete_or_nonconverged');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parent-fit','parent-review','human-root','extension-protocol','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.parent_fit,a.parent_review,a.human_root,a.extension_protocol,a.output,seconds=a.seconds)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():write(a.output/'progress.json',dict(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps({q:r.get(q) for q in ('status','task','aggregate')}))
