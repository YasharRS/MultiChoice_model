"""Nested internal validation of causal dwell readouts, with frozen native paths.

Inner threefold moment screening chooses a rule using outer TRAIN only. Its
seven observation parameters are then optimized on outer TRAIN; only converged
fits are evaluated on the untouched outer fold. The historical fixed readout
is reproduced with its saved fold calibration, not handicapped by a new fit.
"""
from __future__ import annotations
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
from behavioral.research import fast_observation
from behavioral.research.study import folds
from behavioral.research.control_eligibility import preferred_response
from tools.fit_repeated_wang_humans import checked_inputs,METRICS


def derived_rows(rows,arrays,view):
    result=[]
    for i,r in enumerate(rows):
        c=int(arrays['choice'][view,i])
        latency=float(arrays['neural_latency_ms'][view,i]);gap=float(arrays['confidence_rate_gap_hz'][view,i])
        result.append(dict(r,choice=c,tie=bool(arrays['tie'][view,i]),timeout=bool(arrays['timeout'][view,i]),
            # A legacy tie retains its observed threshold-crossing clock as a
            # diagnostic. make_native excludes it from behavioral predictions.
            L_s=latency/1000 if np.isfinite(latency) else None,
            gap_hz=gap if np.isfinite(gap) else None))
    return result


def control_report(rows,arrays,views,k):
    bg=[i for i,r in enumerate(rows) if r.get('control')=='background']
    if len(bg)!=20:raise ValueError('Exactly20 native background controls required')
    noisy=[i for i,r in enumerate(rows) if r['noise_level']>0]
    result=[]
    for v,view in enumerate(views):
        crossings=int(np.count_nonzero(~arrays['timeout'][v,bg]))
        preferred=preferred_response(rows,arrays['choice'][v],k)
        choice=arrays['choice'][v,noisy];valid=choice>=0
        lat=arrays['neural_latency_ms'][v,noisy][valid]/1000
        result.append(dict(view,index=v,controls_eligible=crossings<=1 and preferred['eligible'],
            background_crossings=crossings,preferred=preferred,
            diagnostic_only_no_model_selection=True,unique_fraction=float(valid.mean()),
            response_frequencies=[float(np.mean(choice==c)) for c in range(k)],
            accuracy=float(np.mean(choice==np.array([rows[i]['label'] for i in noisy]))),
            neural_latency_quantiles_s=np.quantile(lat,[.1,.5,.9]).tolist() if len(lat) else None))
    return result


def partition(human,native,grouping,groups,fold,held):
    field='source_id' if grouping=='source' else 'subject_id'
    h=[r for r in human if (groups[r[field]]==fold)==held]
    n=[r for r in native if (groups[r['source_id']]==fold)==held] if grouping=='source' else native
    return h,n


def shortlist_inner(human,native_by_view,grouping,views,eligible,k,deadline,progress):
    """This function receives no outer-held-out outcomes or source rows."""
    mapping=folds(human,grouping,n=3);records=[]
    for view in eligible:
        scores=[]
        for f in range(3):
            if time.monotonic()>=deadline:raise TimeoutError('Local nested calibration stage budget')
            train,nf=partition(human,native_by_view[view],grouping,mapping,f,False)
            held,nv=partition(human,native_by_view[view],grouping,mapping,f,True)
            target=make_target(train,k);validation=make_target(held,k,target.norms)
            if not len(make_native(nf,k).valid_indices):break
            cal=fast_observation.fit(target,make_native(nf,k),'parametric',refine=False)
            scores.append(fast_observation.score(validation,make_native(nv,k),cal))
        if len(scores)==3:
            records.append(dict(view=view,readout=views[view],status='moment_screen_only',
                aggregate={m:float(np.mean([s[m] for s in scores])) for m in METRICS},folds=scores))
        progress(view=view,inner_candidates_done=len(records))
    if not records:raise ValueError('No viable inner training-only readout candidate')
    # No score from the outer fold enters this choice. Fewer imposed dwell
    # milliseconds and the lower activity/margin break exact numerical ties.
    best=min(records,key=lambda r:(r['aggregate']['total'],r['readout']['dwell_ms'],
                                  r['readout']['threshold_hz'],r['readout']['margin_hz']))
    return dict(selected_view=best['view'],candidates=records,inner_folds=mapping,
                training_rows_sha256=fingerprint(human),selection='outer TRAIN only; threefold moment initialization screen')


def run(bank_path,human_root,reference_fit,benchmark,output,*,seconds=2700,screen_only=False):
    bank_path,human_root,reference_fit,benchmark,output=(Path(p).resolve() for p in
        (bank_path,human_root,reference_fit,benchmark,output))
    if output.exists():raise FileExistsError('Preserve every nested fit attempt')
    if not 0 < seconds <= 2700:raise ValueError('At most45 minutes local fitting per task')
    started=time.monotonic();deadline=started+seconds;m=read(bank_path);task=m['task'];k=int(task[0])
    if (m['schema']!='verified_full_R10_sustained_views_v1' or m['status']!='derived'
            or sha(m['source_bank'])!=m['source_bank_sha256'] or sha(m['native_rows'])!=m['native_rows_sha256']
            or sha(m['outcomes'])!=m['outcomes_sha256'] or m['new_neural_trials']!=0):
        raise ValueError('Unchanged complete sustained derivation required')
    _,entry,human,original=checked_inputs(human_root,m['source_bank'],task)
    rows=read_endpoints(m['native_rows'])
    with np.load(m['outcomes'],allow_pickle=False) as a:arrays={key:a[key].copy() for key in a.files}
    controls=control_report(rows,arrays,m['views'],k)
    output.mkdir(parents=True);write(output/'controls.json',dict(status='complete',task=task,views=controls,new_neural_trials=0))
    if screen_only:return dict(status='controls_reviewed',views=controls)
    # Zero-dwell views are measured controls, not sustained-rule nominees.
    eligible=[r['index'] for r in controls if r['index']>0 and r['dwell_ms']>0 and r['controls_eligible']]
    if not eligible:
        result=dict(status='no_eligible_sustained_rule',task=task,views=controls,new_neural_trials=0,goal_achieved=False)
        write(output/'result.json',result);return result
    cv_path=reference_fit/'refined/comparison.json';saved=read(cv_path);prior=read(reference_fit/'result.json')
    if (prior['status']!='complete' or saved['status']!='complete' or len(saved['cases'])!=1
            or prior['bank_sha256']!=m['source_bank_sha256']):raise ValueError('Complete same-bank reference fit required')
    for key,path in [('cohort_sha256',human_root/'cohort.json'),('trials_sha256',human_root/'trials.csv'),
                     ('observation_sha256',ROOT/'behavioral/pilot/observation.py'),
                     ('calibration_sha256',ROOT/'behavioral/research/calibration.py'),
                     ('exact_quantile_backend_sha256',ROOT/'behavioral/research/fast_observation.py')]:
        if saved['binding'][key]!=sha(path):raise ValueError('Saved reference protocol changed: '+key)
    noisy=[i for i,r in enumerate(rows) if r['noise_level']>0]
    noisy_rows=[rows[i] for i in noisy];small={key:value[:,noisy] for key,value in arrays.items()}
    native={v:derived_rows(noisy_rows,small,v) for v in [0,*eligible]}
    # Identity and outcome equality are independently checked in the derivation;
    # compare the reconstructed original scoring population here as well.
    identity=lambda r:(r['source_id'],r['noise_level'],r['repeat'])
    expected={identity(r):(r['choice'],r['tie'],r['timeout'],r['L_s'],r['gap_hz']) for r in original}
    for r in native[0]:
        a=expected.pop(identity(r));b=(r['choice'],r['tie'],r['timeout'],r['L_s'],r['gap_hz'])
        if a[:3]!=b[:3]:raise ValueError('Legacy response mismatch')
        for x,y in zip(a[3:],b[3:]):
            if (x is None)!=(y is None) or x is not None and not np.isclose(x,y,rtol=1e-10,atol=1e-12):
                raise ValueError('Legacy continuous outcome mismatch')
    if expected:raise ValueError('Legacy native coverage differs')
    maps={kind:folds(human,kind) for kind in ('source','subject')}
    if saved['binding']['folds']!=maps:raise ValueError('Reference outer fold mapping differs')
    binding=dict(bank=str(bank_path),bank_sha256=sha(bank_path),reference_cv=str(cv_path),reference_cv_sha256=sha(cv_path),
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),folds=maps,
        candidate_ids=[m['views'][v]['id'] for v in eligible],protocol='five outer folds per source/subject grouping; three inner folds',
        confidence_kind='parametric',code_sha256=sha(__file__),independent_final_test=False)
    write(output/'protocol.json',binding);records=[]
    def stamp(phase,**details):
        value=dict(status='running',task=task,phase=phase,elapsed_seconds=time.monotonic()-started,
                   remaining_seconds=max(0,deadline-time.monotonic()),**details)
        write(output/'progress.json',value);print('SUSTAINED_FIT '+json.dumps(value),flush=True)
    for grouping,mapping in maps.items():
        for f in range(5):
            if time.monotonic()>=deadline:raise TimeoutError('Finished nested folds retained; incomplete study is not a valid final fit')
            train,nf=partition(human,native[0],grouping,mapping,f,False)
            held,nv=partition(human,native[0],grouping,mapping,f,True)
            training={v:partition(human,native[v],grouping,mapping,f,False)[1] for v in eligible}
            stamp('inner_rule_selection',grouping=grouping,fold=f)
            selection=shortlist_inner(train,training,grouping,m['views'],eligible,k,deadline,
                lambda **detail:stamp('inner_rule_selection',grouping=grouping,fold=f,**detail))
            fold_root=output/f'{grouping}_{f}';fold_root.mkdir();write(fold_root/'selection.json',selection)
            v=selection['selected_view'];target=make_target(train,k);validation=make_target(held,k,target.norms)
            reference=next(r for r in saved['cases'][0]['folds'] if r['grouping']==grouping and r['fold']==f)
            if reference['status']!='converged':raise ValueError('Original saved fold did not converge')
            replay=fast_observation.score(validation,make_native(nv,k),reference['calibration'])
            if any(abs(replay[key]-reference['validation'][key])>1e-9 for key in METRICS):
                raise ValueError('Original held-out scores do not exactly reproduce')
            stamp('outer_training_calibration',grouping=grouping,fold=f,selected=m['views'][v]['id'])
            cal=fast_observation.fit(target,make_native(training[v],k),'parametric',refine=True,deadline=deadline,
                progress=lambda detail:stamp('outer_training_calibration',grouping=grouping,fold=f,**detail))
            record=dict(grouping=grouping,fold=f,selected_view=v,readout=m['views'][v],
                selection_sha256=sha(fold_root/'selection.json'),calibration=cal,status=cal['status'],reference=replay)
            if cal['status']=='converged':
                held_native=partition(human,native[v],grouping,mapping,f,True)[1]
                record['validation']=fast_observation.score(validation,make_native(held_native,k),cal)
            records.append(record);write(fold_root/'result.json',record)
            write(output/'partial.json',dict(status='partial',binding=binding,folds=records))
    complete=all(r['status']=='converged' for r in records)
    result=dict(schema='nested_full_R10_sustained_human_fit_v1',status='complete' if complete else 'incomplete_or_nonconverged',
        task=task,binding=binding,folds=records,new_neural_trials=0,goal_achieved=False,all20_refit=False,
        selection_is_nested=True,confidence_scope='same predeclared parametric rate-gap family',
        interpretation='Internal predictive comparison of these20 people; no independent final population test',
        wall_seconds=time.monotonic()-started)
    if complete:
        result['aggregate']={name:{key:float(np.mean([r[field][key] for r in records])) for key in METRICS}
            for name,field in [('sustained','validation'),('legacy','reference')]}
        limits=read(benchmark)['thresholds_95'];result['registered_human_bounds']=limits
        result['within_human_bounds']={key:result['aggregate']['sustained'][key]<=limits[key]
            for key in ('choice_jsd','time_quantile','confidence_quantile')}
    write(output/'result.json',result);stamp('complete' if complete else 'needs_review')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','human-root','reference-fit','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);p.add_argument('--screen-only',action='store_true');a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):
            r=run(a.bank_path,a.human_root,a.reference_fit,a.benchmark,a.output,seconds=a.seconds,screen_only=a.screen_only)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():
            write(a.output/'progress.json',dict(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps(dict(status=r['status'])))
