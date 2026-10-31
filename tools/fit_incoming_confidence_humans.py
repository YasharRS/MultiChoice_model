"""Add registered H2 to saved nested H0/H1 fits without rerunning them.

All previous neural/input/readout choices and report-time parameters remain
fixed. Only outer TRAIN can set incoming-margin scale or choose confidence.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.protocol import contrast
from behavioral.pilot.observation import make_target,make_native,moments
from behavioral.research.study import folds
from behavioral.research import incoming_confidence as model,timed_confidence
from bridge.evidence_capsule import EvidenceCapsule
from tools.fit_timed_confidence_humans import load_parent
from tools.fit_sustained_readout_humans import partition
from tools.fit_coupling_humans import mean_scores,METRICS


def checked_parent(previous_fit,previous_review,human_root):
    result=read(previous_fit/'result.json');review=read(previous_review);b=result['binding']
    if (result['status']!='complete' or result['schema']!='nested_fixed_neural_timed_confidence_fit_v1'
            or review['status']!='verified' or review['fit_sha256']!=sha(previous_fit/'result.json')
            or review['review_code_sha256']!=sha(ROOT/'tools/review_timed_confidence_humans.py')
            or b['code_sha256']!=sha(ROOT/'tools/fit_timed_confidence_humans.py')
            or b['confidence_module_sha256']!=sha(ROOT/'behavioral/research/timed_confidence.py')):
        raise ValueError('Unchanged, independently reviewed H0/H1 study required')
    m,views,human,native,parents,coverage=load_parent(b['parent_fit'],b['parent_review'],human_root)
    if b['cohort_sha256']!=sha(human_root/'cohort.json') or b['trials_sha256']!=sha(human_root/'trials.csv'):
        raise ValueError('Human observations changed')
    return result,m,views,human,native,parents,coverage


def add_features(bank,views,native):
    task=bank['task'];sources=bank.get('sources')
    jobs=[s['jobs'] for s in sources] if sources else [bank['source_jobs']]
    expected=[s['jobs_sha256'] for s in sources] if sources else [bank['source_jobs_sha256']]
    origins=[]
    for path,digest in zip(jobs,expected):
        if sha(path)!=digest:raise ValueError('Verified input source jobs changed')
        job=next(j for j in read(path)['jobs'] if j['tasks']==[task])
        origin=Path(job['evidence_origin_manifest']);origin_sha=job['evidence_origin_manifest_sha256']
        if sha(origin)!=origin_sha:raise ValueError('Frozen incoming evidence changed')
        origins.append((origin,origin_sha,job['expected_checkpoint_sha256'][task]))
    if len({(h,c) for p,h,c in origins})!=1:
        raise ValueError('Repeated paths use different input origins')
    origin,digest,checkpoint=origins[0]
    capsule=EvidenceCapsule(origin.parent,digest,task,checkpoint)
    transformed={};cache={};proof=[]
    for v,view in enumerate(views):
        setting=view['setting'];case=setting['evidence_case'];result=[]
        for row in native[v]:
            updated=dict(row)
            if row['choice']>=0:
                key=(case,row['split'],row['index'],setting['gain'],setting['contrast'],setting['window_ms'])
                if key not in cache:
                    rates=contrast(capsule.evidence(case,row)[None],setting['contrast'])[0]*capsule.gain_hz(case,setting['gain'])
                    bounds=(np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1-50)/1000
                    cache[key]=(rates,bounds)
                rates,bounds=cache[key]
                if 'input_mean_hz' in row:
                    # Rounded30-bin boundaries alternate durations on the.1ms
                    # grid. Native means use elapsed-time weights, not the mean
                    # of30 bins with artificially equal durations.
                    np.testing.assert_allclose(np.average(rates,axis=0,weights=np.diff(bounds)),row['input_mean_hz'],rtol=1e-10,atol=1e-10)
                updated['incoming_chosen_margin_hzs']=model.chosen_margin(rates,bounds,row['L_s'],int(row['choice']))
            else:updated['incoming_chosen_margin_hzs']=None
            result.append(updated)
        transformed[v]=result
        proof.append(dict(view=v,view_id=view['id'],rows=len(result),rows_sha256=fingerprint(result),
            unique_responses=sum(r['choice']>=0 for r in result)))
    return transformed,dict(origin=str(origin),origin_sha256=digest,checkpoint_sha256=checkpoint,
        actual_input_means_verified=True,all30_bins_preserved=True,feature_units='Hz*s',
        latency_origin='seconds after sensory onset, matching neural_latency_ms in saved native paths',
        bin_boundaries='actual0.1ms-rounded stimulus boundaries minus50ms onset',views=proof)


def score(target,native,calibration):
    return model.score(target,native,calibration) if calibration['confidence']['kind']==model.KIND else timed_confidence.score(target,native,calibration)


def pick(candidates):
    valid=[c for c in candidates if c['status']=='valid']
    if not valid:raise ValueError('No valid TRAIN confidence family')
    best=min(c['aggregate']['total'] for c in valid)
    order=(*timed_confidence.KINDS,model.KIND)
    return min((c for c in valid if c['aggregate']['total']<=best+.001),key=lambda c:order.index(c['kind']))


def run(previous_fit,previous_review,human_root,extension_protocol,output,seconds=2700):
    previous_fit,previous_review,human_root,extension_protocol,output=map(lambda p:Path(p).resolve(),(previous_fit,previous_review,human_root,extension_protocol,output))
    if output.exists():raise FileExistsError('Preserve H2 experiment separately')
    if not 0<seconds<=2700:raise ValueError('At most45minutes per local task')
    started=time.monotonic();deadline=started+seconds
    protocol=read(extension_protocol)
    if protocol['hypotheses'][2]['id']!='H2_incoming_chosen_margin_and_neural_time':raise ValueError('Registered H2 required')
    old,m,views,human,original,parents,coverage=checked_parent(previous_fit,previous_review,human_root)
    native,feature_proof=add_features(m,views,original);k=int(m['task'][0])
    binding=dict(previous_fit=str(previous_fit),previous_fit_sha256=sha(previous_fit/'result.json'),
        previous_review=str(previous_review),previous_review_sha256=sha(previous_review),
        extension_protocol=str(extension_protocol),extension_protocol_sha256=sha(extension_protocol),
        human_root=str(human_root),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        code_sha256=sha(__file__),model_sha256=sha(ROOT/'behavioral/research/incoming_confidence.py'),
        reused_H0_H1_source_sha256=sha(ROOT/'behavioral/research/timed_confidence.py'),
        folds=old['binding']['folds'],coverage=coverage,feature_proof=feature_proof)
    output.mkdir(parents=True);write(output/'protocol.json',binding)
    records=[]

    def stamp(phase,**details):
        if phase not in ('complete','incomplete_or_nonconverged') and time.monotonic()>=deadline-10:
            raise TimeoutError('H2 local task budget; completed calibrations retained')
        value=dict(task=m['task'],phase=phase,status='complete' if phase=='complete' else 'running',elapsed_seconds=time.monotonic()-started,
            remaining_seconds=max(0,deadline-time.monotonic()),**details)
        write(output/'progress.json',value);print('INCOMING_CONFIDENCE '+json.dumps(value),flush=True)

    for parent,prior in zip(parents,old['folds']):
        grouping,fold,v=parent['grouping'],parent['fold'],parent['view']
        stamp('outer_start',grouping=grouping,fold=fold)
        if (grouping,fold,v)!=(prior['grouping'],prior['fold'],prior['view']):raise ValueError('Outer parent selection changed')
        folder=output/f'{grouping}_{fold}';mapping=binding['folds'][grouping]
        train,nf=partition(human,native[v],grouping,mapping,fold,False)
        held,nv=partition(human,native[v],grouping,mapping,fold,True)
        train_original,no=partition(human,original[v],grouping,mapping,fold,False)
        selection_path=previous_fit/f'{grouping}_{fold}'/'selection.json'
        if sha(selection_path)!=prior['selection_sha256']:raise ValueError('Saved H0/H1 TRAIN selection changed')
        selection=deepcopy(read(selection_path));inner=folds(train,grouping,n=3)
        if (selection['training_rows_sha256']!=fingerprint(train)
                or selection['native_training_sha256']!=fingerprint(no) or selection['inner_folds']!=inner):
            raise ValueError('Saved H0/H1 training scopes changed')
        h2=dict(kind=model.KIND,status='valid',folds=[]);losses=[]
        for number in range(3):
            stamp('inner_start',grouping=grouping,fold=fold,inner_fold=number)
            tr,tn=partition(train,nf,grouping,inner,number,False)
            va,vn=partition(train,nf,grouping,inner,number,True)
            target=make_target(tr,k);validation=make_target(va,k,target.norms);n=make_native(tn,k)
            cal=model.fit(target,n,moments(target,n),deadline=deadline,
                progress=lambda details:stamp('inner_H2',grouping=grouping,fold=fold,inner_fold=number,**details))
            part=dict(fold=number,status=cal['status'],calibration=cal)
            if cal['status'] in timed_confidence.VALID:
                part['validation']=model.score(validation,make_native(vn,k),cal);losses.append(part['validation'])
                # Same fixed TRAIN time initialization in the saved comparisons.
                previous=selection['candidates'][0]['folds'][number]
                for field in ('choice_jsd','DT_quantile','RT_quantile','time_quantile'):
                    if abs(part['validation'][field]-previous['validation'][field])>1e-9:
                        raise ValueError('H2 inner choice/time path changed')
            else:h2['status']='ineligible_or_failed'
            h2['folds'].append(part)
        if h2['status']=='valid':h2['aggregate']=mean_scores(losses)
        selection['candidates'].append(h2)
        selected=pick(selection['candidates'])['kind']
        selection.update(selected_kind=selected,H0_H1_reused=True,original_selection_sha256=sha(selection_path),
            H2_TRAIN_native_sha256=fingerprint(nf))
        write(folder/'selection.json',selection)
        target=make_target(train,k);validation=make_target(held,k,target.norms);n=make_native(nf,k);test=make_native(nv,k)
        # Retain a separately scored H2 even if it loses TRAIN selection.
        cal=model.fit(target,n,parent['calibration']['theta'],deadline=deadline,
            progress=lambda detail:stamp('outer_H2',grouping=grouping,fold=fold,**detail))
        h2part=dict(status=cal['status'],confidence=model.KIND,calibration=cal)
        if cal['status'] in timed_confidence.VALID:h2part['validation']=model.score(validation,test,cal)
        baseline=prior['models']['selected']
        if selected==model.KIND:chosen=h2part
        elif selected==baseline['confidence']:chosen=deepcopy(baseline)
        else:
            # A new lowest score can shift the .001 simplicity-tie interval.
            # If another old family then wins, fit it on outer TRAIN rather
            # than borrowing its held-out score or assuming it was saved.
            extra=timed_confidence.fit(target,n,selected,parent['calibration']['theta'],deadline=deadline,
                progress=lambda detail:stamp('outer_existing_family',grouping=grouping,fold=fold,**detail))
            chosen=dict(status=extra['status'],confidence=selected,calibration=extra)
            if extra['status'] in timed_confidence.VALID:chosen['validation']=timed_confidence.score(validation,test,extra)
        complete=chosen['status'] in timed_confidence.VALID
        if complete:
            for field in ('choice_jsd','DT_quantile','RT_quantile','time_quantile'):
                if abs(chosen['validation'][field]-baseline['validation'][field])>1e-9:
                    raise ValueError('H2 confidence work changed physical decisions or time reports')
        record=dict(grouping=grouping,fold=fold,view=v,view_spec=views[v],
            selection_sha256=sha(folder/'selection.json'),training_rows_sha256=fingerprint(train),heldout_rows_sha256=fingerprint(held),
            status='converged' if complete else 'incomplete_or_nonconverged',
            models=dict(reference=deepcopy(baseline),H2=h2part,selected=chosen))
        records.append(record);write(folder/'result.json',record);write(output/'partial.json',dict(binding=binding,folds=records))
    complete=len(records)==10 and all(r['status']=='converged' for r in records)
    result=dict(schema='nested_incoming_confidence_followup_v1',status='complete' if complete else 'incomplete_or_nonconverged',
        task=m['task'],binding=binding,folds=records,new_neural_trials=0,reused_H0_H1=True,
        choices_and_time_reports_unchanged=True,formal_human_fit_acceptance=False,goal_complete=False,
        interpretation='Conditional internal sensory/report confidence comparison on previously studied stimuli; not a recurrent confidence mechanism or independent final test',
        wall_seconds=time.monotonic()-started)
    if complete:result['aggregate']={name:mean_scores([r['models'][name]['validation'] for r in records]) for name in ('reference','selected')}
    write(output/'result.json',result);stamp('complete' if complete else 'incomplete_or_nonconverged');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous-fit','previous-review','human-root','extension-protocol','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.previous_fit,a.previous_review,a.human_root,a.extension_protocol,a.output,a.seconds)
    except Exception as exc:
        if a.output.exists() and not isinstance(exc,FileExistsError):write(a.output/'progress.json',dict(status='failed_or_incomplete',task=a.output.name,error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps({key:r.get(key) for key in ('status','task','aggregate')}))
