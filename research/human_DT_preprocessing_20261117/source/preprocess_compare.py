"""Conservative DT preprocessing and frozen-native-model sensitivity comparison."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making')
sys.path.insert(0,str(BASE/'Multichoice_goal38_restart'))
from behavioral.research import pooled_protocol as pp

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def pin(path):
    return dict(path=str(Path(path).resolve()),sha256=digest(path))

def save(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')

def bootstrap_margins(grid,seed):
    rng=np.random.default_rng(seed)
    samples=defaultdict(list)
    for _ in range(200):
        sources=[rng.integers(len(s),size=36) for s in grid['sources']]
        a=pp.grid_summary(grid,rng.integers(len(grid['subjects']),size=20),sources)
        b=pp.grid_summary(grid,rng.integers(len(grid['subjects']),size=20),sources)
        for name,val in pp.discrepancies(a,b).items(): samples[name].append(val)
    return ({name:max(pp.FLOORS[name],float(np.quantile(v,.95))) for name,v in samples.items()},dict(samples))

def human_curves(grid,summary):
    k=grid['k']
    def matrix(s):
        return np.stack([100*s['accuracy'].reshape(5,k).T,1000*s['DT'].reshape(5,k).T],axis=-1)
    point=matrix(summary)
    rng=np.random.default_rng(20261116)
    draws=[]
    for _ in range(2000):
        people=rng.integers(len(grid['subjects']),size=len(grid['subjects']))
        sources=[rng.integers(len(s),size=len(s)) for s in grid['sources']]
        draws.append(matrix(pp.grid_summary(grid,people,sources)))
    draws=np.asarray(draws)
    def interval(p,d):
        return dict(mean=p.tolist(),lower=np.quantile(d,.025,axis=0).tolist(),upper=np.quantile(d,.975,axis=0).tolist())
    return interval(point,draws),interval(point.mean(0),draws.mean(1))

def masks(rows):
    grouped=defaultdict(list)
    for r in rows:
        if r['valid_DT']:
            grouped[r['subject_id']].append(r)
    primary=set(); sensitivity=set(); fast=set(); thresholds={}
    for subject,part in sorted(grouped.items()):
        values=np.asarray([r['decision_time_s'] for r in part])
        if not np.isfinite(values).all() or np.any(values<=0):
            raise ValueError('A source DT marked valid is not positive and finite')
        logs=np.log(values)
        q1,q3=np.quantile(logs,[.25,.75],method='linear')
        med=float(np.median(logs)); mad=float(np.median(np.abs(logs-med)))
        iqr=float(q3-q1)
        upper=float(q3+3*iqr)
        lo_sens=med-4*1.4826*mad; hi_sens=med+4*1.4826*mad
        thresholds[subject]=dict(observations=len(part),log_Q1=float(q1),log_Q3=float(q3),log_IQR=iqr,
            primary_DT_upper_seconds=float(np.exp(upper)),log_median=med,log_MAD=mad,
            sensitivity_lower_seconds=float(np.exp(lo_sens)),sensitivity_upper_seconds=float(np.exp(hi_sens)),
            zero_IQR=iqr==0,zero_MAD=mad==0)
        for r,z in zip(part,logs):
            if iqr>0 and z>upper: primary.add(r['trial_id'])
            if mad>0 and (z<lo_sens or z>hi_sens): sensitivity.add(r['trial_id'])
            if mad>0 and z<lo_sens: fast.add(r['trial_id'])
    return primary,sensitivity,fast,thresholds

def apply_mask(rows,excluded):
    result=[]
    for original in rows:
        r=dict(original)
        r['valid_DT']=original['valid_DT'] and r['trial_id'] not in excluded
        result.append(r)
    return result

def coverage(rows,k):
    per_cell=Counter(); per_image=Counter(); subject_cell=Counter()
    totals=Counter((r['true_label_vision'],r['noise_level']) for r in rows)
    for r in rows:
        if r['valid_DT']:
            loc=(r['true_label_vision'],r['noise_level'])
            per_cell[loc]+=1; per_image[int(r['vision_sample_index'])]+=1
            subject_cell[r['subject_id'],*loc]+=1
    if len(per_image)!=(540 if k==3 else 720) or len(subject_cell)!=20*k*5:
        raise ValueError('Preprocessing erased an image or participant/class/noise DT cell')
    return dict(by_cell=[dict(label=c,noise_level=float(n),total=totals[c,n],retained=per_cell[c,n],excluded=totals[c,n]-per_cell[c,n])
                        for c in range(k) for n in pp.NOISES],
                images_with_DT=len(per_image),minimum_people_with_DT_per_image=min(per_image.values()),
                minimum_DT_per_participant_class_noise_cell=min(subject_cell.values()))

def export_csv(source,primary,sensitivity,fast):
    path=OUT/'trials_with_qc_masks.csv'
    if path.exists(): raise FileExistsError(path)
    with source.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames; rows=list(reader)
    added=['raw_valid_DT','raw_valid_joint','raw_valid_time_pair','DT_qc_primary_excluded',
           'DT_qc_sensitivity_excluded','DT_qc_fast_review_flag','DT_qc_reason']
    if set(added)&set(fields): raise ValueError('QC output columns already exist')
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+added);writer.writeheader()
        for source_row in rows:
            r=dict(source_row);tid=r['trial_id'];excluded=tid in primary
            r.update(raw_valid_DT=r['valid_DT'],raw_valid_joint=r['valid_joint'],raw_valid_time_pair=r['valid_time_pair'],
                     DT_qc_primary_excluded=str(excluded),DT_qc_sensitivity_excluded=str(tid in sensitivity),
                     DT_qc_fast_review_flag=str(tid in fast),DT_qc_reason='extreme_slow_log_outer_fence' if excluded else '')
            if excluded:
                r['valid_DT']='False';r['valid_joint']='False';r['valid_time_pair']='False'
            writer.writerow(r)
    with path.open(encoding='utf-8',newline='') as f: actual=list(csv.DictReader(f))
    allowed={'valid_DT','valid_joint','valid_time_pair'}
    if len(actual)!=len(rows) or any(a[field]!=b[field] for a,b in zip(actual,rows) for field in fields if field not in allowed):
        raise ValueError('An original measurement or identifier was modified')
    return pin(path)

def run():
    started=time.perf_counter();process=time.process_time()
    if (OUT/'comparison.json').exists(): raise FileExistsError('Existing comparison must be preserved')
    policy=json.loads((OUT/'protocol.json').read_bytes())
    source=Path(policy['source']['path'])
    if digest(source)!=policy['source']['sha256']: raise ValueError('Original behavioral source changed')
    if shutil.disk_usage(OUT).free<35*1024**2: raise RuntimeError('Need 35 MiB free to preserve QC data and plots')
    oldpath=Path(policy['previous_figures']); old=json.loads(oldpath.read_bytes())
    human=pp.read_rows(source)
    previous={r['task']:r for r in old['results']}
    task_masks={};all_primary=set();all_sensitivity=set();all_fast=set();thresholds={}
    # Complete all masks and write them BEFORE opening model curves for scoring.
    for task in ('3class','4class'):
        part=[r for r in human if r['task']==task]
        p,s,f,t=masks(part)
        task_masks[task]=(p,s,f);all_primary|=p;all_sensitivity|=s;all_fast|=f;thresholds[task]=t
    save(OUT/'thresholds.json',dict(policy=pin(OUT/'protocol.json'),thresholds=thresholds,
         primary_excluded_trial_ids=sorted(all_primary),sensitivity_excluded_trial_ids=sorted(all_sensitivity),
         fast_review_trial_ids=sorted(all_fast),model_residuals_used=False))
    cleaned_file=export_csv(source,all_primary,all_sensitivity,all_fast)
    print(json.dumps(dict(stage='masks_frozen_and_dataset_preserved',primary_exclusions=len(all_primary),
                         sensitivity_exclusions=len(all_sensitivity))),flush=True)
    tasks={};all_boot={}
    for task in ('3class','4class'):
        r=previous[task];k=len(r['classes']);original=[h for h in human if h['task']==task]
        p,s,f=task_masks[task]; variants={}; all_boot[task]={}
        for label,excluded in [('raw',set()),('primary',p),('sensitivity4MAD',s)]:
            selected=apply_mask(original,excluded)
            counts=coverage(selected,k)
            grid=pp.make_grid(selected,k); summary=pp.grid_summary(grid)
            if label=='raw': raw_summary=summary
            else:
                np.testing.assert_allclose(summary['matrix'],raw_summary['matrix'],rtol=0,atol=0)
                for key in ('RT','C'):np.testing.assert_allclose(summary[key],raw_summary[key],rtol=0,atol=0)
            hh,samples=bootstrap_margins(grid,policy['comparison']['human_human_seeds'][task])
            all_boot[task][label]=samples
            hd=summary['DT'].reshape(5,k).T; ha=summary['accuracy'].reshape(5,k).T
            metrics={}
            for arm in ('candidate','reference'):
                model=np.asarray(r['curves'][arm]['mean'])
                ea=float(np.mean(np.abs(model[...,0]/100-ha)))
                edt=float(np.mean(np.abs(model[...,1]/1000-hd)))
                metrics[arm]=dict(accuracy_mae=ea,DT_mean_mae_s=edt,
                    accuracy_error_over_margin=ea/hh['accuracy'],DT_error_over_margin=edt/hh['DT'],
                    accuracy_within_margin=ea<=hh['accuracy'],DT_within_margin=edt<=hh['DT'],
                    accuracy_and_DT_within_margins=ea<=hh['accuracy'] and edt<=hh['DT'])
            if label=='raw':
                np.testing.assert_allclose(metrics['candidate']['accuracy_mae'],r['candidate_metrics']['accuracy_mae'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(metrics['candidate']['DT_mean_mae_s'],r['candidate_metrics']['DT_mean_mae_s'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(np.stack([100*ha,1000*hd],axis=-1),r['curves']['human']['mean'],atol=1e-8,rtol=0)
            by_subject=Counter(h['subject_id'] for h in original if h['trial_id'] in excluded)
            v=dict(excluded_DT_count=len(excluded),retained_DT_count=len(original)-len(excluded),
                excluded_DT_fraction=len(excluded)/len(original),subjects_with_exclusions=len(by_subject),
                excluded_fast=len(excluded&f),excluded_slow=len(excluded-f),margins=hh,
                metrics=metrics,counts=counts,
                human_accuracy=ha.tolist(),human_DT_s=hd.tolist(),
                DT_cell_shift_ms=(1000*(hd-raw_summary['DT'].reshape(5,k).T)).tolist(),
                retained_all_choice_observations=True,retained_all_RT_and_confidence_observations=True)
            if label in ('raw','primary'):
                v['human_curves'],v['pooled_human_curves']=human_curves(grid,summary)
            variants[label]=v
            print(json.dumps(dict(task=task,stage=label,excluded=len(excluded),
                native_DT_MAE_ms=1000*metrics['candidate']['DT_mean_mae_s'],
                human_DT_margin_ms=1000*hh['DT'])),flush=True)
        np.testing.assert_allclose(variants['raw']['margins']['accuracy'],
            .08129629629629627 if k==3 else .06169791666666662,atol=1e-12,rtol=0)
        np.testing.assert_allclose(variants['raw']['margins']['DT'],
            .15949141730986932 if k==3 else .12295319592197093,atol=1e-12,rtol=0)
        for label in ('primary','sensitivity4MAD'):
            np.testing.assert_allclose(variants[label]['margins']['accuracy'],variants['raw']['margins']['accuracy'],atol=0,rtol=0)
        tasks[task]=dict(name=r['name'],classes=r['classes'],images=r['images'],observations=len(original),
            model=dict(identity=r['identity'],parameters=r['parameters'],DT_offset_s=r['DT_offset_s'],
                prior_matched_choice_guards=r['matched_choice_guards'],accepted_before=False,accepted_after=False,
                reason='Native choices and their previously failed safeguards are unchanged'),
            native_curves={a:r['curves'][a] for a in ('candidate','reference')},
            native_pooled_curves=dict(candidate=r['pooled_candidate']),variants=variants)
    save(OUT/'human_human_resamples.json',dict(iterations=200,samples=all_boot,protocol=pin(OUT/'protocol.json')))
    report=dict(schema='behavioral_DT_preprocessing_frozen_native_comparison_v1',
        scope=policy['scope'],policy=pin(OUT/'protocol.json'),code=pin(__file__),source=pin(source),
        original_figures=pin(oldpath),thresholds=pin(OUT/'thresholds.json'),cleaned_dataset=cleaned_file,
        preprocessing_module=pin(BASE/'Multichoice_goal38_restart/behavioral/research/pooled_protocol.py'),
        model_weights_parameters_paths_decisions_DT_offsets_unchanged=True,model_fits=0,GPU_runs=0,
        primary_rule=policy['primary_rule'],sensitivity_rule=policy['fixed_sensitivity_rule'],
        raw_rows_preserved=len(human),observed_values_changed=0,choice_observations_removed=0,
        RT_or_confidence_observations_removed=0,physical_row_deletions=0,
        analysis_DT_exclusions=len(all_primary),tasks=tasks,
        human_human_resamples=pin(OUT/'human_human_resamples.json'),
        elapsed_seconds=time.perf_counter()-started,process_seconds=time.process_time()-process,
        limitations=policy['historical_limitations'])
    save(OUT/'comparison.json',report)
    save(OUT/'dataset_manifest.json',dict(schema='human_DT_masked_dataset_v1',source=pin(source),
        data=cleaned_file,policy=pin(OUT/'protocol.json'),thresholds=pin(OUT/'thresholds.json'),
        rows=len(human),DT_exclusions=len(all_primary),all_raw_values_preserved=True,
        choice_RT_confidence_unchanged=True,comparison=pin(OUT/'comparison.json'),
        old_optimizer_targets_must_not_be_mixed_with_this_dataset=True))
    print(OUT/'comparison.json',flush=True)

if __name__=='__main__':run()
