"""Independent aggregate review; never imports the comparison producer."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import json
import math
import os
import sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.special import expit

OUT=Path(__file__).resolve().parent
REPO=Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(REPO))
from behavioral.research import pooled_protocol as pp
from behavioral.pilot.observation import quadrature
from native_loader import load

def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=read(OUT/'report.json')
policy=read(OUT/'protocol.json')
private=read(OUT/'human_masks_private.json')
receipt=read(OUT/'mask_freeze_receipt.json')
saved_resamples=read(OUT/'human_human_resamples.json')
verified={}
def verify_pins(value):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:
            p=Path(value['path']); actual=sha(p)
            assert actual==value['sha256'],f'Hash mismatch: {p.name}'
            if 'bytes' in value: assert p.stat().st_size==value['bytes'],f'Size mismatch: {p.name}'
            verified[str(p)]=actual
        for v in value.values(): verify_pins(v)
    elif isinstance(value,list):
        for v in value: verify_pins(v)
for obj in (report,receipt,private): verify_pins(obj)
assert report['source']['sha256']==policy['source_sha256']=='590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45'
assert receipt['frozen_before_scoring'] and not receipt['native_predictions_opened_to_choose_masks']
assert report['new_native_paths']==report['new_model_fits']==report['new_observer_fits']==report['source_values_modified']==0
assert report['primary_dataset_replaced'] is False
rows=pp.read_rows(report['source']['path'])
assert len(rows)==25200==len({r['trial_id'] for r in rows})
max_diff=defaultdict(float)
def close(actual,expected,kind,tol=1e-9):
    a,b=np.asarray(actual,dtype=float),np.asarray(expected,dtype=float)
    assert a.shape==b.shape,(kind,a.shape,b.shape)
    d=float(np.max(np.abs(a-b))) if a.size else 0.0
    max_diff[kind]=max(max_diff[kind],d)
    assert np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),(kind,d)

fields={'DT':'decision_time_s','RT':'reaction_time_s','C':'confidence_0_100'}
flags={'DT':'valid_DT','RT':'valid_RT','C':'valid_C'}
def cgood(r):
    return bool(r['valid_C'] and math.isfinite(r['confidence_0_100']) and 0<=r['confidence_0_100']<=100 and r['source_context_valid']=='True' and r['vision_match_status']=='matched')
def independent_human(part,k):
    people=sorted({r['subject_id'] for r in part})
    cells=defaultdict(list)
    for r in part: cells[(r['subject_id'],r['true_label_vision'],r['noise_level'])].append(r)
    output={name:[] for name in ('accuracy','DT','RT','C','matrix')}
    for noise in pp.NOISES:
        for label in range(k):
            probabilities=[]; continuous=defaultdict(list)
            for person in people:
                rs=cells[person,label,noise]
                choices=[r['choice_vision'] for r in rs if r['valid_choice']]
                assert choices
                probabilities.append([sum(c==j for c in choices)/len(choices) for j in range(k+2)])
                for name in fields:
                    values=[r[fields[name]] for r in rs if r[flags[name]]]
                    if values: continuous[name].append(math.fsum(values)/len(values))
            matrix=np.mean(probabilities,axis=0)
            output['matrix'].append(matrix)
            output['accuracy'].append(matrix[label])
            for name in fields:
                assert continuous[name]
                output[name].append(math.fsum(continuous[name])/len(continuous[name]))
    return {key:np.asarray(value) for key,value in output.items()}
def independent_jsd(p,q):
    m=(p+q)/2
    a=np.zeros_like(p); b=np.zeros_like(q)
    ix=p>0; iy=q>0
    a[ix]=p[ix]*np.log2(p[ix]/m[ix]);b[iy]=q[iy]*np.log2(q[iy]/m[iy])
    return float(np.mean(.5*(a+b).sum(axis=1)))
def independent_errors(h,m):
    return dict(choice_JSD=independent_jsd(h['matrix'],m['matrix']),
                accuracy_MAE_pp=100*float(np.mean(np.abs(h['accuracy']-m['accuracy']))),
                DT_MAE_ms=1000*float(np.mean(np.abs(h['DT']-m['DT']))),
                C_MAE_0_100=float(np.mean(np.abs(h['C']-m['C']))))

prior=read(report['prior_confidence_report']['path'])
calibration=read(report['confidence_registration']['path'])
z=quadrature(0)[:,2]
checks={}
for task,info in report['tasks'].items():
    k=len(info['classes']); part=[r for r in rows if r['task']==task]
    computed_reasons=defaultdict(set); thresholds={}
    for name in ('DT','RT'):
        groups=defaultdict(list)
        for r in part:
            if r[flags[name]] and math.isfinite(r[fields[name]]) and r[fields[name]]>0: groups[r['subject_id']].append(r)
        thresholds[name]={}
        for person,rs in groups.items():
            logs=np.log([r[fields[name]] for r in rs]); q1,q3=np.percentile(logs,[25,75],method='linear'); iqr=q3-q1
            upper=q3+3*iqr
            thresholds[name][person]=(q1,q3,iqr,np.exp(upper),len(rs))
            if iqr>0:
                computed_reasons[name+'_extreme_slow'].update(r['trial_id'] for r,value in zip(rs,logs) if value>upper)
    imgs=defaultdict(list)
    invalid=set()
    for r in part:
        tid=r['trial_id']; bad=[]
        if not cgood(r):bad.append('invalid_C')
        if not r['valid_choice'] or r['choice_vision'] not in range(k):bad.append('invalid_choice')
        for name in ('DT','RT'):
            if not r[flags[name]] or not math.isfinite(r[fields[name]]) or r[fields[name]]<=0:bad.append('invalid_'+name)
        if r['valid_time_pair']!='True' or r['reaction_time_s']<r['decision_time_s']:bad.append('invalid_time_pair')
        if r['source_context_valid']!='True' or r['vision_match_status']!='matched':bad.append('invalid_identity_context')
        for reason in bad: computed_reasons[reason].add(tid)
        if bad:invalid.add(tid)
        if cgood(r): imgs[int(r['vision_sample_index'])].append(r)
    assert len(imgs)==policy['tasks'][task]['images'] and set(map(len,imgs.values()))=={20}
    variances={i:float(np.var([r['confidence_0_100'] for r in rs],ddof=1)) for i,rs in imgs.items()}
    ranking=sorted(imgs,key=lambda i:(-variances[i],i))
    nremove=math.floor(.225*len(ranking)+.5)
    selected=set(ranking[:nremove])
    saved=private['tasks'][task]
    assert selected==set(saved['roshan_excluded_image_indices'])
    assert [r['index'] for r in saved['roshan_image_variance']]==ranking
    close([variances[i] for i in ranking],[r['variance'] for r in saved['roshan_image_variance']],'variance')
    for name in ('DT','RT'):
        for person,(q1,q3,iqr,upper,n) in thresholds[name].items():
            expected=saved[name+'_thresholds'][person]
            close([q1,q3,iqr,upper],[expected['log_Q1'],expected['log_Q3'],expected['log_IQR'],expected['upper_seconds']],'timing_threshold')
            assert n==expected['observations']
    for reason in set(saved['reasons'])|set(computed_reasons):
        assert set(saved['reasons'].get(reason,[]))==computed_reasons[reason],reason
    dt=computed_reasons['DT_extreme_slow'];rt=computed_reasons['RT_extreme_slow']
    removed=invalid|dt|rt
    assert removed==set(saved['whole_trial_removed_ids'])
    expected_counts=info['counts']
    for name,actual in [('original_trials',len(part)),('invalid_C_count',len(computed_reasons['invalid_C'])),('statistical_DT_flags',len(dt)),('statistical_RT_flags',len(rt)),('DT_RT_flag_overlap',len(dt&rt)),('whole_trials_removed',len(removed)),('invalid_any_endpoint_count',len(invalid)),('roshan_removed_images',len(selected)),('roshan_retained_images',len(imgs)-len(selected)),('roshan_confidence_observations_masked',sum(len(imgs[i]) for i in selected))]:
        assert expected_counts[name]==actual,(task,name,actual,expected_counts[name])
    for cell in expected_counts['counts_by_class_noise']:
        rs=[r for r in part if r['true_label_vision']==cell['label'] and r['noise_level']==cell['noise_level']]
        assert cell['original_trials']==len(rs)
        assert cell['Roshan_images_removed']==len({int(r['vision_sample_index']) for r in rs}&selected)
        assert cell['whole_trials_removed']==sum(r['trial_id'] in removed for r in rs)
        assert cell['DT_flags']==sum(r['trial_id'] in dt for r in rs)
        assert cell['RT_flags']==sum(r['trial_id'] in rt for r in rs)
    variants={
        'raw':part,
        'invalid_C_only':[dict(r,valid_C=cgood(r)) for r in part],
        'roshan_variance_C_only':[dict(r,valid_C=cgood(r) and int(r['vision_sample_index']) not in selected) for r in part],
        'any_endpoint_whole_trial':[r for r in part if r['trial_id'] not in removed]}
    arms,pins=load(task,prior['tasks'][task])
    for p in pins: assert p in report['native_sources']
    theta=np.asarray(calibration['tasks'][task]['confidence_calibration']['theta'])
    offset=info['native_model']['DT_offset_s']
    native={}
    for arm,endpoints in arms.items():
        augmented=[]
        for (index,repeat),r in endpoints.items():
            c=100*float(np.mean(expit(theta[0]+theta[1]*math.log1p(r['gap_hz'])+theta[2]*z))) if r['choice']>=0 else float('nan')
            augmented.append(dict(r,index=index,C=c,DT=r['L_s']+offset if r['choice']>=0 else float('nan'),state=r['choice'] if r['choice']>=0 else k if r['tie'] else k+1))
        native[arm]=augmented
    cache_margins={}
    branch_review={}
    for branch,branch_rows in variants.items():
        result=info['branches'][branch];h=independent_human(branch_rows,k)
        assert result['retained_rows']==len(branch_rows)
        assert result['subjects']==20
        for name in ('accuracy','DT','RT','C'):close(h[name].reshape(5,k).T,result['human'][name],'human_summary')
        for endpoint,flag in [('choice','valid_choice'),('DT','valid_DT'),('RT','valid_RT'),('C','valid_C')]:
            assert result['endpoint_valid_counts'][flag]==sum(r[flag] for r in branch_rows)
            assert result['images_by_endpoint'][endpoint]==len({r['vision_sample_index'] for r in branch_rows if r[flag]})
        mask=selected if branch=='roshan_variance_C_only' else set()
        metrics={}
        for arm,nrs in native.items():
            m={name:[] for name in ('accuracy','DT','C','matrix')}
            for noise in pp.NOISES:
                for label in range(k):
                    cell=[r for r in nrs if r['label']==label and r['noise_level']==noise]
                    m['accuracy'].append(np.mean([r['choice']==label for r in cell]))
                    m['DT'].append(np.nanmean([r['DT'] for r in cell]))
                    m['C'].append(np.nanmean([r['C'] for r in cell if r['index'] not in mask]))
                    m['matrix'].append([sum(r['state']==j for r in cell)/len(cell) for j in range(k+2)])
            m={key:np.asarray(value) for key,value in m.items()}
            for name,target,mult in [('accuracy','accuracy_percent',100),('DT','DT_ms',1000),('C','C',1)]:close(m[name].reshape(5,k).T*mult,result['model'][arm][target],'model_curve')
            metrics[arm]=independent_errors(h,m)
            for name,value in metrics[arm].items():close(value,result['metrics'][arm][name],'model_error')
            assert result['metrics'][arm]['RT_MAE_ms'] is None
            # Independently align image-level C and demean within the exact paired cells.
            by_h=defaultdict(list);by_m=defaultdict(list);identity={}
            for r in branch_rows:
                if r['valid_C']: by_h[int(r['vision_sample_index'])].append(r['confidence_0_100'])
            for r in nrs:
                if math.isfinite(r['C']):by_m[r['index']].append(r['C'])
                identity[r['index']]=(r['label'],r['noise_level'])
            paired=sorted((set(by_h)&set(by_m))-mask)
            hx=np.asarray([np.mean(by_h[i]) for i in paired]);my=np.asarray([np.mean(by_m[i]) for i in paired])
            assoc=result['confidence_association'][arm]
            assert assoc['paired_images']==len(paired)
            assert assoc['human_images_with_C']==len(by_h)
            assert assoc['images_without_native_C']==len(set(by_h)-set(by_m))
            close(np.corrcoef(hx,my)[0,1],assoc['Pearson_r'],'association')
            rh=[];rm=[]
            for c in range(k):
                for noise in pp.NOISES:
                    ix=[j for j,i in enumerate(paired) if identity[i]==(c,noise)]
                    rh.extend(hx[ix]-np.mean(hx[ix]));rm.extend(my[ix]-np.mean(my[ix]))
            close(np.corrcoef(rh,rm)[0,1],assoc['class_noise_demeaned_r'],'association')
        key='raw' if branch=='invalid_C_only' else branch
        if key not in cache_margins:
            grid=pp.make_grid(branch_rows,k);rng=np.random.default_rng({'3class':3003475188,'4class':3791137992}[task]);samples=defaultdict(list)
            for _ in range(200):
                sources=[rng.integers(len(group),size=36) for group in grid['sources']]
                a=pp.grid_summary(grid,rng.integers(20,size=20),sources)
                b=pp.grid_summary(grid,rng.integers(20,size=20),sources)
                for name,value in pp.discrepancies(a,b).items():samples[name].append(value)
            limits={name:max(pp.FLOORS[name],float(np.quantile(values,.95))) for name,values in samples.items()}
            cache_margins[key]=(limits,samples)
        limits,samples=cache_margins[key]
        for name,value in limits.items():close(value,result['margins'][name],'HH_margin')
        if branch in ('roshan_variance_C_only','any_endpoint_whole_trial'):
            for name,values in samples.items():close(values,saved_resamples['samples'][task][branch][name],'HH_draw')
        for arm,arm_metrics in metrics.items():
            expected={'accuracy':arm_metrics['accuracy_MAE_pp']<=100*limits['accuracy'],'DT':arm_metrics['DT_MAE_ms']<=1000*limits['DT'],'C':arm_metrics['C_MAE_0_100']<=limits['C'],'choice_JSD':arm_metrics['choice_JSD']<=limits['choice_jsd']}
            assert expected==result['metrics'][arm]['within_HH']
        branch_review[branch]={'retained_rows':len(branch_rows),'confidence_observations':sum(r['valid_C'] for r in branch_rows),'metrics':metrics,'HH_margins':limits}
    assert info['branches']['raw']['metrics']==info['branches']['invalid_C_only']['metrics']
    assert info['branches']['raw']['human']==info['branches']['invalid_C_only']['human']
    for endpoint in ('accuracy','DT','RT'):
        assert info['branches']['raw']['human'][endpoint]==info['branches']['roshan_variance_C_only']['human'][endpoint]
    for arm in native:
        for endpoint in ('accuracy_percent','DT_ms'):
            assert info['branches']['raw']['model'][arm][endpoint]==info['branches']['roshan_variance_C_only']['model'][arm][endpoint]
    checks[task]={'DT_flags':len(dt),'RT_flags':len(rt),'DT_RT_overlap':len(dt&rt),'invalid_trials':len(invalid),'whole_trials_removed':len(removed),'roshan_removed_images':len(selected),'roshan_retained_images':len(imgs)-len(selected),'branches':branch_review}
    print(json.dumps({'task':task,'status':'independent checks passed','whole_trials_removed':len(removed),'Roshan_images':len(selected)}),flush=True)

audit={'schema':'independent_threeway_preprocessing_review_v1','status':'passed','report_sha256':sha(OUT/'report.json'),'code_sha256':sha(OUT/'compare_threeway.py'),'protocol_sha256':sha(OUT/'protocol.json'),'loader_sha256':sha(OUT/'native_loader.py'),'review_code_sha256':sha(__file__),'verified_unique_source_pins':len(verified),'source_sha256':sha(report['source']['path']),'original_observations':len(rows),'producer_imported':False,'independently_rebuilt_masks_and_human_means':True,'native_loader_used_with_independent_aggregation':True,'all_200_HH_draws_recomputed':True,'human_2000_CI_rerun':False,'no_new_model_fits_or_simulation':True,'no_individual_ids_in_review':True,'maximum_absolute_differences':dict(max_diff),'tasks':checks,'method_findings':['Mask selection uses human measurements only and precedes native-loader use in producer code.','Whole-trial deletion is the exact union of invalidity and separately screened slow DT/RT.','Roshan sample-variance image rankings are global within task with stable integer-index ties; C-only masks are identical for human and model retained images.','Wrong choices and legal C extremes are retained; source contains no invalid endpoints.','Native choice JSD includes distinct tie and timeout states; timing/C means use available unique-choice native paths.','Confidence map, actual three-repeat circuit outputs and additive DT offsets stay frozen.','Native RT model error is explicitly unavailable.','Bootstrap uncertainty is conditional on fixed data-selected masks and cannot establish external validation.','Roshan trimming changes image composition; lower model error does not justify declaring those observations invalid.'],'limitations':['2000-draw human plot confidence intervals were not independently rerun; masks, point estimates and all 200 margin draws were independently reproduced.']}
with (OUT/'independent_review.json').open('x',encoding='utf-8') as stream:json.dump(audit,stream,indent=2,allow_nan=False);stream.write('\n')
print(json.dumps({'status':'passed','verified_unique_pins':len(verified),'maximum_absolute_differences':dict(max_diff)}),flush=True)
