"""Independent six-policy audit; only the new RT branch is recomputed."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math
import os
import sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
from behavioral.research import pooled_protocol as pp

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=read(OUT/'report.json');policy=read(OUT/'protocol.json')
three=read(report['threeway_report']['path']);previous_review=read(report['threeway_review']['path'])
whole=read(report['DT_whole_trial_report']['path'])
receipt=read(report['mask_receipt']['path']);private=read(receipt['private']['path'])
oldprivate=read(private['original_masks']['path'])
resamples=read(report['RT_resamples']['path'])
verified={}
def pins(obj):
    if isinstance(obj,dict):
        if 'path' in obj and 'sha256' in obj:
            p=Path(obj['path']); actual=sha(p)
            assert actual==obj['sha256'],f'Changed pin: {p.name}'
            if 'bytes' in obj:assert p.stat().st_size==obj['bytes']
            verified[str(p)]=actual
        for value in obj.values():pins(value)
    elif isinstance(obj,list):
        for value in obj:pins(value)
for obj in (report,three,whole,receipt,private):pins(obj)
assert previous_review['status']=='passed' and previous_review['report_sha256']==report['threeway_report']['sha256']
assert policy['source_sha256']==report['source']['sha256']=='590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45'
assert receipt['frozen_before_new_scores'] is True
assert report['new_thresholds']==report['new_model_fits']==report['new_native_paths']==report['new_observer_fits']==report['original_observations_modified']==0
assert report['primary_dataset_replaced'] is False
rows=pp.read_rows(report['source']['path'])
assert len(rows)==len({r['trial_id'] for r in rows})==25200
largest=defaultdict(float)
def close(a,b,label,tol=1e-9):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert a.shape==b.shape,(label,a.shape,b.shape)
    diff=float(np.max(np.abs(a-b))) if a.size else 0.0
    largest[label]=max(largest[label],diff)
    assert np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),(label,diff)
def reused(actual,expected):
    for key,value in expected.items():assert actual[key]==value,('Changed reused field',key)
def human_means(part,k):
    cells=defaultdict(list)
    for r in part:cells[r['subject_id'],r['true_label_vision'],r['noise_level']].append(r)
    people=sorted({r['subject_id'] for r in part})
    out={key:[] for key in ('matrix','accuracy','DT','RT','C')}
    for noise in pp.NOISES:
        for label in range(k):
            probabilities=[];values=defaultdict(list)
            for person in people:
                group=cells[person,label,noise]
                choices=[r['choice_vision'] for r in group if r['valid_choice']]
                assert choices
                probabilities.append([sum(c==j for c in choices)/len(choices) for j in range(k+2)])
                for name,field in [('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')]:
                    valid=[r[field] for r in group if r['valid_'+name]]
                    assert valid
                    values[name].append(math.fsum(valid)/len(valid))
            matrix=np.mean(probabilities,axis=0)
            out['matrix'].append(matrix);out['accuracy'].append(matrix[label])
            for name in ('DT','RT','C'):out[name].append(math.fsum(values[name])/len(values[name]))
    return {key:np.asarray(value) for key,value in out.items()}
def jsd(p,q):
    m=(p+q)/2;a=np.zeros_like(p);b=np.zeros_like(q)
    ix=p>0;iy=q>0
    a[ix]=p[ix]*np.log2(p[ix]/m[ix]);b[iy]=q[iy]*np.log2(q[iy]/m[iy])
    return float(np.mean(.5*(a+b).sum(axis=1)))
prior_conf=read(three['prior_confidence_report']['path']);pins(prior_conf)
summary={}
names={'1':'Roshan_C_only','2':'invalid_C_endpoint_only','3':'DT_trigger_whole_trial','4':'RT_trigger_whole_trial','5':'invalid_choice_whole_trial','6':'invalid_C_whole_trial'}
for task,new in report['tasks'].items():
    old=three['tasks'][task];k=len(old['classes']);part=[r for r in rows if r['task']==task]
    assert new['name']==old['name'] and new['classes']==old['classes'] and new['native_model']==old['native_model']
    assert new['repeat_ids']==[0,1,2] and new['confidence_map']==old['confidence_map']
    assert new['raw']==old['branches']['raw']
    assert new['separate_OR_union_control']==old['branches']['any_endpoint_whole_trial']
    assert set(new['methods'])==set(names)
    for ident,expected in [('1',old['branches']['roshan_variance_C_only']),('2',old['branches']['invalid_C_only']),('5',old['branches']['raw']),('6',old['branches']['raw'])]:
        reused(new['methods'][ident],expected)
    invalid_choice=[r for r in part if not r['valid_choice'] or r['choice_vision'] not in range(k)]
    invalid_C=[r for r in part if not r['valid_C'] or not math.isfinite(r['confidence_0_100']) or not 0<=r['confidence_0_100']<=100 or r['source_context_valid']!='True' or r['vision_match_status']!='matched']
    invalid_timing=[r for r in part if any(not r['valid_'+name] or not math.isfinite(r[field]) or r[field]<=0 for name,field in [('DT','decision_time_s'),('RT','reaction_time_s')])]
    bad_pairs=[r for r in part if r['valid_time_pair']!='True' or r['reaction_time_s']<r['decision_time_s']]
    assert not (invalid_choice or invalid_C or invalid_timing or bad_pairs)
    assert not private['tasks'][task]['choice_whole_trial'] and not private['tasks'][task]['C_whole_trial']
    dt=set(oldprivate['tasks'][task]['reasons']['DT_extreme_slow'])
    assert dt==set(private['tasks'][task]['DT_whole_trial'])
    # Reconstruct only the new RT condition from canonical original observations.
    groups=defaultdict(list)
    for r in part:
        if r['valid_RT'] and math.isfinite(r['reaction_time_s']) and r['reaction_time_s']>0:groups[r['subject_id']].append(r)
    rt=set()
    for person,group in groups.items():
        logs=np.log([r['reaction_time_s'] for r in group]);q1,q3=np.quantile(logs,[.25,.75],method='linear');iqr=q3-q1;upper=q3+3*iqr
        sealed=oldprivate['tasks'][task]['RT_thresholds'][person]
        close([q1,q3,iqr,np.exp(upper)],[sealed['log_Q1'],sealed['log_Q3'],sealed['log_IQR'],sealed['upper_seconds']],'RT_threshold')
        if iqr>0:rt.update(r['trial_id'] for r,value in zip(group,logs) if value>upper)
    assert rt==set(private['tasks'][task]['RT_whole_trial'])==set(oldprivate['tasks'][task]['reasons']['RT_extreme_slow'])
    assert len(rt)==(7 if k==3 else 55)
    # Method3 reuses the independently sealed DT whole-trial case exactly.
    method3=new['methods']['3'];old3=whole['tasks'][task]['variants']['whole_trial']
    assert method3['retained_rows']==old3['retained_trials']==len(part)-len(dt)
    assert method3['margins']==old3['margins'] and method3['model']==new['raw']['model']
    for name,oldname in [('accuracy','human_accuracy'),('DT','human_DT_s'),('RT','human_RT_s'),('C','human_confidence')]:close(method3['human'][name],old3[oldname],'method3_reuse',1e-12)
    for arm in ('candidate','reference'):
        for name,oldname,factor in [('accuracy_MAE_pp','accuracy_mae',100),('DT_MAE_ms','DT_mean_mae_s',1000),('C_MAE_0_100','C_mean_mae',1),('choice_JSD','choice_jsd',1)]:close(method3['metrics'][arm][name],old3['metrics'][arm][oldname]*factor,'method3_metric_reuse')
    # Methods are independent, and raw-identical flags reflect actual point arrays.
    for ident,c in new['methods'].items():
        assert c['method_number']==int(ident) and c['method_name']==names[ident]
        assert c['newly_computed']==(ident=='4')
        assert c['removed_whole_trials']==({'3':len(dt),'4':len(rt)}.get(ident,0))
        assert c['identical_to_raw']==all(np.array_equal(c['human'][name],new['raw']['human'][name]) for name in ('accuracy','DT','RT','C'))
    # RT-only deletion physically removes each flagged row from every endpoint.
    retained=[r for r in part if r['trial_id'] not in rt];case=new['methods']['4'];h=human_means(retained,k)
    assert case['retained_rows']==len(retained) and case['subjects']==20
    for name in ('accuracy','DT','RT','C'):close(h[name].reshape(5,k).T,case['human'][name],'RT_human_mean')
    for endpoint,flag in [('choice','valid_choice'),('DT','valid_DT'),('RT','valid_RT'),('C','valid_C')]:
        assert case['endpoint_valid_counts'][flag]==sum(r[flag] for r in retained)==len(retained)
        assert case['images_by_endpoint'][endpoint]==len({r['vision_sample_index'] for r in retained})==len({r['vision_sample_index'] for r in part})
    assert case['model']==new['raw']['model']
    # Use sealed native aggregate response matrices, not native-path reloading.
    native_ref=prior_conf['tasks'][task]['native_report'];pins(native_ref);native=read(native_ref['path'])
    measured=[s for s in native['measured_reports'] if s.get('parameters')==old['native_model']['parameters'] and s.get('repeat_ids')==[0,1,2] and s.get('actual_native_objective') and s.get('native_controls_eligible') and s.get('complete_coverage')]
    assert len(measured)==1
    independent_metrics={}
    for arm in ('candidate','reference'):
        curves=case['model'][arm]
        keyed={(r['noise_level'],r['label']):r for r in measured[0]['arms'][arm]['conditions']}
        matrix=np.asarray([keyed[n,c]['model_response'] for n in pp.NOISES for c in range(k)])
        a=np.asarray(curves['accuracy_percent']).T.reshape(-1)/100
        d=np.asarray(curves['DT_ms']).T.reshape(-1)/1000
        confidence=np.asarray(curves['C']).T.reshape(-1)
        values=dict(choice_JSD=jsd(h['matrix'],matrix),accuracy_MAE_pp=100*float(np.mean(np.abs(h['accuracy']-a))),DT_MAE_ms=1000*float(np.mean(np.abs(h['DT']-d))),C_MAE_0_100=float(np.mean(np.abs(h['C']-confidence))))
        for name,value in values.items():close(value,case['metrics'][arm][name],'RT_model_error')
        assert case['metrics'][arm]['RT_MAE_ms'] is None
        independent_metrics[arm]=values
    # Only the new RT branch's 200 common-source/independent-person draws are run.
    grid=pp.make_grid(retained,k);rng=np.random.default_rng(3003475188 if k==3 else 3791137992);samples=defaultdict(list)
    for _ in range(200):
        sources=[rng.integers(len(group),size=36) for group in grid['sources']]
        first=pp.grid_summary(grid,rng.integers(20,size=20),sources)
        second=pp.grid_summary(grid,rng.integers(20,size=20),sources)
        for name,value in pp.discrepancies(first,second).items():samples[name].append(value)
    limits={name:max(pp.FLOORS[name],float(np.quantile(values,.95))) for name,values in samples.items()}
    for name,value in limits.items():
        close(value,case['margins'][name],'RT_HH_margin')
        close(samples[name],resamples['samples'][task][name],'RT_HH_draw')
    for arm,values in independent_metrics.items():
        flags={'accuracy':values['accuracy_MAE_pp']<=100*limits['accuracy'],'DT':values['DT_MAE_ms']<=1000*limits['DT'],'C':values['C_MAE_0_100']<=limits['C'],'choice_JSD':values['choice_JSD']<=limits['choice_jsd']}
        assert flags==case['metrics'][arm]['within_HH']
    summary[task]={'method_whole_trial_exclusions':{i:new['methods'][i]['removed_whole_trials'] for i in map(str,range(1,7))},'invalid_choice':len(invalid_choice),'invalid_C':len(invalid_C),'RT_retained_rows':len(retained),'RT_independent_metrics':independent_metrics,'RT_HH_margins':limits,'separate_union_exclusions':len(dt|rt),'prior_methods_reused_exactly':True}
    print(json.dumps({'task':task,'status':'passed','RT_removed':len(rt),'RT_candidate':independent_metrics['candidate']}),flush=True)

audit={'schema':'independent_six_policy_preprocessing_review_v1','status':'passed','report_sha256':sha(OUT/'report.json'),'producer_sha256':sha(OUT/'compare_six.py'),'protocol_sha256':sha(OUT/'protocol.json'),'review_code_sha256':sha(__file__),'source_sha256':report['source']['sha256'],'verified_unique_pins':len(verified),'original_observations':len(rows),'producer_imported':False,'all_six_method_mappings_verified':True,'only_new_RT_subset_recomputed':True,'new_RT_200_HH_draws_reproduced':True,'old_bootstraps_or_native_paths_rerun':False,'new_fits_or_simulation':False,'maximum_absolute_differences':dict(largest),'tasks':summary,'findings':['All six policies start independently from raw observations.','Methods1,2,5,6 and separate OR-union control are exact copies of their previously sealed branches apart from identifying metadata.','Method3 is the exact prior DT-trigger whole-trial case:15/76 removals,with sealed margins and metrics reused.','Method4 independently removes only the7/55 RT-trigger trials from all endpoints;no DT-only or Roshan exclusions leak into it.','No invalid choice,C,timing or time-pair observations exist;methods2,5,6 therefore equal raw despite different policy definitions.','Wrong categorical choices and valid bounded confidence extremes are retained.','Native model curves and mappings stay fixed;new RT human subset is compared with sealed native aggregate curves and response matrices.','Native RT model prediction remains unavailable.','Conditional descriptive comparisons do not establish improved circuit parameters or accepted overall fit.'],'limitations':['Existing sealed Roshan/DT/raw bootstraps and native paths were reused rather than rerun.','This is a retrospective same-cohort sensitivity comparison.']}
with (OUT/'independent_review.json').open('x',encoding='utf-8') as stream:json.dump(audit,stream,indent=2,allow_nan=False);stream.write('\n')
print(json.dumps({'status':'passed','verified_unique_pins':len(verified),'maximum_absolute_differences':dict(largest)}),flush=True)
