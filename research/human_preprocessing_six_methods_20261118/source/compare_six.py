"""Six confirmed independent policies; reuse sealed results,score new RT removal."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
BASE=Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making')
sys.path.insert(0,str(BASE/'Multichoice_goal38_restart'))
from behavioral.research import pooled_protocol as pp


def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p)
    with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(p.resolve()),sha256=sha,bytes=p.stat().st_size)
def checked(ref):
    if pin(ref['path'])['sha256']!=ref['sha256']:raise ValueError('Changed input '+ref['path'])
    return Path(ref['path'])
def save(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def compute_margins(grid,seed):
    rng=np.random.default_rng(seed);samples={key:[] for key in pp.FLOORS}
    for _ in range(200):
        sources=[rng.integers(len(s),size=36) for s in grid['sources']]
        a=pp.grid_summary(grid,rng.integers(20,size=20),sources)
        b=pp.grid_summary(grid,rng.integers(20,size=20),sources)
        for key,value in pp.discrepancies(a,b).items():samples[key].append(value)
    return {key:max(pp.FLOORS[key],float(np.quantile(values,.95))) for key,values in samples.items()},samples


def score(human,native,limits):
    choices=np.asarray(native['matrix'])
    predicted=dict(matrix=choices,accuracy=np.asarray(native['accuracy_percent']).T.reshape(-1)/100,
        DT=np.asarray(native['DT_ms']).T.reshape(-1)/1000,C=np.asarray(native['C']).T.reshape(-1),RT=human['RT'])
    err=pp.discrepancies(human,predicted)
    return dict(choice_JSD=err['choice_jsd'],accuracy_MAE_pp=100*err['accuracy'],
        DT_MAE_ms=1000*err['DT'],C_MAE_0_100=err['C'],RT_MAE_ms=None,
        RT_error_unavailable_reason='No frozen model RT report',
        within_HH=dict(accuracy=err['accuracy']<=limits['accuracy'],DT=err['DT']<=limits['DT'],
                       C=err['C']<=limits['C'],choice_JSD=err['choice_jsd']<=limits['choice_jsd']))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input-root',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();root,out=args.input_root,args.output
    if (out/'report.json').exists() or (out/'new_exclusions_private.json').exists():raise FileExistsError('Fresh output required')
    protocol=read(out/'protocol.json')
    three_path=root/'human_preprocessing_threeway_20261117_01/report.json';three=read(three_path)
    review_path=three_path.parent/'independent_review.json';review=read(review_path)
    if review['status']!='passed' or review['report_sha256']!=pin(three_path)['sha256']:raise ValueError('Unsealed previous comparison')
    whole=read(checked(three['prior_whole_trial_report']))
    DT_threshold_receipt=read(checked(whole['fixed_exclusion_source']))
    all_prior_DT_flags=set(DT_threshold_receipt['primary_excluded_trial_ids'])
    receipt=read(checked(three['mask_freeze_receipt']))
    private_path=checked(receipt['private_masks']);private=read(private_path)
    source=checked(three['source'])
    if pin(source)['sha256']!=protocol['source_sha256']:raise ValueError('Wrong canonical source')
    rows=pp.read_rows(source)
    if len(rows)!=25200 or len({r['trial_id'] for r in rows})!=25200:raise ValueError('Human support changed')
    masks={};tasks={};new_resamples={}
    for task,old in three['tasks'].items():
        part=[r for r in rows if r['task']==task];k=len(old['classes'])
        dt=set(private['tasks'][task]['reasons']['DT_extreme_slow'])
        rt=set(private['tasks'][task]['reasons']['RT_extreme_slow'])
        invalid_dt={r['trial_id'] for r in part if not r['valid_DT'] or not np.isfinite(r['decision_time_s']) or r['decision_time_s']<=0}
        invalid_rt={r['trial_id'] for r in part if not r['valid_RT'] or not np.isfinite(r['reaction_time_s']) or r['reaction_time_s']<=0}
        invalid_choice={r['trial_id'] for r in part if not r['valid_choice'] or r['choice_vision'] not in range(k)}
        invalid_C={r['trial_id'] for r in part if not r['valid_C'] or not np.isfinite(r['confidence_0_100']) or not 0<=r['confidence_0_100']<=100
                   or r['source_context_valid']!='True' or r['vision_match_status']!='matched'}
        if invalid_dt or invalid_rt or invalid_choice or invalid_C:raise ValueError('Unexpected new invalidity;do not silently reuse raw scores')
        expected_DT={r['trial_id'] for r in part if r['trial_id'] in all_prior_DT_flags}
        if dt!=expected_DT:raise ValueError('DT mask changed relative to independently sealed previous branch')
        masks[task]=dict(DT_whole_trial=sorted(dt|invalid_dt),RT_whole_trial=sorted(rt|invalid_rt),
                         choice_whole_trial=sorted(invalid_choice),C_whole_trial=sorted(invalid_C))
    save(out/'new_exclusions_private.json',dict(protocol=pin(out/'protocol.json'),source=pin(source),
        original_masks=pin(private_path),tasks=masks,new_thresholds=0))
    save(out/'mask_receipt.json',dict(protocol=pin(out/'protocol.json'),source=pin(source),
        private=pin(out/'new_exclusions_private.json'),mask_origin=pin(private_path),
        counts={t:{n:len(ids) for n,ids in v.items()} for t,v in masks.items()},frozen_before_new_scores=True))
    for task,old in three['tasks'].items():
        k=len(old['classes']);raw=old['branches']['raw'];part=[r for r in rows if r['task']==task]
        cases={'1':copy.deepcopy(old['branches']['roshan_variance_C_only']),
               '2':copy.deepcopy(old['branches']['invalid_C_only']),
               '5':copy.deepcopy(raw),'6':copy.deepcopy(raw)}
        # Prior whole-DT branch is the exact independently verified omission of15/76rows.
        dtold=whole['tasks'][task]['variants']['whole_trial'];DTremoved=set(masks[task]['DT_whole_trial'])
        dtpart=[r for r in part if r['trial_id'] not in DTremoved]
        dgrid=pp.make_grid(dtpart,k);ds=pp.grid_summary(dgrid)
        for field,saved in [('DT','human_DT_s'),('RT','human_RT_s'),('C','human_confidence'),('accuracy','human_accuracy')]:
            np.testing.assert_allclose(ds[field].reshape(5,k).T,dtold[saved],atol=1e-12,rtol=0)
        cases['3']=dict(retained_rows=len(dtpart),subjects=20,
            endpoint_valid_counts={flag:sum(r[flag] for r in dtpart) for flag in ('valid_choice','valid_DT','valid_RT','valid_C')},
            images_by_endpoint={f:len({r['vision_sample_index'] for r in dtpart}) for f in ('choice','DT','RT','C')},
            human={f:ds[f].reshape(5,k).T.tolist() for f in ('accuracy','DT','RT','C')},
            model=copy.deepcopy(raw['model']),margins=dtold['margins'],metrics={})
        # Recover response matrices from exact pinned scored reports,not inferred accuracy.
        previous_conf=read(checked(three['prior_confidence_report']))
        native_path=checked(previous_conf['tasks'][task]['native_report']);nr=read(native_path)
        measured=[s for s in nr['measured_reports'] if s.get('parameters')==old['native_model']['parameters'] and s.get('repeat_ids')==[0,1,2]
                  and s.get('actual_native_objective') and s.get('native_controls_eligible') and s.get('complete_coverage')]
        if len(measured)!=1:raise ValueError('Exact eligible native score required')
        native={}
        for arm in ('candidate','reference'):
            native[arm]=copy.deepcopy(raw['model'][arm])
            conditions={(r['noise_level'],r['label']):r for r in measured[0]['arms'][arm]['conditions']}
            native[arm]['matrix']=[conditions[n,c]['model_response'] for n in pp.NOISES for c in range(k)]
            cases['3']['metrics'][arm]=score(ds,native[arm],dtold['margins'])
            for oldkey,newkey in [('accuracy_mae','accuracy_MAE_pp'),('DT_mean_mae_s','DT_MAE_ms'),('C_mean_mae','C_MAE_0_100'),('choice_jsd','choice_JSD')]:
                factor=100 if oldkey=='accuracy_mae' else 1000 if oldkey=='DT_mean_mae_s' else 1
                np.testing.assert_allclose(cases['3']['metrics'][arm][newkey],dtold['metrics'][arm][oldkey]*factor,atol=1e-10,rtol=0)
        rtremove=set(masks[task]['RT_whole_trial']);rtpart=[r for r in part if r['trial_id'] not in rtremove]
        rgrid=pp.make_grid(rtpart,k);rs=pp.grid_summary(rgrid)
        limits,samples=compute_margins(rgrid,3003475188 if k==3 else 3791137992);new_resamples[task]=samples
        cases['4']=dict(retained_rows=len(rtpart),subjects=len(rgrid['subjects']),
            endpoint_valid_counts={flag:sum(r[flag] for r in rtpart) for flag in ('valid_choice','valid_DT','valid_RT','valid_C')},
            images_by_endpoint={f:len({r['vision_sample_index'] for r in rtpart}) for f in ('choice','DT','RT','C')},
            human={f:rs[f].reshape(5,k).T.tolist() for f in ('accuracy','DT','RT','C')},
            model=copy.deepcopy(raw['model']),margins=limits,
            metrics={arm:score(rs,native[arm],limits) for arm in ('candidate','reference')})
        case_notes={'1':('Roshan_C_only',0),'2':('invalid_C_endpoint_only',0),
                    '3':('DT_trigger_whole_trial',len(DTremoved)),'4':('RT_trigger_whole_trial',len(rtremove)),
                    '5':('invalid_choice_whole_trial',0),'6':('invalid_C_whole_trial',0)}
        for ident,(name,count) in case_notes.items():
            c=cases[ident];c['method_number']=int(ident);c['method_name']=name;c['removed_whole_trials']=count
            c['identical_to_raw']=all(np.array_equal(c['human'][f],raw['human'][f]) for f in ('accuracy','DT','RT','C'))
            c['newly_computed']=ident=='4'
        tasks[task]=dict(name=old['name'],classes=old['classes'],native_model=old['native_model'],
            repeat_ids=old['repeat_ids'],confidence_map=old['confidence_map'],raw=raw,
            methods={i:cases[i] for i in map(str,range(1,7))},
            separate_OR_union_control=old['branches']['any_endpoint_whole_trial'])
        print(json.dumps(dict(task=task,new_RT_trial_removal=len(rtremove),candidate=cases['4']['metrics']['candidate'])),flush=True)
    save(out/'RT_human_human_resamples.json',dict(iterations=200,samples=new_resamples))
    save(out/'report.json',dict(schema='six_independent_preprocessing_methods_comparison_v1',
        protocol=pin(out/'protocol.json'),code=pin(__file__),source=pin(source),
        threeway_report=pin(three_path),threeway_review=pin(review_path),
        DT_whole_trial_report=three['prior_whole_trial_report'],mask_receipt=pin(out/'mask_receipt.json'),
        RT_resamples=pin(out/'RT_human_human_resamples.json'),tasks=tasks,
        new_thresholds=0,new_model_fits=0,new_native_paths=0,new_observer_fits=0,
        only_new_behavioral_scoring='Method4RT-trigger whole-trial;all other exact cases reused and verified',
        original_observations_modified=0,primary_dataset_replaced=False))


if __name__=='__main__':main()
