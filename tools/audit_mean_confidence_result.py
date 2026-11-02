"""Seal separate confidence gains, fixed choices/times and original acceptance."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.fit_pooled_observation import checked_protocol
from tools.kaggle_parallel_vision import write_json

METRICS=('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae')


def audit(comparison,output):
    tick=time.monotonic();cpu=time.process_time();comparison,output=Path(comparison).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent scientific reviews')
    c=read(comparison);require(c['registration']);require(c['TRAIN_review']);reg=read(c['registration']['path']);proof=read(c['TRAIN_review']['path'])
    if c['schema']!='current_mean_confidence_transfer_held_comparison_v1' or c['status']!='complete' or c['all_original_human_observations']!=25200:
        raise ValueError('Original full current-identity comparison required')
    if proof['status']!='verified' or not proof['all40context_arm_views_verified'] or proof['held_evaluation_performed'] or len(c['independent_held_replays'])!=120:
        raise ValueError('TRAIN-before-held proof and120raw replay guards required')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Held interpretation changed')
    plan=read(reg['fit_plan']['path']);fitreg=read(plan['registration']['path']);protocol=checked_protocol(fitreg['protocol']['path'])
    checks=0;summary={};original_total=0
    for task in ('3class','4class'):
        count=10800 if task=='3class' else 14400;original_total+=count;summary[task]={}
        for grouping in ('source','subject'):
            q=c['results'][task][grouping];summary[task][grouping]={}
            for arm in ('reference','pipeline'):
                summary[task][grouping][arm]={}
                for family in ('old_gap','geometry','selected','old_histogram'):
                    a=q[arm][family]
                    if not a['all_required_folds_valid'] or not a['all_observed_groups_predicted'] or len(a['folds'])!=5:
                        raise ValueError('Missing or invalid folds cannot have a complete score')
                    w=np.array([f['validation_rows'] for f in a['folds']],float)
                    if w.sum()!=count:raise ValueError('Original observations must be covered once per grouping')
                    raw={};normalized={}
                    for metric in METRICS:
                        values=[];relative=[]
                        for r in a['folds']:
                            fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==r['fold'])
                            margin=fold['accuracy_margin'] if metric=='accuracy_mae' else fold['norms'][dict(DT_mean_mae_s='DT',RT_mean_mae_s='RT',C_mean_mae='C').get(metric,metric)]
                            values.append(r['metrics'][metric]);relative.append(values[-1]/margin)
                            np.testing.assert_allclose(r['ratios'][metric],relative[-1],rtol=0,atol=1e-10)
                        raw[metric]=float(np.average(values,weights=w));normalized[metric]=float(np.average(relative,weights=w))
                        np.testing.assert_allclose(a['metrics']['weighted'][metric],raw[metric],rtol=0,atol=1e-10)
                        np.testing.assert_allclose(a['ratios_to_train_bootstrap']['weighted'][metric],normalized[metric],rtol=0,atol=1e-10)
                        if a['separate_acceptance'][metric]!=(normalized[metric]<=1):raise ValueError('Acceptance margin changed')
                        checks+=1
                    summary[task][grouping][arm][family]=dict(metrics=raw,ratios=normalized,separate_acceptance=a['separate_acceptance'])
                old=summary[task][grouping][arm]['old_gap']['metrics']
                for family in ('geometry','selected'):
                    for metric in METRICS[:-1]:
                        if summary[task][grouping][arm][family]['metrics'][metric]!=old[metric]:raise ValueError('Confidence calibration altered choices or times')
            sm=summary[task][grouping]['pipeline']['selected']['metrics'];rm=summary[task][grouping]['reference']['selected']['metrics'];nm=q['noimage']['metrics']['weighted']
            paired=dict(no_worse_than_reference={m:sm[m]<=rm[m]+1e-12 for m in METRICS},better_than_noimage={m:sm[m]<nm[m]-1e-12 for m in METRICS})
            if q['paired']['selected']['no_worse_than_reference']!=paired['no_worse_than_reference'] or q['paired']['selected']['better_than_noimage']!=paired['better_than_noimage']:
                raise ValueError('Matched control conclusion differs')
            summary[task][grouping]['paired_selected']=paired
            old=summary[task][grouping]['pipeline']['old_gap']['metrics']['C_mean_mae'];new=sm['C_mean_mae']
            ss=[r for r in c['secondary_confidence'] if r['task']==task and r['grouping']==grouping and r['arm']=='pipeline']
            summary[task][grouping]['confidence_change']=dict(old_MAE_points=old,selected_MAE_points=new,relative_error_reduction=1-new/old,
                median_image_C_spearman={f:float(np.median([r['image_mean_C_spearman'] for r in ss if r['family']==f and r['image_mean_C_spearman'] is not None])) for f in ('old_gap','selected')})
    accepted=all(all(summary[t][g]['pipeline']['selected']['separate_acceptance'].values()) and
        all(v for checks in summary[t][g]['paired_selected'].values() for v in checks.values()) for t in ('3class','4class') for g in ('source','subject'))
    result=dict(schema='sealed_current_mean_confidence_human_comparison_v1',status='verified_partial_confidence_gain_not_accepted_human_fit',
        comparison=binding(comparison),TRAIN_review=c['TRAIN_review'],registration=c['registration'],summary=summary,aggregate_metric_checks=checks,
        independent_held_replays_checked=120,all_original_observations=original_total,choices_and_old_DT_RT_unchanged=True,
        original_margins_unchanged=True,all_required_folds_valid=True,preliminary_all_endpoint_and_control_acceptance_met=accepted,
        new_fits=0,new_native_paths=0,final_identity_or_R10=False,human_fit_accepted=False,goal_complete=False,
        confidence_error_reduction_is_not_percent_humanfit=True,conditional_observer_CV_not_full_nested_pipeline=True,
        prior_ledger=binding(comparison),all_prior_costs_retained=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,source_sha256=sha(__file__))
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comparison',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();r=audit(a.comparison,a.output);print(json.dumps({k:r[k] for k in ('status','aggregate_metric_checks','preliminary_all_endpoint_and_control_acceptance_met')}))
