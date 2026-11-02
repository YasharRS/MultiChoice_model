"""Independently audit the locked K3 contrast held comparison and acceptance.

Recount raw choices, weighting, old TRAIN margins and paired controls. This
does not refit a report map, choose a contrast or reinterpret R1 as final R10.
"""
from pathlib import Path
import argparse,json,math,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from tools.fit_human_bridge_native import binding
from tools.fit_human_contrast_cases import inputs
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.audit_native_link_human_result import response_matrix
from tools.kaggle_parallel_vision import write_json

METRICS=('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae')


def align_response_matrix(matrix,groups):
    keys=[(float(g[0]),int(g[1])) for g in groups]
    if len(keys)!=len(set(keys)) or set(keys)!=set(matrix):
        raise ValueError('Response-matrix condition coverage differs')
    return np.array([matrix[key] for key in keys])


def recount(human,native):
    hm,nm=response_matrix(human,True,3),response_matrix(native,False,3)
    if set(hm)!=set(nm):raise ValueError('Raw condition coverage changed')
    jsd=[];accuracy=[]
    for key in sorted(hm):
        p,q=hm[key],nm[key];m=(p+q)/2
        jsd.append(sum(.5*x*math.log2(x/y) for a in (p,q) for x,y in zip(a,m) if x>0))
        accuracy.append(abs(p[key[1]]-q[key[1]]))
    return dict(choice_jsd=float(np.mean(jsd)),accuracy_mae=float(np.mean(accuracy))),hm,nm


def audit(comparison,output):
    tick=time.monotonic();cpu=time.process_time();comparison,output=Path(comparison).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every independent scientific review')
    c=read(comparison)
    if c['schema']!='locked_K3_contrast_R1_human_comparison_v1' or c['status']!='complete':raise ValueError('Complete K3 comparison required')
    if c['human_observations']!=10800 or c['subjects']!=20 or len(c['independent_held_replays'])!=60 or c['new_fits']:
        raise ValueError('Original cohort/fit scope differs')
    reg=read(c['registration']['path'])
    if binding(c['registration']['path'])!=c['registration'] or c['source_sha256']!=sha(ROOT/'tools/compare_human_contrast_observers.py'):
        raise ValueError('Held report source changed')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound interpretation changed')
    for key in ('fit_plan','fit_ledger','TRAIN_review','baseline_human_comparison'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Verified input changed')
    plan=read(reg['fit_plan']['path']);fitreg=read(plan['registration']['path']);proof=read(reg['TRAIN_review']['path'])
    if proof['status']!='verified' or len(proof['checked'])!=8 or proof['invalid'] or proof['held_evaluation_performed']:
        raise ValueError('Eight separately valid TRAIN calibrations are required')
    if c['TRAIN_review']!=reg['TRAIN_review'] or c['selection']!=proof['selection']:raise ValueError('Frozen contrast policy changed')
    if any(r['max_absolute_mean_error']>1e-9 for r in c['independent_held_replays']):raise ValueError('A raw mean replay failed')
    protocol=checked_protocol(fitreg['protocol']['path']);reference,heads,cases=inputs(fitreg)
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='3class']
    if len(human)!=10800 or len({r['subject_id'] for r in human})!=20:raise ValueError('Original observations changed')
    locked={r['context']:r for r in proof['selection']};summaries={};checks=0;choice_checks=0
    for grouping in ('source','subject'):
        q=c['results'][grouping];field='source_id' if grouping=='source' else 'subject_id';folds=protocol['tasks']['3class']['folds'][grouping];summaries[grouping]={}
        for arm in ('reference','c1','selected','noimage'):
            summaries[grouping][arm]={}
            for kind in (('histogram','parametric') if arm!='noimage' else ('noimage',)):
                a=q[arm] if arm=='noimage' else q[arm][kind]
                if not a['all_required_folds_valid'] or not a['all_observed_groups_predicted'] or len(a['folds'])!=5:
                    raise ValueError('No complete-fold score for invalid/missing predictions')
                weights=np.array([r['validation_rows'] for r in a['folds']],float)
                if weights.sum()!=10800:raise ValueError('Original rows not covered exactly once per grouping')
                means={};ratios={}
                for metric in METRICS:
                    raw=[];scaled=[]
                    for row in a['folds']:
                        f=next(f for f in folds if f['fold']==row['fold'])
                        margin=f['accuracy_margin'] if metric=='accuracy_mae' else f['norms'][dict(DT_mean_mae_s='DT',RT_mean_mae_s='RT',C_mean_mae='C').get(metric,metric)]
                        raw.append(row['metrics'][metric]);scaled.append(raw[-1]/margin)
                        if abs(scaled[-1]-row['ratios'][metric])>1e-10:raise ValueError('Original TRAIN margin changed')
                    means[metric]=float(np.average(raw,weights=weights));ratios[metric]=float(np.average(scaled,weights=weights))
                    if abs(means[metric]-a['metrics']['weighted'][metric])>1e-10 or abs(ratios[metric]-a['ratios_to_train_bootstrap']['weighted'][metric])>1e-10:
                        raise ValueError('Aggregate arithmetic differs')
                    if a['separate_acceptance'][metric]!=(ratios[metric]<=1):raise ValueError('Endpoint acceptance changed')
                    checks+=1
                summaries[grouping][arm][kind]=dict(metrics=means,ratios=ratios,separate_acceptance={m:ratios[m]<=1 for m in METRICS})
        for fold in folds:
            name=grouping+'_'+str(fold['fold']);selection=locked[name];held=[r for r in human if r[field] in fold['validation_ids']]
            selected=heads.get(name,reference)
            if selection['contrast_fraction']!=1.:
                candidate=next(v for v in cases.values() if v['context']==name and v['contrast_fraction']==selection['contrast_fraction'])
                selected=read_native(candidate['endpoint']['path'])
            for arm,all_native in [('reference',reference),('c1',heads.get(name,reference)),('selected',selected)]:
                nv=[r for r in all_native if r['source_id'] in fold['validation_ids']] if grouping=='source' else all_native
                metrics,hm,nm=recount(held,nv);saved=next(r for r in q['native_choices'][arm] if r['fold']==fold['fold'])
                for metric,value in metrics.items():np.testing.assert_allclose(value,saved['metrics'][metric],rtol=0,atol=1e-10)
                np.testing.assert_allclose(align_response_matrix(hm,saved['condition_groups']),saved['human_response_matrix'],rtol=0,atol=1e-10)
                np.testing.assert_allclose(align_response_matrix(nm,saved['condition_groups']),saved['native_response_matrix'],rtol=0,atol=1e-10)
                choice_checks+=2
        paired={}
        sm=summaries[grouping]['selected']['parametric']['metrics'];nm=summaries[grouping]['noimage']['noimage']['metrics']
        for other in ('reference','c1'):
            rm=summaries[grouping][other]['parametric']['metrics']
            values=dict(no_worse_than_reference={m:sm[m]<=rm[m]+1e-12 for m in METRICS},better_than_noimage={m:sm[m]<nm[m]-1e-12 for m in METRICS})
            if any(q['paired']['parametric'][other][k]!=v for k,v in values.items()):raise ValueError('Paired comparison differs')
            paired[other]=values
        summaries[grouping]['paired_primary']=paired
    accepted=all(all(summaries[g]['selected']['parametric']['separate_acceptance'].values()) and
        all(v for values in summaries[g]['paired_primary']['reference'].values() for v in values.values()) for g in ('source','subject'))
    result=dict(schema='sealed_K3_contrast_human_comparison_v1',status='verified_preliminary_endpoints' if accepted else 'verified_not_accepted_human_fit',
        comparison=binding(comparison),registration=c['registration'],TRAIN_review=c['TRAIN_review'],original_protocol=fitreg['protocol'],native_bank=fitreg['native_bank'],
        summary=summaries,independent_arithmetic_checks=checks,independent_raw_choice_checks=choice_checks,
        raw_mean_replays_checked=60,original_human_observations=10800,subjects=20,all_required_folds_valid=True,
        preliminary_endpoint_and_control_acceptance_met=accepted,context_specific_pipeline_not_final_identity=True,
        same_cohort_adaptive_internal_validation=True,actual_repeats_per_head_per_image=1,final_R10_confirmation=False,
        new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False,
        prior_ledger=binding(comparison),all_prior_costs_retained=True,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,source_sha256=sha(__file__))
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--comparison',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    a=parser.parse_args();r=audit(a.comparison,a.output);print(json.dumps({k:r[k] for k in ('status','independent_arithmetic_checks','independent_raw_choice_checks','preliminary_endpoint_and_control_acceptance_met')}))
