"""Independent arithmetic/choice audit of the completed K4 human comparison.

Does not optimize, choose a head or change the original human-human margins.
Recounts original responses and native choices, including ownTRAIN transfer.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,math,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from tools.fit_native_link_observers import check_native,binding
from tools.fit_pooled_observation import checked_protocol
from tools.kaggle_parallel_vision import write_json

METRICS=('choice_jsd','accuracy_mae','DT_mean_mae_s','RT_mean_mae_s','C_mean_mae')


def response_matrix(rows,human,k=4):
    cells=defaultdict(list)
    for r in rows:
        if human and str(r['valid_choice']).lower() not in ('true','1'):continue
        cells[float(r['noise_level']),int(r['true_label_vision'] if human else r['label'])].append(r)
    result={}
    for key,values in cells.items():
        groups=defaultdict(Counter)
        for r in values:groups[r['subject_id'] if human else 'native'][r['source_id']]+=1
        vector=np.zeros(k+2)
        for r in values:
            subject=r['subject_id'] if human else 'native';sources=groups[subject];choice=int(r['choice_vision'] if human else r['choice'])
            column=choice if choice>=0 else k if str(r.get('tie',False)).lower() in ('true','1') else k+1
            if not 0<=column<k+2:raise ValueError('Response outside original categories')
            vector[column]+=1/(len(groups)*len(sources)*sources[r['source_id']])
        result[key]=vector/vector.sum()
    return result


def choice_metrics(human,native):
    hm,nm=response_matrix(human,True),response_matrix(native,False)
    if set(hm)!=set(nm):raise ValueError('Native/human condition coverage differs')
    errors=[];accuracy=[]
    for key in sorted(hm):
        p,q=hm[key],nm[key];m=(p+q)/2
        errors.append(sum(.5*x*math.log2(x/y) for a in (p,q) for x,y in zip(a,m) if x>0))
        accuracy.append(abs(p[key[1]]-q[key[1]]))
    return dict(choice_jsd=float(np.mean(errors)),accuracy_mae=float(np.mean(accuracy)))


def audit(comparison_path,output):
    comparison_path,output=Path(comparison_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scientific review')
    c=read(comparison_path)
    if c['schema']!='native_link_K4_native_R1_human_comparison_v1' or c['status']!='complete':raise ValueError('Complete K4 comparison required')
    if c['human_observations']!=14400 or c['subjects']!=20 or len(c['independent_held_replays'])!=40:raise ValueError('Original scope changed')
    reg=read(c['registration']['path'])
    if binding(c['registration']['path'])!=c['registration']:raise ValueError('Registration changed')
    ledger=read(c['observer_ledger']['path']);plan=read(ledger['plan']['path']);proof=read(c['TRAIN_review']['path'])
    if binding(c['observer_ledger']['path'])!=c['observer_ledger'] or binding(c['TRAIN_review']['path'])!=c['TRAIN_review']:raise ValueError('Sealed observations changed')
    if proof['status']!='verified' or len(proof['checked'])!=40 or proof['invalid'] or proof['held_evaluation_performed']:raise ValueError('All40TRAIN calibrations must be independently valid first')
    protocol=checked_protocol(reg['protocol']['path']);reference,heads=check_native(plan['native_bank']['path'],reg)
    humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class']
    if len(humans)!=14400 or len({r['subject_id'] for r in humans})!=20:raise ValueError('Original rows/cohort changed')
    checks=0;train_transfer=[];summaries={}
    for grouping in ('source','subject'):
        q=c['results'][grouping];field='source_id' if grouping=='source' else 'subject_id';folds=protocol['tasks']['4class']['folds'][grouping]
        summaries[grouping]={}
        for arm in ('reference','pipeline','noimage'):
            summaries[grouping][arm]={}
            families=('histogram','parametric') if arm!='noimage' else ('noimage',)
            for kind in families:
                a=q[arm][kind] if arm!='noimage' else q[arm]
                if not a['all_required_folds_valid'] or not a['all_observed_groups_predicted'] or len(a['folds'])!=5:raise ValueError('Incomplete scored groups')
                weights=np.array([r['validation_rows'] for r in a['folds']],float)
                if weights.sum()!=14400:raise ValueError('Original observations not covered once in this grouping')
                means={};ratios={}
                for m in METRICS:
                    raw=[];scaled=[]
                    for r in a['folds']:
                        f=next(f for f in folds if f['fold']==r['fold'])
                        margin=f['accuracy_margin'] if m=='accuracy_mae' else f['norms'][dict(DT_mean_mae_s='DT',RT_mean_mae_s='RT',C_mean_mae='C').get(m,m)]
                        raw.append(r['metrics'][m]);scaled.append(r['metrics'][m]/margin)
                        if abs(r['ratios'][m]-scaled[-1])>1e-10:raise ValueError('Fold margin differs from original protocol')
                    means[m]=float(np.average(raw,weights=weights));ratios[m]=float(np.average(scaled,weights=weights))
                    if abs(means[m]-a['metrics']['weighted'][m])>1e-10 or abs(ratios[m]-a['ratios_to_train_bootstrap']['weighted'][m])>1e-10:raise ValueError('Aggregate arithmetic differs')
                    if a['separate_acceptance'][m]!=(ratios[m]<=1):raise ValueError('Acceptance was not the original separate margin')
                    checks+=1
                summaries[grouping][arm][kind]=dict(metrics=means,ratios=ratios,separate_acceptance={m:ratios[m]<=1 for m in METRICS})
        for f in folds:
            name=grouping+'_'+str(f['fold']);train=[r for r in humans if r[field] in f['train_ids']];held=[r for r in humans if r[field] in f['validation_ids']]
            nf=lambda rows:[r for r in rows if r['source_id'] in f['train_ids']] if grouping=='source' else rows
            nv=lambda rows:[r for r in rows if r['source_id'] in f['validation_ids']] if grouping=='source' else rows
            for arm,rows in (('reference',reference),('pipeline',heads[name])):
                actual=choice_metrics(held,nv(rows));saved=next(r for r in q['native_choices'][arm] if r['fold']==f['fold'])['metrics']
                if any(abs(actual[m]-saved[m])>1e-10 for m in actual):raise ValueError('Independent raw held response recount differs')
                checks+=2
            old,new=choice_metrics(train,nf(reference)),choice_metrics(train,nf(heads[name]))
            train_transfer.append(dict(context=name,reference=old,human_head=new,nonworse_JSD_and_accuracy=all(new[m]<=old[m]+1e-12 for m in old)))
        sm=summaries[grouping]['pipeline']['parametric']['metrics'];rm=summaries[grouping]['reference']['parametric']['metrics'];nm=summaries[grouping]['noimage']['noimage']['metrics']
        paired=dict(no_worse_than_reference={m:sm[m]<=rm[m]+1e-12 for m in METRICS},better_than_noimage={m:sm[m]<nm[m]-1e-12 for m in METRICS})
        if any(q['paired']['parametric'][name]!=v for name,v in paired.items()):raise ValueError('Fair paired comparison differs')
        summaries[grouping]['paired_primary']=paired
    accepted=all(all(summaries[g]['pipeline']['parametric']['separate_acceptance'].values()) and
        all(v for values in summaries[g]['paired_primary'].values() for v in values.values()) for g in ('source','subject'))
    result=dict(schema='sealed_K4_native_link_human_comparison_v1',status='verified_preliminary_human_fit' if accepted else 'verified_not_accepted_human_fit',
        comparison=binding(comparison_path),TRAIN_review=c['TRAIN_review'],observer_ledger=c['observer_ledger'],registration=c['registration'],
        original_protocol=binding(reg['protocol']['path']),native_bank=plan['native_bank'],independent_arithmetic_checks=checks,
        human_observations=14400,subjects=20,actual_native_paths=7200,actual_repeats_per_head_per_image=1,summary=summaries,
        ownTRAIN_native_transfer=train_transfer,all40calibrations_converged=True,calibration_changed_native_choices=False,
        preliminary_endpoint_and_control_acceptance_met=accepted,human_fit_accepted=False,context_specific_pipeline_not_final_identity=True,
        same_cohort_adaptive_internal_validation=True,final_R10_confirmation=False,overall_goal_complete=False,goal_complete=False,
        new_fits=0,source_sha256=sha(__file__))
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comparison',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.comparison,a.output)
    print(json.dumps({k:r[k] for k in ('status','independent_arithmetic_checks','all40calibrations_converged','preliminary_endpoint_and_control_acceptance_met')}))
