"""Human split-half/source-bootstrap reference for image-specific patterns.

Diagnosis only: no fitted model, no revised acceptance threshold, and no neural
trials. Twenty people are divided10/10; sources are sampled within class, with
all five noise derivatives retained together. Raw observations are unchanged.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import spearmanr
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows

FIELDS=('confidence_0_100','decision_time_s','reaction_time_s')


def rho(a,b):
    a=np.round(np.asarray(a,float),10);b=np.round(np.asarray(b,float),10)
    return float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a)>1e-9 and np.ptp(b)>1e-9 else None


def residualize(values,conditions):
    result=np.asarray(values,float).copy()
    for condition in set(conditions):
        ids=np.array([c==condition for c in conditions]);result[ids]-=result[ids].mean()
    return result


def measure(first,second,conditions):
    a,b=first[:,0],second[:,0]
    return dict(C_image_rho=rho(a,b),C_within_class_noise_rho=rho(residualize(a,conditions),residualize(b,conditions)),
        DT_image_rho=rho(first[:,1],second[:,1]),RT_image_rho=rho(first[:,2],second[:,2]),
        C_mean_image_MAE=float(np.mean(abs(a-b))),DT_log_mean_image_MAE=float(np.mean(abs(np.log(first[:,1])-np.log(second[:,1])))),
        RT_log_mean_image_MAE=float(np.mean(abs(np.log(first[:,2])-np.log(second[:,2])))),
        C_DT_rho_first=rho(a,first[:,1]),C_DT_rho_second=rho(b,second[:,1]),
        C_RT_rho_first=rho(a,first[:,2]),C_RT_rho_second=rho(b,second[:,2]))


def source_indices(keys,labels,rng):
    sources=sorted({key[0] for key in keys});source_class={key[0]:int(label) for key,label in zip(keys,labels)}
    ids={s:[i for i,key in enumerate(keys) if key[0]==s] for s in sources};selected=[]
    for label in sorted(set(source_class.values())):
        group=[s for s in sources if source_class[s]==label]
        for source in rng.choice(group,size=len(group),replace=True):selected.extend(ids[source])
    return np.asarray(selected,int)


def summarize(values):
    return {key:dict(n=len(good),mean=float(np.mean(good)),q025=float(np.quantile(good,.025)),median=float(np.median(good)),q975=float(np.quantile(good,.975)))
        for key in values[0] if (good:=[r[key] for r in values if r[key] is not None])}


def audit(human_root,task,pilot_fit,output,draws=200):
    human_root,pilot_fit,output=map(Path,(human_root,pilot_fit,output))
    if output.exists():raise FileExistsError('Preserve human-only references separately')
    prior=read(pilot_fit)
    if prior['binding']['cohort_sha256']!=sha(human_root/'cohort.json') or prior['binding']['trials_sha256']!=sha(human_root/'trials.csv'):
        raise ValueError('Human cohort/protocol changed')
    rows=load_rows(human_root,task);subjects=sorted({r['subject_id'] for r in rows});keys=sorted({(r['source_id'],float(r['noise_level'])) for r in rows})
    if len(subjects)!=20 or len(keys)!=180*int(task[0]) or len(rows)!=20*len(keys):raise ValueError('Full20-person five-noise observations required')
    lookup={(r['subject_id'],r['source_id'],float(r['noise_level'])):r for r in rows};labels=np.array([lookup[subjects[0],*key]['true_label_vision'] for key in keys])
    array=np.array([[[lookup[person,*key][field] for field in FIELDS] for key in keys] for person in subjects],float)
    if not np.isfinite(array).all() or np.any(array[:,:,1:]<=0) or np.any(array[:,:,2]<array[:,:,1]) or np.any((array[:,:,0]<0)|(array[:,:,0]>100)):
        raise ValueError('Do not impute/drop invalid human values in this audit')
    for person in subjects:
        if any(lookup[person,*key]['true_label_vision']!=label for key,label in zip(keys,labels)):raise ValueError('Human image class mismatch')
    pilot=set(prior['binding']['folds']['source']);scopes={'full':np.arange(len(keys)),'current_pilot':np.array([i for i,key in enumerate(keys) if key[0] in pilot])}
    result=dict(schema='human_image_split_half_reference_v1',task=task,status='complete',cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        pilot_fit=str(pilot_fit.resolve()),pilot_fit_sha256=sha(pilot_fit),code_sha256=sha(__file__),subjects=20,split_sizes=[10,10],draws=draws,seed=0,scopes={},
        resampling='Subject random10/10partition; source bootstrap within each class, all five noise versions kept together. Separate full and current-pilot references.',
        interpretation='Human-only descriptive reliability, not a model score, biological information bound or independent population test. No criterion or model-selection loss changed.',
        model_selection_allowed=False,fit_parameters_changed=False,registered_acceptance_changed=False,new_neural_paths=0,goal_complete=False)
    for name,scope in scopes.items():
        a=array[:,scope];ks=[keys[i] for i in scope];ys=labels[scope];rng=np.random.default_rng(0);records=[]
        for draw in range(draws):
            order=rng.permutation(20);ids=source_indices(ks,ys,rng)
            first=a[order[:10]][:,ids].mean(axis=0);second=a[order[10:]][:,ids].mean(axis=0)
            conditions=[(int(ys[i]),ks[i][1]) for i in ids]
            records.append(measure(first,second,conditions))
        result['scopes'][name]=dict(images=len(scope),sources=len({key[0] for key in ks}),human_trials=20*len(scope),summary=summarize(records),draw_metrics=records)
    output.parent.mkdir(parents=True,exist_ok=True);write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','pilot-fit','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=audit(a.human_root,a.task,a.pilot_fit,a.output)
    print(json.dumps(dict(task=a.task,summary={s:v['summary'] for s,v in r['scopes'].items()},goal_complete=False)))
