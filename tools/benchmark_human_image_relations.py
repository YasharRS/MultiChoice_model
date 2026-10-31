"""Human-human image-pattern reliability, separate from marginal fit bands.

All noises of a source are resampled together within class. Disjoint balanced
halves of the20 subjects give independent human means for each draw. This is
an ancillary descriptive benchmark, never a revised marginal-loss threshold.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import spearmanr
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows

FIELDS={'accuracy':'correct','DT':'decision_time_s','RT':'reaction_time_s','C':'confidence_0_100'}


def rho(x,y):
    # A nanosecond /1e-9 rating unit is far below either measurement scale.
    # This prevents arithmetic jitter from assigning ranks to numerical ties.
    x,y=np.round(np.asarray(x,float),9),np.round(np.asarray(y,float),9)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or len(np.unique(x))<2 or len(np.unique(y))<2:return None
    return float(spearmanr(x,y).statistic)


def matrices(rows,k):
    subjects=sorted({r['subject_id'] for r in rows});keys=sorted({(r['source_id'],float(r['noise_level'])) for r in rows})
    if len(subjects)!=20 or len(keys)!=180*k or len(rows)!=3600*k:raise ValueError('All20 subjects and all original noisy stimuli required')
    si={s:i for i,s in enumerate(subjects)};ki={key:i for i,key in enumerate(keys)}
    arrays={name:np.full((20,len(keys)),np.nan) for name in FIELDS};seen=set();labels={}
    for r in rows:
        key=r['source_id'],float(r['noise_level']);position=si[r['subject_id']],ki[key]
        if position in seen:raise ValueError('Repeated human stimulus observations require an explicit different protocol')
        seen.add(position);labels[key]=r['true_label_vision']
        for name,field in FIELDS.items():arrays[name][position]=r[field]
    if any(not np.isfinite(a).all() for a in arrays.values()):raise ValueError('No imputation of missing human outcomes')
    return keys,np.array([labels[key] for key in keys]),arrays


def centered(values,conditions):
    output=np.asarray(values,float).copy()
    for condition in np.unique(conditions):
        ids=conditions==condition;output[ids]-=output[ids].mean()
    return output


def run(human_root,task,output,repetitions=200,seed=0,fit_root=None):
    human_root,output=map(Path,(human_root,output))
    if output.exists():raise FileExistsError('Keep human reference distributions immutable')
    rows=load_rows(human_root,task);k=int(task[0]);keys,labels,arrays=matrices(rows,k);rng=np.random.default_rng(seed)
    sources={c:sorted({s for (s,n),label in zip(keys,labels) if label==c}) for c in range(k)}
    lookup={s:[i for i,key in enumerate(keys) if key[0]==s] for items in sources.values() for s in items}
    if any(len(v)!=5 for v in lookup.values()):raise ValueError('Every source must retain all five noise levels')
    noise=np.array([n for s,n in keys]);levels=sorted(set(noise));conditions=labels*5+np.array([levels.index(n) for n in noise]);records=[]
    for repeat in range(repetitions):
        people=rng.permutation(20);ids=np.array([i for c in range(k) for s in rng.choice(sources[c],len(sources[c]),replace=True) for i in lookup[s]],int)
        metrics={}
        for name,a in arrays.items():
            left,right=a[people[:10]].mean(axis=0)[ids],a[people[10:]].mean(axis=0)[ids]
            metrics[name]=dict(overall=rho(left,right),within_class_noise=rho(centered(left,conditions[ids]),centered(right,conditions[ids])))
        records.append(dict(repeat=repeat,metrics=metrics))
    summary={}
    for name in FIELDS:
        summary[name]={}
        for scope in ('overall','within_class_noise'):
            valid=[r['metrics'][name][scope] for r in records if r['metrics'][name][scope] is not None]
            summary[name][scope]=dict(valid_draws=len(valid),median=float(np.median(valid)),q025=float(np.quantile(valid,.025)),q975=float(np.quantile(valid,.975))) if valid else dict(valid_draws=0,status='constant_or_undefined')
    result=dict(schema='pooled_human_image_relationship_reference_v1',task=task,repetitions=repetitions,seed=seed,
        human_trials=len(rows),subjects=20,stimuli=len(keys),source_images=len(lookup),summary=summary,draws=records,
        cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        marginal_human_fit_bands_changed=False,no_model_selected=True,no_neural_simulation=True,
        scope='Ancillary human-human image-pattern reference from disjoint10/10 subject halves and class-stratified source resampling. Does not establish model equivalence or independent generalization.')
    if fit_root:
        p=Path(fit_root)/'pooled_refit.json';fit=read(p)
        if fit['status']!='converged' or fit['task']!=task:raise ValueError('Complete pooled refit required')
        images=[r for r in fit['diagnostics']['images'] if all(r['model'].get(name) is not None for name in ('accuracy','DT','RT','C'))]
        result['pooled_model_descriptive']=dict(path=str(p.resolve()),sha256=sha(p),images_with_unique_responses=len(images),
            metrics={name:rho([r['human'][name] for r in images],[r['model'][name] for r in images]) for name in FIELDS},
            note='Descriptive fit on the same20 subjects. Undefined neural outcomes are not imputed. This is not a held-out image-pattern acceptance test.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','task','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--repetitions',type=int,default=200);p.add_argument('--seed',type=int,default=0);p.add_argument('--fit-root')
    a=p.parse_args();r=run(a.human_root,a.task,a.output,a.repetitions,a.seed,a.fit_root)
    print(json.dumps(dict(task=r['task'],summary=r['summary'],model=r.get('pooled_model_descriptive'))))
