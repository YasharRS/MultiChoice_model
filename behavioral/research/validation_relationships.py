"""Image relationships from held-out observation calibrations, without new fits.

Circuit selection already used these internal folds. These diagnostics are not
nested validation or a new independent population test. Split halves provide
descriptive human reliability and never replace pre-search discrepancy bounds.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from .selected_report import rank_relation

METRICS=('accuracy','DT','RT','C')


def aggregate_images(images):
    """Subject folds repeat the same neural path; never count them as new trials."""
    groups=defaultdict(list)
    for row in images:groups[row['source_id'],row['noise_level']].append(row)
    out=[]
    for key,rows in sorted(groups.items()):
        if len({r['label'] for r in rows})!=1:raise ValueError('Image class changed across folds')
        result=dict(source_id=key[0],noise_level=key[1],label=rows[0]['label'],folds=len(rows))
        for side in ('human','model'):
            weight=np.array([r['human']['n'] for r in rows],dtype=float);values={}
            for metric in METRICS:
                valid=np.array([r[side][metric] is not None for r in rows]);values[metric]=float(np.average([r[side][metric] for r in rows if r[side][metric] is not None],weights=weight[valid])) if valid.any() else None
            result[side]=values
        result['unique_fraction']=float(np.mean([r['model']['unique_fraction'] for r in rows]));out.append(result)
    return out


def relationships(images):
    valid=[r for r in images if all(r['model'][key] is not None for key in METRICS)]
    result={key:rank_relation([r['human'][key] for r in valid],[r['model'][key] for r in valid]) for key in METRICS}
    residuals={side:[] for side in ('human','model')}
    for key in sorted({(r['label'],r['noise_level']) for r in valid}):
        group=[r for r in valid if (r['label'],r['noise_level'])==key]
        for side in residuals:
            c=np.array([r[side]['C'] for r in group]);residuals[side].extend(c-c.mean())
    result['C_within_class_noise']=rank_relation(residuals['human'],residuals['model'])
    result['confidence_time']={side:{key:rank_relation([r[side]['C'] for r in valid],[r[side][key] for r in valid]) for key in ('DT','RT')} for side in ('human','model')}
    result['confidence_accuracy']={side:rank_relation([r[side]['C'] for r in valid],[r[side]['accuracy'] for r in valid]) for side in ('human','model')}
    return result


def human_split_reliability(rows,repetitions=200):
    subjects=sorted({r['subject_id'] for r in rows})
    if len(subjects)!=20:raise ValueError('Exactly twenty pooled subjects required')
    groups=defaultdict(dict)
    for row in rows:
        key=(row['source_id'],row['noise_level']);subject=row['subject_id']
        if subject in groups[key]:raise ValueError('Duplicate subject/image/noise observation')
        groups[key][subject]=row
    if any(set(g)!=set(subjects) for g in groups.values()):raise ValueError('Human reliability needs aligned complete twenty-person images')
    keys=sorted(groups);arrays={key:np.array([[g[s][field] for s in subjects] for _,g in sorted(groups.items())],dtype=float) for key,field in
        (('accuracy','correct'),('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100'))}
    rng=np.random.default_rng(0);records=[]
    for _ in range(repetitions):
        ids=rng.permutation(20);left,right=ids[:10],ids[10:];sample=[]
        for i,key in enumerate(keys):
            sample.append(dict(source_id=key[0],noise_level=key[1],label=groups[key][subjects[0]]['true_label_vision'],
                human={name:float(a[i,left].mean()) for name,a in arrays.items()},model={name:float(a[i,right].mean()) for name,a in arrays.items()}))
        records.append(relationships(sample))
    bounds={}
    for key in (*METRICS,'C_within_class_noise'):
        values=[r[key]['rho'] for r in records if r[key]['rho'] is not None]
        bounds[key]=dict(valid_splits=len(values),quantiles_5_50_95=np.quantile(values,[.05,.5,.95]).tolist() if values else None)
    return dict(repetitions=repetitions,seed=0,method='Disjoint balanced10/10 subject splits on the same covered images; noise derivatives remain paired',
        human_images=len(keys),bounds=bounds,pre_search_acceptance_threshold=False,scope='Descriptive image reliability; does not replace registered summary-distance human95 bounds')
