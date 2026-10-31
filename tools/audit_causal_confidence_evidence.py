"""Compare fixed causal incoming-evidence summaries with native Wang endpoints.

Descriptive same-cohort diagnosis only: no calibration or best feature selection.
Incoming evidence is integrated only up to the neural decision for causal fields.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.protocol import contrast
from bridge.evidence_capsule import EvidenceCapsule
from tools.fit_coupling_humans import load_bank
from tools.audit_human_image_reliability import rho,residualize


def integrate_before(rates,boundaries_s,decision_s):
    rates=np.asarray(rates,float);bounds=np.asarray(boundaries_s,float)
    if (rates.ndim!=2 or bounds.shape!=(len(rates)+1,) or not np.isfinite(rates).all()
            or np.any(rates<0) or not np.isfinite(bounds).all() or bounds[0]!=0
            or np.any(np.diff(bounds)<=0) or not np.isfinite(decision_s) or decision_s<0):
        raise ValueError('Nonnegative aligned rates, bin boundaries and decision time required')
    durations=np.clip(decision_s-bounds[:-1],0,np.diff(bounds))
    return durations@rates


def unique_choice(values):
    a=np.asarray(values);k=len(a)
    if not np.any(a>0):return k+1
    maxima=np.flatnonzero(a==a.max())
    return int(maxima[0]) if len(maxima)==1 else k


def audit(bank_path,human_root,view_ids,output):
    bank_path,human_root,output=map(lambda p:Path(p).resolve(),(bank_path,human_root,output))
    if output.exists():raise FileExistsError('Preserve each causal evidence diagnostic')
    bank,human,native,controls,coverage=load_bank(bank_path,human_root);task=bank['task'];k=int(task[0])
    if len(set(view_ids))!=len(view_ids):raise ValueError('Distinct prespecified view IDs required')
    views=[next(v for v in bank['views'] if v['id']==name) for name in view_ids]
    jobs=Path(bank['source_jobs'])
    if sha(jobs)!=bank['source_jobs_sha256']:raise ValueError('Source native experiment changed')
    job=next(j for j in read(jobs)['jobs'] if j['tasks']==[task]);origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:raise ValueError('Evidence origin changed')
    capsule=EvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
    humans=defaultdict(list)
    for r in human:humans[r['source_id'],r['noise_level']].append(r)
    records={};summaries={}
    for view in views:
        v=bank['views'].index(view);setting=view['setting'];case=setting['evidence_case']
        bounds=(np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1-50)/1000
        matrix=np.zeros((k,k+2),int);prefix_matrices={n:matrix.copy() for n in (5,10,15,20,25,30)};rows=[]
        for row in native[v]:
            h=humans[row['source_id'],row['noise_level']]
            if len(h)!=20:raise ValueError('Exactly20 human observations per image/noise required')
            rates=contrast(capsule.evidence(case,row)[None],setting['contrast'])[0]*capsule.gain_hz(case,setting['gain'])
            full=integrate_before(rates,bounds,bounds[-1]);rank=np.sort(full)
            features=dict(full_input_margin=float(rank[-1]-rank[-2]),neural_gap=row['gap_hz'],neural_latency_s=row['L_s'])
            matrix[row['label'],unique_choice(full)]+=1
            for n in prefix_matrices:prefix_matrices[n][row['label'],unique_choice(integrate_before(rates,bounds,bounds[n]))]+=1
            if row['choice']>=0:
                causal=integrate_before(rates,bounds,row['L_s']);ordered=np.sort(causal);choice=row['choice']
                features.update(causal_input_margin=float(ordered[-1]-ordered[-2]),
                    causal_chosen_margin=float(causal[choice]-np.max(np.delete(causal,choice))),
                    causal_input_strength=float(causal.sum()))
            else:features.update(causal_input_margin=None,causal_chosen_margin=None,causal_input_strength=None)
            rows.append(dict(source_id=row['source_id'],noise_level=row['noise_level'],label=row['label'],choice=row['choice'],features=features,
                human={key:float(np.mean([r[field] for r in h])) for key,field in [('C','confidence_0_100'),('DT','decision_time_s'),('RT','reaction_time_s')]}))
        def classify(a):
            return dict(confusion=a.tolist(),accuracy=float(np.trace(a[:,:k])/a.sum()),recall=(np.diag(a[:,:k])/a.sum(1)).tolist(),response_frequencies=(a.sum(0)/a.sum()).tolist())
        summaries[view['id']]=dict(full_window_input=classify(matrix),prefixes={str(n):classify(a) for n,a in prefix_matrices.items()},
            neural_accuracy=float(np.mean([r['choice']==r['label'] for r in rows])),unique_fraction=float(np.mean([r['choice']>=0 for r in rows])))
        records[view['id']]=rows
    common=set.intersection(*[{(r['source_id'],r['noise_level']) for r in rows if r['choice']>=0} for rows in records.values()])
    paired={}
    for name,rows in records.items():
        matched=[r for r in rows if (r['source_id'],r['noise_level']) in common];conditions=[(r['label'],r['noise_level']) for r in matched]
        paired[name]={feature:{target:dict(images=len(matched),rho=rho([r['features'][feature] for r in matched],[r['human'][target] for r in matched]),
            within_class_noise_rho=rho(residualize([r['features'][feature] for r in matched],conditions),residualize([r['human'][target] for r in matched],conditions)))
            for target in ('C','DT','RT')} for feature in rows[0]['features']}
    result=dict(schema='causal_incoming_evidence_diagnostic_v1',status='diagnostic_only',task=task,bank=str(bank_path),bank_sha256=sha(bank_path),
        source_jobs_sha256=sha(jobs),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        coverage=coverage,prespecified_views=view_ids,common_unique_images=len(common),same_unique_image_correlations=paired,
        class_diagnostics=summaries,image_records=records,feature_units='Integrated incoming rate: Hz*s; neural_gap: Hz; neural_latency_s: seconds',
        input_time_embedding='Assumed30-bin input schedule on the actual0.1ms grid, not psychophysical display duration',
        images_are_previously_examined=True,human_parameters_fitted=0,new_neural_trials=0,best_feature_selected=False,model_updated=False,
        causal_fields_never_use_future_bins=True,full_window_field_is_explicitly_acausal_before_window_end=True,
        all_image_correlations_are_descriptive=True,code_sha256=sha(__file__),goal_complete=False)
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--view-ids',nargs='+',required=True);a=p.parse_args();r=audit(a.bank,a.human_root,a.view_ids,a.output)
    print(json.dumps(dict(task=r['task'],common_unique_images=r['common_unique_images'],class_diagnostics=r['class_diagnostics'],correlations=r['same_unique_image_correlations'])))
