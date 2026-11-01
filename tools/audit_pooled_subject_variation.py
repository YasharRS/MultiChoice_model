"""Descriptive human heterogeneity before interpreting pooled neural mismatch.

Use every original endpoint-valid observation. No fitting, filtering by RT,
new bootstrap margins, imputation or acceptance changes. Raw subjects stay local.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import argparse,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import rankdata
from behavioral.pilot.common import read,sha,write
from behavioral.pilot.observation import balanced_weights
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import normalized_rows,endpoint_valid,truth
from tools.fit_pooled_observation import checked_protocol


def correlation(x,y):
    if len(x)<8 or len(set(x))<2 or len(set(y))<2:return None
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])


def describe(rows,k):
    valid=[r for r in rows if endpoint_valid(r,'choice')];weights=balanced_weights(valid,True)
    response=np.bincount([r['choice_vision'] for r in valid],weights=weights,minlength=k)
    result=dict(rows=len(rows),choice_rows=len(valid),observed_conditions=len({(r['noise_level'],r['true_label_vision']) for r in rows}),
        accuracy=float(np.average([r['choice_vision']==r['true_label_vision'] for r in valid],weights=weights)),response_frequencies=response.tolist())
    for name,field in (('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')):
        subset=[r for r in rows if endpoint_valid(r,name)];w=balanced_weights(subset,True)
        result[name+'_mean']=float(np.average([r[field] for r in subset],weights=w));result[name+'_rows']=len(subset)
    for name,field in (('DT','decision_time_s'),('RT','reaction_time_s')):
        pair=[r for r in rows if endpoint_valid(r,'C') and endpoint_valid(r,name)]
        result['confidence_'+name+'_spearman']=correlation([r['confidence_0_100'] for r in pair],[r[field] for r in pair])
    pair=[r for r in rows if endpoint_valid(r,'C') and endpoint_valid(r,'choice')]
    values=np.array([r['confidence_0_100'] for r in pair]);correct=np.array([r['choice_vision']==r['true_label_vision'] for r in pair])
    yes,no=correct.sum(),(~correct).sum()
    result['confidence_correctness_AUROC']=float((rankdata(values)[correct].sum()-yes*(yes+1)/2)/(yes*no)) if yes and no else None
    return result


def audit(protocol_path,output):
    protocol_path,output=map(lambda p:Path(p).resolve(),(protocol_path,output))
    if output.exists():raise FileExistsError('Preserve each descriptive subject audit')
    protocol=checked_protocol(protocol_path);all_rows=read_rows(protocol['dataset']['trials_path']);tasks={}
    for task,k in (('3class',3),('4class',4)):
        original=[r for r in all_rows if r['task']==task];rows=normalized_rows(original,k)
        if len(rows)!=(10800 if k==3 else 14400):raise ValueError('All original observations required')
        subjects=sorted({r['subject_id'] for r in rows})
        if len(subjects)!=20:raise ValueError('Same20 subjects required')
        per_subject=[dict(subject_id=s,**describe([r for r in rows if r['subject_id']==s],k)) for s in subjects]
        blocks=[dict(subject_id=s,block=b,**describe([r for r in rows if r['subject_id']==s and r['block']==b],k))
            for s in subjects for b in sorted({r['block'] for r in rows if r['subject_id']==s})]
        conditional=defaultdict(list)
        for r in rows:
            if endpoint_valid(r,'C') and endpoint_valid(r,'choice'):
                conditional[r['subject_id'],r['true_label_vision'],r['noise_level'],r['choice_vision']==r['true_label_vision']].append(r)
        stratified={}
        for name,field in (('DT','decision_time_s'),('RT','reaction_time_s')):
            coefficients=[]
            for subset in conditional.values():
                subset=[r for r in subset if endpoint_valid(r,name)]
                value=correlation([r['confidence_0_100'] for r in subset],[r[field] for r in subset])
                if value is not None:coefficients.append(value)
            stratified[name]=dict(nonconstant_strata=len(coefficients),minimum_trials=8,
                median_spearman=float(np.median(coefficients)) if coefficients else None,
                fraction_negative=float(np.mean(np.array(coefficients)<0)) if coefficients else None,
                scope='Descriptive within subject/trueclass/noise/correctness; no pooled-trial significance test')
        ranges={}
        for field in ('accuracy','DT_mean','RT_mean','C_mean','confidence_DT_spearman','confidence_RT_spearman','confidence_correctness_AUROC'):
            values=[r[field] for r in per_subject if r[field] is not None]
            ranges[field]=dict(minimum=min(values),median=float(np.median(values)),maximum=max(values)) if values else None
        frequencies=np.array([r['response_frequencies'] for r in per_subject])
        tasks[task]=dict(classes=protocol['tasks'][task]['classes'],pooled=describe(rows,k),subjects=per_subject,subject_blocks=blocks,
            per_subject_ranges=ranges,response_frequency_range=dict(minimum=frequencies.min(axis=0).tolist(),maximum=frequencies.max(axis=0).tolist()),
            confidence_time_within_strata=stratified,chronology=dict(known_rows=sum(truth(r['historical_chronology_known']) for r in rows),
                provenance_counts=dict(Counter(r['trial_order_provenance'] for r in rows)),
                interpretation='Unknown/inferred order cannot establish temporal criterion drift. Block summaries may differ in stimulus composition and are descriptive only.'),
            original_rows_retained=len(rows)==len(original),no_endpoint_validity_changed=True)
    result=dict(schema='pooled_human_subject_variation_audit_v1',status='complete_descriptive_only',tasks=tasks,
        binding=dict(protocol_path=str(protocol_path),protocol_sha256=sha(protocol_path),trials_sha256=sha(protocol['dataset']['trials_path'])),
        new_fits=0,new_native_paths=0,raw_human_values_changed=False,acceptance_changed=False,
        interpretation='Pooled model discrepancy is distinct from subject/block heterogeneity. A model resembling an individual still must predict the registered pooled targets; subject ranges are not acceptance margins.',
        model_selection_performed=False,raw_human_uploaded=False,goal_complete=False,code_sha256=sha(__file__))
    output.mkdir(parents=True);write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.protocol,a.output);print(json.dumps(dict(status=r['status'],tasks={t:dict(pooled=d['pooled'],subject_ranges=d['per_subject_ranges'],conditional=d['confidence_time_within_strata'],chronology=d['chronology']) for t,d in r['tasks'].items()})))
