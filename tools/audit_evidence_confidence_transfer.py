"""Describe image-specific information before and after Wang, without fitting.

All feature definitions are fixed here; no best feature, confidence mapping,
connector, gain or acceptance threshold is selected with these TEST diagnostics.
The normalized margin is a descriptive statistic, never input normalization.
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
from bridge.evidence_capsule import EvidenceCapsule
from tools.fit_coupling_humans import load_bank
from tools.audit_human_image_reliability import rho,residualize


def input_features(e):
    e=np.asarray(e,float)
    if e.ndim!=2 or e.shape[0]!=30 or e.shape[1] not in (3,4) or not np.isfinite(e).all() or np.any(e<0):
        raise ValueError('Finite nonnegative30-bin class evidence required')
    total=e.sum(0);rank=np.sort(total);gap=float(rank[-1]-rank[-2]);strength=float(total.sum())
    bins=np.sort(e,axis=1)
    late=np.sort(e[20:].sum(0));early=np.sort(e[:10].sum(0))
    return dict(total_input=strength,integrated_margin=gap,relative_margin=gap/strength if strength else 0.,
        instantaneous_margin_sum=float(np.sum(bins[:,-1]-bins[:,-2])),
        early_margin=float(early[-1]-early[-2]),late_margin=float(late[-1]-late[-2]),
        activity_time_centroid=float(np.arange(30)@e.sum(1)/strength) if strength else None)


def audit(lock_path,human_root,output):
    lock_path,human_root,output=map(lambda p:Path(p).resolve(),(lock_path,human_root,output))
    if output.exists():raise FileExistsError('Preserve every fixed-feature diagnostic')
    lock=read(lock_path);bank_path=Path(lock['bank'])
    if lock['status']!='locked_for_independent_native_sampling' or sha(bank_path)!=lock['bank_sha256']:
        raise ValueError('An unchanged locked actual native bank is required')
    bank,human,native,controls,coverage=load_bank(bank_path,human_root)
    jobs_path=Path(bank['source_jobs'])
    if sha(jobs_path)!=bank['source_jobs_sha256']:raise ValueError('Native experiment identity changed')
    job=next(j for j in read(jobs_path)['jobs'] if j['tasks']==[bank['task']])
    origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:raise ValueError('Frozen evidence capsule changed')
    capsule=EvidenceCapsule(origin.parent,sha(origin),bank['task'],job['expected_checkpoint_sha256'][bank['task']])
    groups=defaultdict(list)
    for row in human:groups[row['source_id'],float(row['noise_level'])].append(row)
    records={};statistics={}
    for model,entry in lock['calibrations'].items():
        view=entry['view'];v=next(i for i,r in enumerate(bank['views']) if r==view);case=view['setting']['evidence_case']
        gain=capsule.gain_hz(case,view['setting']['gain']);rows=[]
        for n in native[v]:
            h=groups[n['source_id'],float(n['noise_level'])]
            if len(h)!=20:raise ValueError('All20 human image observations must remain present')
            e=capsule.evidence(case,n)*gain
            features=input_features(e)
            features.update(neural_gap=n['gap_hz'],neural_latency_s=n['L_s'])
            rows.append(dict(source_id=n['source_id'],noise_level=n['noise_level'],label=n['label'],features=features,
                human={key:float(np.mean([r[field] for r in h])) for key,field in
                    [('confidence','confidence_0_100'),('DT','decision_time_s'),('RT','reaction_time_s')]},
                unique_decision=n['choice']>=0))
        summary={}
        for feature in rows[0]['features']:
            good=[r for r in rows if r['features'][feature] is not None and np.isfinite(r['features'][feature])]
            values=[r['features'][feature] for r in good];conditions=[(r['label'],r['noise_level']) for r in good]
            summary[feature]={target:dict(images=len(good),rho=rho(values,[r['human'][target] for r in good]),
                within_class_noise_rho=rho(residualize(values,conditions),residualize([r['human'][target] for r in good],conditions)))
                for target in ('confidence','DT','RT')}
        records[model]=rows;statistics[model]=summary
    paired={};common=set.intersection(*[{(r['source_id'],r['noise_level']) for r in rows if r['unique_decision']} for rows in records.values()])
    for model,rows in records.items():
        matched=[r for r in rows if (r['source_id'],r['noise_level']) in common]
        conditions=[(r['label'],r['noise_level']) for r in matched]
        paired[model]={feature:{target:dict(images=len(matched),rho=rho([r['features'][feature] for r in matched],[r['human'][target] for r in matched]),
            within_class_noise_rho=rho(residualize([r['features'][feature] for r in matched],conditions),residualize([r['human'][target] for r in matched],conditions)))
            for target in ('confidence','DT','RT')} for feature in ('integrated_margin','neural_gap','neural_latency_s')}
    result=dict(schema='fixed_evidence_confidence_transfer_v2',status='diagnostic_only',task=bank['task'],
        lock_path=str(lock_path),lock_sha256=sha(lock_path),cohort_sha256=lock['cohort_sha256'],
        trials_sha256=lock['trials_sha256'],coverage=coverage,feature_statistics=statistics,image_records=records,
        same_unique_image_comparison=paired,common_unique_images=len(common),
        uses_previously_examined_TEST_images=True,human_parameters_fitted=0,new_neural_trials=0,
        best_feature_selected=False,model_updated=False,acceptance_criteria_changed=False,code_sha256=sha(__file__),goal_complete=False,
        caveat='Descriptive same-cohort R1 pilot. Source/noise dependence retained; no correlation significance or information-theoretic bound is claimed.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.lock,a.human_root,a.output)
    print(json.dumps(dict(task=r['task'],statistics=r['feature_statistics'],goal_complete=False)))
