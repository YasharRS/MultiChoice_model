"""Compare pooled human disagreement with the same trained circuit's real R10.

Different people and repeated draws of one circuit are not the same experiment.
Use this descriptive mismatch to motivate controlled hypotheses, never to
change the acceptance margins, remove people, or claim an identified noise cause.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import argparse,json,sys
from collections import defaultdict,Counter
from math import comb
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import sha,write
from behavioral.research.pooled_protocol import read_rows
from tools.fit_current_R10_human import checked_inputs


def disagreement(values):
    counts=list(Counter(values).values());n=sum(counts)
    if n<2:raise ValueError('At least two actual observations required')
    return 1.-sum(c*(c-1) for c in counts)/(n*(n-1))


def audit(protocol_path,bank_path,output):
    protocol_path,bank_path,output=map(lambda p:Path(p).resolve(),(protocol_path,bank_path,output))
    if output.exists():raise FileExistsError('Preserve each native/human diagnostic')
    protocol,bank,tasks=checked_inputs(protocol_path,bank_path);human=read_rows(protocol['dataset']['trials_path']);result={}
    for task,state in tasks.items():
        h=defaultdict(list);n=defaultdict(list);labels={}
        for row in human:
            if row['task']==task:
                key=(row['source_id'],row['noise_level']);h[key].append(row);labels[key]=row['true_label_vision']
        for row in state['rows']:n[row['source_id'],row['noise_level']].append(row)
        if set(h)!=set(n):raise ValueError('Human/native stimulus identities differ')
        images=[];k=int(task[0])
        for key in sorted(h):
            hs,ns=h[key],n[key]
            if len(hs)!=20 or len({r['subject_id'] for r in hs})!=20 or len(ns)!=10 or not all(r['valid_choice'] for r in hs):
                raise ValueError('This fixed cohort requires20valid human choices and10native paths per image')
            if any(r['label']!=labels[key] for r in ns):raise ValueError('True class changed')
            hc=[r['choice_vision'] for r in hs];nc=[r['choice'] if r['choice']>=0 else k if r['tie'] else k+1 for r in ns]
            expected=sum(comb(c,10) for c in Counter(hc).values() if c>=10)/comb(20,10)
            images.append(dict(source_id=key[0],noise_level=key[1],label=labels[key],
                human_pair_disagreement=disagreement(hc),native_pair_disagreement=disagreement(nc),
                native_all10_same=float(len(set(nc))==1),human_expected_all10_same_without_replacement=expected,
                human_response_counts=[hc.count(c) for c in range(k+2)],native_response_counts=[nc.count(c) for c in range(k+2)]))
        fields=('human_pair_disagreement','native_pair_disagreement','native_all10_same','human_expected_all10_same_without_replacement')
        def average(rows):return {name:float(np.mean([r[name] for r in rows])) for name in fields}
        result[task]=dict(images=len(images),human_rows=sum(len(rows) for rows in h.values()),native_paths=len(state['rows']),
            pooled=average(images),by_noise=[dict(noise_level=v,**average([r for r in images if r['noise_level']==v])) for v in sorted({r['noise_level'] for r in images})],
            image_rows=images)
    report=dict(schema='current_R10_pooled_disagreement_diagnostic_v1',status='complete_descriptive_only',tasks=result,
        binding={n:dict(path=str(p),sha256=sha(p)) for n,p in (('protocol',protocol_path),('bank',bank_path))},
        interpretation='Pair-disagreement uses the exact finite-sample unequal-pair formula. Native all10same is compared with the analytic expectation of drawing10of20people without replacement. People differ; a discrepancy does not uniquely identify sensory noise, physiological variability or subject heterogeneity.',
        no_new_fits=True,no_new_native_paths=True,no_acceptance_change=True,no_human_values_changed=True,
        new_model_selected=False,goal_complete=False,code_sha256=sha(__file__))
    output.mkdir(parents=True);write(output/'comparison.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('protocol','bank','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=audit(a.protocol,a.bank,a.output);print(json.dumps({t:d['pooled'] for t,d in r['tasks'].items()}))
