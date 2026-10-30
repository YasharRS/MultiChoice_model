"""Diagnose when class evidence reaches Wang and whether population states recover.

Fixed-time population argmaxes here are diagnostic state decoders, not accepted
behavioral decisions, calibrated probabilities, human RTs or fitted parameters.
"""
from __future__ import annotations
import argparse,json,os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from collections import defaultdict
import numpy as np
from behavioral.pilot.common import read,write,sha
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory
from tools.audit_wang_evidence_timing import integral_choice

LATENCIES=(50.,100.,200.,400.,750.,1000.,1500.,2500.,2949.9)


def unique_argmax(scores):
    scores=np.asarray(scores);peak=scores.max()
    return int(scores.argmax()) if peak>0 and np.count_nonzero(np.isclose(scores,peak,rtol=1e-8,atol=1e-12))==1 else -1


def audit(jobs,state,proof,output):
    jobs,state,proof,output=map(Path,(jobs,state,proof,output))
    if output.exists():raise FileExistsError('Keep native time-course audits immutable')
    manifest=read(jobs);deployment=read(state);bank=read(proof)
    if bank['status']!='verified' or bank['jobs_manifest_sha256']!=sha(jobs):raise ValueError('Verified exact submitted native bank required')
    result=dict(schema='wang_fixed_time_state_diagnostic_v1',status='complete',native_bank_sha256=sha(proof),jobs_manifest_sha256=sha(jobs),
        causal_window_ms=50.,latencies_after_input_onset_ms=LATENCIES,parameter_selection=False,readout_changed=False,human_fit=False,
        interpretation='Fixed-time causal population-state decoders only. They do not change original first-crossing outcomes and do not establish an alternative behavioral model.',tasks={})
    for job in manifest['jobs']:
        task=job['tasks'][0];k=job['n_choices'];inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,deployment['jobs'][job['job']],state.parent)
        groups=defaultdict(list)
        for batch in job['native_plan']['batches']:
            if batch['phase'] in ('background_control','rotating_control'):continue
            prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
            for name,spec in meta['artifacts'].items():inv.bound(prefix+name,spec)
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as data:
                counts=data['pool_counts'];rates=causal_rates(counts);e=data['input_evidence'];times=data['time_ms']
            for slot,item in enumerate(batch['items']):
                if item is None or item['noise_level']<=0:continue
                full=integral_choice(e[slot],meta['bin_boundaries_ms'],meta['input_window_ms'][1])['choice']
                for latency in LATENCIES:
                    tick=int(np.searchsorted(times,50+latency,side='right')-1);tick=min(len(times)-1,max(0,tick))
                    groups[batch['setting']['id'],latency].append(dict(label=item['label'],source_id=item['source_id'],noise=item['noise_level'],
                        state_choice=unique_argmax(rates[slot,:,tick]),integrated_count_choice=unique_argmax(counts[slot,:,500:tick+1].sum(axis=1)),full_input_choice=full))
        records=[]
        for (candidate,latency),rows in groups.items():
            record=dict(candidate=candidate,latency_ms=latency,n=len(rows),full_input_accuracy=float(np.mean([r['full_input_choice']==r['label'] for r in rows])))
            for kind in ('state_choice','integrated_count_choice'):
                matrix=np.zeros((k,k+1),int)
                for r in rows:matrix[r['label'],r[kind] if r[kind]>=0 else k]+=1
                record[kind]=dict(accuracy=float(np.trace(matrix[:,:k])/matrix.sum()),recall=(np.diag(matrix[:,:k])/matrix.sum(axis=1)).tolist(),
                    response_counts=matrix.sum(axis=0).tolist(),confusion=matrix.tolist())
            records.append(record)
        result['tasks'][task]=records
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.jobs,a.state,a.proof,a.output)
    print(json.dumps({task:[{key:x[key] for key in ('candidate','latency_ms','state_choice')} for x in rows if x['candidate']=='original-circuit'] for task,rows in r['tasks'].items()}))
