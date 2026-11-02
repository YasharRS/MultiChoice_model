"""Independently verify saved decision rates by direct 50ms spike sums.

Checks every cached path, physical clock and consumed input; no fit or human
response scoring. The producer used full causal trajectories/policy replay.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from tools.confidence_transfer_common import require,load_task
from tools.extract_current_decision_features import physical_id
from tools.fit_human_bridge_native import binding
from tools.derive_lower_readout_views import source_inventory,load_batch
from tools.kaggle_parallel_vision import write_json


def verify(cache,output):
    tick=time.monotonic();cpu=time.process_time();cache,output=Path(cache).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve all independent cache reviews')
    ledger=read(cache/'outer_ledger.json');plan=read(cache/'plan.json');require(plan['registration']);reg=read(plan['registration']['path'])
    if ledger['status']!='complete' or ledger['plan']!=binding(cache/'plan.json'):raise ValueError('Terminal complete cache required')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Cache producer changed')
    require(reg['current_confidence_registration']);confidence=read(reg['current_confidence_registration']['path'])
    inventories={};bank_proofs=[]
    for run in reg['native_runs']:
        entries,proof=source_inventory(run);inventories.update(entries);bank_proofs.append(proof)
    checked=[];total=0;vectors=0
    for task in ('3class','4class'):
        k=int(task[0]);spec=next(a['manifest'] for a in ledger['attempts'] if a['task']==task);require(spec);m=read(spec['path']);require(m['features'])
        with Path(m['features']['path']).open(encoding='utf-8') as f:rows=[json.loads(line) for line in f]
        if len(rows)!=m['native_paths'] or len({r['physical_id'] for r in rows})!=len(rows):raise ValueError('Duplicate/missing physical paths')
        _,_,views=load_task(confidence,task);original={}
        for (context,arm),v in views.items():
            ids=[physical_id(r) for r in v['native']]
            found=next(a['physical_ids'] for a in m['logical_views'] if a['context']==context and a['arm']==arm)
            if ids!=found:raise ValueError('Logical context/physical stream mapping differs')
            original.update({physical_id(r):r for r in v['native']})
        if set(original)!={r['physical_id'] for r in rows}:raise ValueError('Native context coverage differs')
        require(reg['origin_jobs'][task]);job=read(reg['origin_jobs'][task]['path'])['jobs'][0]
        cls=HumanBridgeEvidenceCapsule if task=='3class' else NativeLinkEvidenceCapsule
        cap=cls(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        grouped=defaultdict(list)
        for r in rows:grouped[r['physical_native_path']['ref'],r['physical_native_path']['batch']].append(r)
        before_vectors=vectors
        for (ref,batch),values in grouped.items():
            nativejob,inv=inventories[ref];meta,raw=load_batch(inv,batch,k)
            for r in values:
                old=original[r['physical_id']];p=r['physical_native_path']
                if old['physical_native_path']!=p or any(r[a]!=old[b] for a,b in [('image_index','index'),('source_id','source_id'),('label','label'),('noise_level','noise_level'),('choice','choice'),('L_s','L_s'),('gap_hz','gap_hz'),('setting','setting')]):
                    raise ValueError('Native row provenance differs')
                if r['choice']>=0:
                    clock=50.+r['L_s']*1000.;ids=np.flatnonzero(np.abs(raw['time_ms']-clock)<=1e-8)
                    if len(ids)!=1:raise ValueError('Sensory-relative latency cannot locate physical decision tick')
                    i=int(ids[0]);v=raw['pool_counts'][p['slot'],:,max(0,i-499):i+1].sum(axis=1,dtype=np.float64)/(240*.05)
                    np.testing.assert_allclose(v,r['decision_population_rates_hz'],rtol=0,atol=1e-10)
                    np.testing.assert_allclose(clock,r['actual_native_end_dwell_clock_ms'],rtol=0,atol=1e-8)
                    gap=v[r['choice']]-np.delete(v,r['choice']).max();np.testing.assert_allclose(gap,r['gap_hz'],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(gap/v.sum(),r['relative_allK_population_gap'],rtol=0,atol=1e-12);vectors+=1
                elif any(r[a] is not None for a in ('decision_population_rates_hz','relative_allK_population_gap','actual_native_end_dwell_clock_ms','exposure_before_decision_Hz_seconds')):
                    raise ValueError('An unanswered trial received an invented confidence feature')
                e=cap.evidence(r['setting']['evidence_case'],old);compression=r['setting'].get('input_compression',dict(gain_fraction=1.,contrast_fraction=1.))
                cf,gf=compression['contrast_fraction'],compression['gain_fraction']
                e=(cf*e+(1.-cf)*e.mean(axis=1)[:,None])*gf*cap.gain_hz(r['setting']['evidence_case'],r['setting']['gain'])
                edges=np.rint(np.linspace(50,1050,31)/.1)*.1/1000.-.05;prefix=[];partial=np.zeros(k);acc=np.zeros(k)
                for n in range(30):
                    acc+=float(edges[n+1]-edges[n])*e[n]
                    if n+1 in (5,10,15,20,25,30):prefix.append(acc.copy())
                    if r['choice']>=0:partial+=max(0.,min(float(edges[n+1]),r['L_s'])-float(edges[n]))*e[n]
                np.testing.assert_allclose(prefix,r['exposure_prefix_Hz_seconds'],rtol=0,atol=1e-8)
                np.testing.assert_allclose(prefix[-1],old['input_mean_hz'],rtol=0,atol=1e-8)
                if r['choice']>=0:np.testing.assert_allclose(partial,r['exposure_before_decision_Hz_seconds'],rtol=0,atol=1e-8)
                total+=1
        checked.append(dict(task=task,cache_manifest=spec,all_paths=len(rows),causal_decision_vectors=vectors-before_vectors,all_original_logical_views=len(m['logical_views'])))
    proof=dict(schema='independent_current_decision_feature_replay_v1',status='verified',cache_ledger=binding(cache/'outer_ledger.json'),registration=plan['registration'],
        checked=checked,actual_existing_paths_checked=total,direct_spike_sum_vectors_checked=vectors,bank_proofs=bank_proofs,
        all40_context_arm_views_preserved=True,source_sha256=sha(__file__),human_outcomes_used=False,new_fits=0,new_native_paths=0,
        prior_ledger=binding(cache/'outer_ledger.json'),all_prior_costs_retained=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(output,proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=verify(a.cache,a.output);print(json.dumps({k:r[k] for k in ('status','actual_existing_paths_checked','direct_spike_sum_vectors_checked')}))
