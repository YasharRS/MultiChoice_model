"""Replay current full-Wang paths and cache causal all-population readouts.

No human response is used to derive a feature. Old inputs, decision clocks,
classes and physical streams are verified before any TRAIN diagnostic.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.case_locked_readout import apply_policy,require_row_policy
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from bridge.input_compression_capsule import transform
from tools.confidence_transfer_common import require,load_task,signature
from tools.fit_human_bridge_native import binding
from tools.derive_lower_readout_views import source_inventory,load_batch
from tools.kaggle_parallel_vision import write_json
from decision.readout import causal_rates


def key(row):
    p=row['physical_native_path'];return (p['ref'],p['version'],p['batch'],p['slot'],p['seed'])


def physical_id(row):return hashlib.sha256(json.dumps(key(row),separators=(',',':')).encode()).hexdigest()


def exposure(e,latency_s=None):
    e=np.asarray(e,float)
    if e.ndim!=2 or e.shape[0]!=30 or e.shape[1] not in (3,4) or np.any(e<0) or not np.isfinite(e).all():
        raise ValueError('Thirty finite ordered nonnegative evidence bins required')
    edges=np.rint(np.linspace(50.,1050.,31)/.1)*.1/1000.-.05;duration=np.diff(edges)
    prefix=np.array([duration[:b]@e[:b] for b in (5,10,15,20,25,30)])
    before=np.maximum(0.,np.minimum(edges[1:],latency_s)-edges[:-1])@e if latency_s is not None else None
    return prefix,before


def vector_at_clock(rates,clock,crossing_ms):
    ids=np.flatnonzero(np.isclose(clock,crossing_ms,rtol=0,atol=1e-8))
    if len(ids)!=1:raise ValueError('A unique physical decision tick is required')
    v=np.asarray(rates[:,ids[0]],float)
    if not np.isfinite(v).all() or np.any(v<0) or v.sum()<=0:raise ValueError('No valid population vector at a unique decision')
    return v


def worker(plan_path,task):
    tick=time.monotonic();cpu=time.process_time();plan=read(plan_path);require(plan['registration']);reg=read(plan['registration']['path'])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered feature extraction source changed')
    require(reg['current_confidence_registration']);confidence=read(reg['current_confidence_registration']['path'])
    _,_,views=load_task(confidence,task);k=int(task[0]);all_rows={};logical={}
    for (name,arm),v in views.items():
        logical[name,arm]=[physical_id(r) for r in v['native']]
        for row in v['native']:
            uid=physical_id(row)
            if uid in all_rows and signature([row])!=signature([all_rows[uid]]):raise ValueError('Conflicting copies of one physical path')
            all_rows[uid]=row
    inventories={};bindings=[]
    for run in reg['native_runs']:
        found,proof=source_inventory(run);inventories.update(found);bindings.append(proof)
    job=read(reg['origin_jobs'][task]['path'])['jobs'][0]
    cls=HumanBridgeEvidenceCapsule if task=='3class' else NativeLinkEvidenceCapsule
    cap=cls(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
    groups=defaultdict(list)
    for uid,row in all_rows.items():groups[row['physical_native_path']['ref'],row['batch']].append((uid,row))
    out=Path(plan['output'])/task;out.mkdir();path=out/'features.jsonl';done=0
    with path.open('x',encoding='utf-8') as f:
      for (ref,batch),values in groups.items():
        if time.monotonic()-tick>reg['operational_watchdog_seconds']:raise TimeoutError('Feature extraction save watchdog')
        nativejob,inv=inventories[ref];meta,raw=load_batch(inv,batch,k);slots=[r['slot'] for _,r in values]
        if len(slots)!=len(set(slots)):raise ValueError('Duplicate physical slot in one batch')
        rates=causal_rates(raw['pool_counts'][slots]);policy=nativejob['decision_readout'];readout=apply_policy(rates,raw['time_ms'],policy,window_ms=1000.)
        for j,(uid,row) in enumerate(values):
            require_row_policy(row,policy);item=meta['items'][row['slot']]
            if meta['setting']!=row['setting'] or any(item[a]!=row[a] for a in ('index','source_id','label','noise_level','repeat')):
                raise ValueError('Saved image/slot/input/physical stream alignment changed')
            if row['choice']!=int(readout['choice'][j]) or row['tie']!=bool(readout['tie'][j]) or row['timeout']!=bool(readout['timeout'][j]):
                raise ValueError('Recorded actual choice cannot be reproduced from spikes')
            for name,array in [('L_s',readout['neural_latency_ms']/1000.),('gap_hz',readout['confidence_rate_gap_hz'])]:
                actual=float(array[j]) if np.isfinite(array[j]) else None
                if (actual is None)!=(row[name] is None) or actual is not None and abs(actual-row[name])>1e-9:raise ValueError('Native clock/rate gap differs')
            setting=row['setting'];e=cap.evidence(setting['evidence_case'],row)
            if 'input_compression' in setting:e=transform(e,setting['input_compression'])
            e*=cap.gain_hz(setting['evidence_case'],setting['gain']);prefix,partial=exposure(e,row['L_s'] if row['choice']>=0 else None)
            np.testing.assert_allclose(prefix[-1],row['input_mean_hz'],rtol=0,atol=1e-8)
            v=vector_at_clock(rates[j],raw['time_ms'],readout['crossing_time_ms'][j]) if row['choice']>=0 else None
            relative=None
            if v is not None:
                competitor=np.delete(v,row['choice']).max();np.testing.assert_allclose(v[row['choice']]-competitor,row['gap_hz'],rtol=0,atol=1e-9)
                relative=float((v[row['choice']]-competitor)/v.sum())
                if not 0<=relative<=1:raise ValueError('Relative population gap outside physical domain')
            result=dict(physical_id=uid,task=task,image_index=row['index'],source_id=row['source_id'],label=row['label'],noise_level=row['noise_level'],
                choice=row['choice'],tie=row['tie'],timeout=row['timeout'],L_s=row['L_s'],gap_hz=row['gap_hz'],
                decision_population_rates_hz=v.tolist() if v is not None else None,relative_allK_population_gap=relative,
                exposure_prefix_bins=[5,10,15,20,25,30],exposure_prefix_Hz_seconds=prefix.tolist(),exposure_before_decision_Hz_seconds=partial.tolist() if partial is not None else None,
                setting=setting,physical_native_path=row['physical_native_path'],actual_native_end_dwell_clock_ms=float(readout['crossing_time_ms'][j]) if row['choice']>=0 else None)
            f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n');done+=1
        progress=dict(task=task,process_id=os.getpid(),phase='replay_saved_native_spikes',batches_done=list(groups).index((ref,batch))+1,batches_total=len(groups),paths_done=done,paths_total=len(all_rows),elapsed_seconds=time.monotonic()-tick)
        write_json(out/'progress.json',progress)
    manifest=dict(status='verified_feature_replay',task=task,features=binding(path),native_paths=done,unique_canonical_batches=len(groups),
        logical_views=[dict(context=name,arm=arm,physical_ids=ids) for (name,arm),ids in logical.items()],native_bank_proofs=bindings,
        relative_gap_is_rate_summary_not_Bayesian_posterior=True,features_use_no_human_outcomes=True,input_full_prefixes_diagnostic_not_causal_decision_predictions=True,
        new_fits=0,new_native_paths=0,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(out/'manifest.json',manifest);return manifest


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Never duplicate an active/terminal cache extraction')
    reg=read(registration);require(reg['current_confidence_registration']);require(reg['prior_ledger'])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered feature source changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['output_forecast_bytes']+reg['save_reserve_bytes']:
        raise OSError('Feature cache plus save reserve does not fit')
    output.mkdir();plan=dict(registration=binding(registration),output=str(output));write_json(output/'plan.json',plan)
    write_json(output/'controller.json',dict(status='replaying_cached_paths',pid=os.getpid(),plan=binding(output/'plan.json')))
    def one(task):
        started=time.monotonic();p=output/(task+'.log')
        with p.open('x',encoding='utf-8') as f:
            try:code=subprocess.run([sys.executable,'-X','utf8','-u',__file__,'--worker-plan',str(output/'plan.json'),'--task',task],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=reg['operational_watchdog_seconds']+60).returncode
            except subprocess.TimeoutExpired:code=-1
        m=output/task/'manifest.json';return dict(task=task,returncode=code,manifest=binding(m) if m.exists() else None,log=binding(p),charged_wall_seconds=time.monotonic()-started)
    with ThreadPoolExecutor(max_workers=2) as p:attempts=list(p.map(one,('3class','4class')))
    result=dict(status='complete' if all(a['returncode']==0 and a['manifest'] is not None for a in attempts) else 'incomplete_or_invalid',attempts=attempts,
        plan=binding(output/'plan.json'),prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'outer_ledger.json',result);write_json(output/'controller.json',dict(status=result['status'],pid=os.getpid(),ledger=binding(output/'outer_ledger.json')));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path);p.add_argument('--output',type=Path);p.add_argument('--worker-plan',type=Path);p.add_argument('--task');a=p.parse_args()
    r=worker(a.worker_plan,a.task) if a.worker_plan else run(a.registration,a.output);print(json.dumps(dict(status=r['status'])));raise SystemExit(2 if r['status']=='incomplete_or_invalid' else 0)
