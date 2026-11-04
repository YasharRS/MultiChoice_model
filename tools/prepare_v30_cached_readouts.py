"""Replay two preregistered ON readouts on actual cached matched R3 paths.

No new simulation, human outcome, parameter search, or choice imputation.
The protected20Hz readout must reproduce every selected cached endpoint.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.nmda_charge_image_api import read,bind,sha
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.kaggle_parallel_vision import write_json
from behavioral.research.recurrence_image_plan import physical_reference
from behavioral.research.case_locked_readout import apply_policy,row_metadata,require_row_policy
from decision.readout import causal_rates

DESIGN=ROOT/'research/NATIVE_IMAGE_PARAMETER_AND_RECURRENCE_STUDY_20261104_v30_r02.json'
RUNS=('20261031t201300z-bounded-coupling-20261103t123456z',
      '20261031t201300z-nmda-fulltrain-20261103t173607z',
      '20261031t201300z-current-r10-20261101t213001z')


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Immutable cached artifact changed')
    return read(spec['path'])


def canonical(setting):
    value=physical_reference(setting)
    value.pop('id',None)
    return value


def selected_rows(entry,ids,task,base=None):
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
        raise ValueError('Verified native endpoints changed')
    wanted=set(ids);rows=[];streams={}
    with Path(entry['endpoint_path']).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('task')!=task or row.get('index') not in wanted or row.get('repeat') not in (0,1,2):continue
            if row.get('split')!='test_noisy':raise ValueError('Only presented noisy image paths are in this comparison')
            if base is not None and canonical(row['setting'])!=canonical(base):
                raise ValueError('Cached path is another input/head/circuit identity')
            path=row['physical_native_path'];key=row['index'],row['repeat']
            if (key in streams or path['version']!=1 or path['seed']!=2026110201
                    or row['native_seed']!=path['seed'] or row['slot']!=path['slot']):
                raise ValueError('Duplicated or changed actual native stream')
            streams[key]=tuple(row[n] for n in ('slot','source_id','label','noise_level','native_seed'))
            rows.append(row)
    if set(streams)!={(i,r) for i in ids for r in (0,1,2)}:
        raise ValueError('Complete selected actual R3 coverage required')
    if any(len({streams[i,r][0] for r in (0,1,2)})!=3 for i in ids):
        raise ValueError('Three different physical slots are required')
    return rows,streams


def cached_inputs():
    design=read(DESIGN)
    seal=read(ROOT/'research/TRUE_RECURRENCE_NOMINAL_RESULT_20261103_v29.json')
    proof=bound(seal['label_free_readout_review'])
    if proof['status']!='verified_control_only':raise ValueError('Independent label-free threshold proof required')
    result={}
    for task in ('3class','4class'):
        spec=next(v for v in design['jobs'].values() if v['task']==task)
        bank_spec=design['cached_K3_ON_bank' if task=='3class' else 'cached_K4_ON_R10_bank']
        bank=bound(bank_spec)
        if bank['status']!='verified':raise ValueError('Preserved independent cached bank required')
        entry=(next(c for c in bank['candidates'] if c['point']=='100') if task=='3class'
               else next(j for j in bank['jobs'] if j['task']==task))
        if not entry['readout_eligible']:raise ValueError('Cached protected control failed')
        rows,streams=selected_rows(entry,spec['image_indices'],task,spec['base'])
        k=int(task[0]);policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25 if k==3 else 0.)
        label_free=next(c for c in proof['cases'] if c['task']==task and c['recurrence_off'] is False)['selected']
        threshold=15. if k==3 else 10.
        if label_free['threshold_Hz']!=threshold or not label_free['eligible']:
            raise ValueError('Prospectively label-free ON threshold changed')
        for r in rows:require_row_policy(r,policy)
        result[task]=dict(bank=bank_spec,entry=entry,rows=rows,streams=streams,spec=spec,
                          policies=dict(protected20=policy,label_free=dict(policy,threshold_hz=threshold)))
    return design,seal,result


def contracts_for(refs):
    result={}
    for run in RUNS:
        root=ROOT.parent/'work/kaggle_parallel_vision'/run
        manifest_path=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
        state_path=root/'terminal_deployment_01.json'
        manifest,state=read(manifest_path),read(state_path)
        for job in manifest['jobs']:
            ref=job['kernel_slug']
            if ref not in refs:continue
            saved=state['jobs'][job['job']]
            if saved['status']!='COMPLETE' or saved['version_number']!=1 or saved['ref']!=ref:
                raise ValueError('Only exact complete preserved native versions may be replayed')
            path=root/'artifact_inventory'/(job['job']+'.json')
            if ref in result:raise ValueError('Ambiguous cached notebook identity')
            result[ref]=dict(manifest=bind(manifest_path),terminal_state=bind(state_path),inventory=bind(path),job=job)
    if set(result)!=set(refs):raise ValueError('Every physical cached path needs exact immutable provenance')
    return result


def inventories(contracts):
    result={}
    for ref,c in contracts.items():
        state=bound(c['terminal_state']);bound(c['manifest']);bound(c['inventory'])
        root=Path(c['terminal_state']['path']).parent;job=c['job']
        inv=WindowsArtifactInventory(c['inventory']['path'],job,state['jobs'][job['job']],root)
        if not inv.value['backup_complete'] or inv.unavailable:raise ValueError('Every published cached artifact must already be preserved')
        result[ref]=inv
    return result


def prepare(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every cached readout preparation')
    cpu,tick=time.process_time(),time.monotonic()
    design,seal,tasks=cached_inputs()
    refs={r['physical_native_path']['ref'] for c in tasks.values() for r in c['rows']}
    contracts=contracts_for(refs);lookup=inventories(contracts)
    output.mkdir(parents=True);results=[]
    for task,context in tasks.items():
        groups=defaultdict(list);written={name:[] for name in context['policies']}
        for row in context['rows']:
            p=row['physical_native_path'];groups[p['ref'],p['batch']].append(row)
        for (ref,batch),rows in sorted(groups.items()):
            inv=lookup[ref];prefix=f'human_outputs/batches/batch_{batch:04d}/'
            metadata=inv.json(prefix+'batch.json')
            inv.bound(prefix+'activity.npz',metadata['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:
                counts,clock=z['pool_counts'],z['time_ms']
                if (counts.shape!=(20,int(task[0]),30000) or counts.dtype.kind not in 'ui'
                        or np.any(counts>240) or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
                    raise ValueError('Actual full-population causal count clock changed')
                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
            for name,policy in context['policies'].items():
                decoded=apply_policy(rates,clock,policy,window_ms=1000.)
                for row in rows:
                    slot=row['slot'];item=metadata['items'][slot]
                    if any(item[n]!=row[n] for n in ('index','repeat','split','source_id','label','noise_level')):
                        raise ValueError('Cached image/source/noise/slot metadata is not aligned')
                    if metadata['native_seed']!=row['native_seed'] or canonical(metadata['setting'])!=canonical(row['setting']):
                        raise ValueError('Cached original input or physical seed changed')
                    number=lambda key:float(decoded[key][slot]) if np.isfinite(decoded[key][slot]) else None
                    latency=number('neural_latency_ms');latency=None if latency is None else latency/1000.
                    choice=int(decoded['choice'][slot]);tie=bool(decoded['tie'][slot]);timeout=bool(decoded['timeout'][slot]);gap=number('confidence_rate_gap_hz')
                    if name=='protected20':
                        if (choice!=row['choice'] or tie!=row['tie'] or timeout!=row['timeout']
                                or (latency is None)!=(row['L_s'] is None) or (gap is None)!=(row['gap_hz'] is None)):
                            raise ValueError('Protected20Hz cached native endpoints changed')
                        if latency is not None and (abs(latency-row['L_s'])>1e-10 or abs(gap-row['gap_hz'])>1e-10):
                            raise ValueError('Protected20Hz latency/gap changed')
                    written[name].append(dict(row,choice=choice,tie=tie,timeout=timeout,L_s=latency,gap_hz=gap,
                        threshold_hz=policy['threshold_hz'],readout_gate_fraction=policy['gate_fraction'],
                        **row_metadata(policy),cached_actual_path_reused=True,readout_variant=name))
            write_json(output/'progress.json',dict(task=task,cached_batches_done=len(written['protected20']),human_outcomes_read=False))
        for name,values in written.items():
            path=output/(task+'_'+name+'_endpoints.jsonl')
            with path.open('x',encoding='utf-8') as stream:
                for row in sorted(values,key=lambda r:(r['index'],r['repeat'])):
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            results.append(dict(task=task,arm=name,endpoint=bind(path),cached_native_paths=len(values),
                image_indices=context['spec']['image_indices'],policy=context['policies'][name],bank=context['bank'],
                original_endpoint=dict(path=context['entry']['endpoint_path'],sha256=context['entry']['endpoint_sha256'])))
    result=dict(schema='prepared_actual_cached_R3_ON_readouts_v30',status='prepared_independent_replay_required',design=bind(DESIGN),
        label_free_nominal_review=seal['label_free_readout_review'],contracts=contracts,arms=results,
        protected20Hz_replayed_exactly=True,new_neural_paths=0,new_human_fits=0,human_outcomes_read=False,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_v30_cached_readouts.py','tools/review_v30_cached_readouts.py')},
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.output);print(json.dumps(dict(status=r['status'],arms=len(r['arms']))))
