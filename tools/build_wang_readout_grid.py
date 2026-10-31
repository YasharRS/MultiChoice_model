"""Derive compact observation views from verified real full-Wang spikes.

No neuronal simulation, SNN training, human calibration or synthetic response
generation. Every view retains exactly the same physical native-path columns.
"""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.readout_grid import configuration_grid,evaluate
from behavioral.research.dominance_readout import population_order
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory

FLOAT_FIELDS=('crossing_time_ms','neural_latency_ms','confidence_rate_gap_hz','winner_rate_hz','runner_up_rate_hz')
BOOL_FIELDS=('tie','timeout','pre_stimulus_crossing','at_availability_gate')


def build(jobs,state,proof,task,output,seconds=2700):
    jobs,state,proof,output=map(Path,(jobs,state,proof,output))
    if output.exists():raise FileExistsError('Readout banks are immutable')
    if not 0<seconds<=2700:raise ValueError('At most45minutes local work per task')
    manifest=read(jobs);verified=read(proof);job=next(j for j in manifest['jobs'] if j['tasks']==[task])
    entry=next(e for e in verified['jobs'] if e['task']==task)
    if (verified['status']!='verified' or verified['jobs_manifest_sha256']!=sha(jobs) or entry['status']!='verified'
            or entry['version']!=1 or entry['ref']!=job['kernel_slug'] or len(job['native_plan']['candidates'])!=1
            or sha(entry['endpoint_path'])!=entry['endpoint_sha256'] or sha(job['bundle_path'])!=entry['source_bundle_sha256']):
        raise ValueError('One preserved, independently verified fixed native model required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,read(state)['jobs'][job['job']],state.parent)
    if not inv.value['backup_complete'] or sha(inv.path)!=entry['inventory_sha256']:raise ValueError('All published native files must be preserved')
    if job.get('native_execution') and entry.get('parallel_native_verification',{}).get('status')!='verified':raise ValueError('Actual image replay is unverified')
    rows=read_endpoints(entry['endpoint_path']);columns={(r['batch'],r['slot']):i for i,r in enumerate(rows)}
    if len(columns)!=len(rows) or len(rows)!=entry['native_trials']:raise ValueError('A readout view was counted as a native path')
    configs=configuration_grid();original=dict(id='preserved-threshold-gate',rule='preserved_threshold_gate',
        threshold_hz=job['decision_readout']['threshold_hz'],gate_fraction=job['decision_readout']['gate_fraction'],margin_hz=None)
    views=[original,*configs];shape=(len(views),len(rows));values={key:np.full(shape,np.nan) for key in FLOAT_FIELDS}
    values.update({key:np.zeros(shape,bool) for key in BOOL_FIELDS});values['timeout'][:]=True
    values['choice']=np.full(shape,-1,dtype=np.int16);filled=np.zeros(len(rows),bool);started=time.monotonic();output.mkdir(parents=True)
    for batch in job['native_plan']['batches']:
        if time.monotonic()-started>=seconds:raise TimeoutError('Partial derivation retained; it cannot enter fitting')
        prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
        inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz']);inv.bound(prefix+'selected_readout.npz',meta['artifacts']['selected_readout.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
            rates=causal_rates(a['pool_counts']);clock=a['time_ms'];ordered=population_order(rates)
        derived=evaluate(ordered,clock,batch['setting']['window_ms'],configs)
        gate=50.+original['gate_fraction']*batch['setting']['window_ms']
        with np.load(inv.get(prefix+'selected_readout.npz'),allow_pickle=False) as a:
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                column=columns[batch['index'],slot]
                if filled[column]:raise ValueError('A native trajectory was duplicated')
                for key in (*FLOAT_FIELDS,*BOOL_FIELDS,'choice'):
                    values[key][1:,column]=derived[key][:,slot]
                    if key in a.files:values[key][0,column]=a[key][slot]
                values['at_availability_gate'][0,column]=np.isclose(a['crossing_time_ms'][slot],gate,rtol=0,atol=1e-9)
                filled[column]=True
        progress=dict(status='running',phase='actual_spike_readout_grid',task=task,batches_done=batch['index']+1,
            batches_total=len(job['native_plan']['batches']),elapsed_seconds=time.monotonic()-started,
            views=len(views),views_are_not_neural_repetitions=True)
        write(output/'progress.json',progress)
        if batch['index']%5==0:print('READOUT_GRID '+json.dumps(progress,separators=(',',':')),flush=True)
    if not filled.all():raise ValueError('Some physical native trajectories were not transformed')
    for view in range(len(views)):
        if np.any((values['choice'][view]>=0)&(values['tie'][view]|values['timeout'][view])) or np.any(values['tie'][view]&values['timeout'][view]):
            raise ValueError('Choice/tie/timeout outcomes are inconsistent')
    paths=output/'native_paths.jsonl'
    with paths.open('x') as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    arrays=output/'readout_views.npz';np.savez_compressed(arrays,**values)
    result=dict(schema='compact_verified_native_readout_grid_v1',status='derived',task=task,views=views,
        source_jobs=str(jobs.resolve()),source_jobs_sha256=sha(jobs),source_proof=str(proof.resolve()),source_proof_sha256=sha(proof),
        source_inventory=str(inv.path.resolve()),source_inventory_sha256=sha(inv.path),source_bundle_sha256=job['bundle_sha256'],
        cohort_sha256=verified['cohort_sha256'],native_rows=str(paths.resolve()),native_rows_sha256=sha(paths),
        outcomes=str(arrays.resolve()),outcomes_sha256=sha(arrays),actual_native_paths=len(rows),actual_noisy_native_paths=sum(r['noise_level']>0 for r in rows),
        source_neural_stage=job['native_plan']['stage'],native_model=job['native_plan']['candidates'][0],
        native_seed=job['native_seed'],new_neural_trials=0,readout_views_are_not_repetitions=True,
        native_neurons_per_circuit=2000,dt_ms=.1,causal_rate_window_ms=50.,
        original_outcomes_retained=True,human_data_used=False,goal_complete=False,
        interpretation='Unresolved dominance competition is unanswered; equal maxima never select a population index. The legacy simultaneous-crossing policy remains view0.',
        algorithm_sha256=sha(ROOT/'behavioral/research/readout_grid.py'),tool_sha256=sha(__file__),wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,phase='readout_grid_complete',wall_seconds=result['wall_seconds'],goal_complete=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','proof','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    v=build(a.jobs,a.state,a.proof,a.task,a.output,a.seconds);print(json.dumps(dict(status=v['status'],native_paths=v['actual_native_paths'],views=len(v['views']),wall_seconds=v['wall_seconds'])))
