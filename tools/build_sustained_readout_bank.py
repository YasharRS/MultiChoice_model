"""Derive prespecified dwell views from all hash-verified R10 native shards.

No simulation, SNN change or human-response fitting. Shard saves are retained;
the final manifest is published only after full identity/coverage checks.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, json, sys, time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read, write, sha
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.sustained_readout import evaluate, configurations
from behavioral.research.dominance_readout import population_order
from behavioral.research.gated_readout import gated_readout
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory
from tools.fit_repeated_wang_humans import checked_inputs

FLOAT_FIELDS=('crossing_time_ms','neural_latency_ms','confidence_rate_gap_hz',
              'winner_rate_hz','runner_up_rate_hz','dwell_start_ms')
BOOL_FIELDS=('tie','timeout','pre_stimulus_crossing')


def native_key(row):
    p=row['physical_native_path']
    return p['ref'], p['version'], p['batch'], p['slot'], p['seed']


def legacy_matches(row, values, slot):
    for key in ('choice','tie','timeout'):
        if row[key] != values[key][slot]:raise ValueError('Recomputed legacy response differs')
    for key, name, factor in [('L_s','neural_latency_ms',.001),('gap_hz','confidence_rate_gap_hz',1.)]:
        actual=float(values[name][slot])*factor; expected=row[key]
        if ((expected is None) != (not np.isfinite(actual)) or
                expected is not None and not np.isclose(actual,expected,rtol=1e-10,atol=1e-12)):
            raise ValueError('Recomputed legacy latency/gap differs')


def derive(human_root, proof_path, task, output, *, seconds=2700):
    human_root,proof_path,output=(Path(p).resolve() for p in (human_root,proof_path,output))
    if output.exists():raise FileExistsError('Preserve immutable derivation attempts')
    if not 0 < seconds <= 2700:raise ValueError('At most45 minutes per local derivation')
    started=time.monotonic();proof,entry,_,_=checked_inputs(human_root,proof_path,task)
    canonical=read_endpoints(entry['endpoint_path']);expected={native_key(r):r for r in canonical}
    configs=configurations();legacy=dict(id='legacy-gate075',rule='legacy_threshold_gate',
        threshold_hz=entry['decision_readout']['threshold_hz'],margin_hz=None,dwell_ms=0.,gate_fraction=.75)
    if entry['decision_readout']['gate_fraction'] != .75:raise ValueError('Expected preserved gate075 reference')
    protocol=dict(schema='sustained_readout_protocol_v1',views=[legacy,*configs],input_onset_ms=50.,
        causal_rate_window_ms=50.,decision_timestamp='end of same-winner observed dwell',
        unresolved_competition='timeout; no arbitrary pool-index choice',new_neural_trials=0,
        source_bank=str(proof_path),source_bank_sha256=sha(proof_path),
        selected_on_human_outcomes=False,independent_final_test=False,
        literature='https://doi.org/10.1371/journal.pone.0002534',
        adaptation='Prespecified rate/gap dwell family; not a claimed exact copy of the paper selectivity rule',
        code_sha256=sha(ROOT/'behavioral/research/sustained_readout.py'),tool_sha256=sha(__file__))
    output.mkdir(parents=True);write(output/'protocol.json',protocol)
    parts=[];control_reference={};seen=set();source_records=[]
    for shard,source in enumerate(proof['inputs']):
        if time.monotonic()-started >= seconds:raise TimeoutError('Incomplete derivation retained')
        p=Path(source['proof']);verified=read(p);run=verified['run_id'];base=p.parent.parent
        jobs_path=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json';state=base/'deployment.json'
        manifest=read(jobs_path);job=next(j for j in manifest['jobs'] if j['kernel_slug']==source['ref'])
        saved=next(e for e in verified['jobs'] if e['task']==task)
        if (verified['jobs_manifest_sha256'] != sha(jobs_path) or saved['source_bundle_sha256'] != sha(job['bundle_path'])
                or saved['native_seed'] != entry['native_seed'] or saved['locked_candidate'] != entry['locked_candidate']):
            raise ValueError('Native source/model/seed provenance changed')
        inv=Inventory(base/'artifact_inventory'/(job['job']+'.json'),job,read(state)['jobs'][job['job']],base)
        if not inv.value['backup_complete'] or sha(inv.path) != saved['inventory_sha256']:
            raise ValueError('Full native artifact preservation required')
        rows=read_endpoints(saved['endpoint_path']);lookup={(r['batch'],r['slot']):r for r in rows}
        kept=[];columns={key:[] for key in (*FLOAT_FIELDS,*BOOL_FIELDS,'choice')}
        for batch in job['native_plan']['batches']:
            if time.monotonic()-started >= seconds:raise TimeoutError('Partial shard retained; no valid complete manifest')
            prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
            inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
                clock=a['time_ms'];rates=causal_rates(a['pool_counts'])
            if rates.shape != (20,int(task[0]),30000) or not np.allclose(clock,np.arange(30000)*.1,atol=1e-8,rtol=0):
                raise ValueError('Actual population/clock dimensions differ')
            original=gated_readout(rates,clock,threshold_hz=legacy['threshold_hz'],window_ms=1000.,gate_fraction=.75)
            derived=evaluate(population_order(rates),clock,configs)
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                row=lookup[batch['index'],slot];legacy_matches(row,original,slot)
                controls=row['phase'] in ('background_control','rotating_control')
                if not controls and row['phase'] != 'full_repeated_evaluation':raise ValueError('Unexpected native stage')
                values={}
                for key in (*FLOAT_FIELDS,*BOOL_FIELDS,'choice'):
                    first=original[key][slot] if key in original else np.nan
                    values[key]=np.r_[first,derived[key][:,slot]]
                if controls:
                    control=(row['phase'],slot,row['native_seed'])
                    if control in control_reference:
                        for key in values:np.testing.assert_equal(values[key],control_reference[control][key])
                        continue
                    control_reference[control]=values
                else:
                    key=native_key(row)
                    if key not in expected or row != expected[key] or key in seen:
                        raise ValueError('Full-image row missing, duplicated or changed')
                    seen.add(key)
                kept.append(row)
                for key,value in values.items():columns[key].append(value)
            if batch['index'] % 5 == 0:
                progress=dict(status='running',task=task,shard=shard+1,shards=len(proof['inputs']),
                    batches_done=batch['index']+1,batches_total=len(job['native_plan']['batches']),
                    elapsed_seconds=time.monotonic()-started,new_neural_trials=0)
                write(output/'progress.json',progress);print('SUSTAINED '+json.dumps(progress),flush=True)
        folder=output/f's{shard}';folder.mkdir()
        rows_path=folder/'rows.jsonl'
        with rows_path.open('x') as stream:
            for row in kept:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        arrays=folder/'views.npz';np.savez_compressed(arrays,**{key:np.stack(value,axis=1) for key,value in columns.items()})
        parts.append(dict(rows=str(rows_path),rows_sha256=sha(rows_path),arrays=str(arrays),arrays_sha256=sha(arrays),n=len(kept)))
        source_records.append(dict(proof=str(p),sha256=sha(p),inventory=str(inv.path),inventory_sha256=sha(inv.path),
            jobs=str(jobs_path),jobs_sha256=sha(jobs_path)))
        write(output/'partial.json',dict(status='partial',parts=parts,sources=source_records,protocol_sha256=sha(output/'protocol.json')))
    if set(seen) != set(expected):raise ValueError('Missing original R10 paths')
    if sum(key[0]=='background_control' for key in control_reference) != 20:raise ValueError('Exactly20 unique background controls required')
    rows=[];blocks={key:[] for key in (*FLOAT_FIELDS,*BOOL_FIELDS,'choice')}
    for part in parts:
        rows.extend(read_endpoints(part['rows']))
        with np.load(part['arrays'],allow_pickle=False) as a:
            for key in blocks:blocks[key].append(a[key])
    rows_path=output/'native_rows.jsonl'
    with rows_path.open('x') as stream:
        for row in rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    arrays=output/'views.npz';np.savez_compressed(arrays,**{key:np.concatenate(value,axis=1) for key,value in blocks.items()})
    result=dict(protocol,schema='verified_full_R10_sustained_views_v1',status='derived',task=task,
        original_full_native_paths=len(expected),native_rows=str(rows_path),native_rows_sha256=sha(rows_path),
        outcomes=str(arrays),outcomes_sha256=sha(arrays),sources=source_records,parts=parts,
        native_paths_with_unique_controls=len(rows),legacy_exactly_reproduced=True,wall_seconds=time.monotonic()-started,
        views_are_not_repetitions=True,goal_achieved=False,protocol_sha256=sha(output/'protocol.json'))
    write(output/'manifest.json',result);write(output/'progress.json',dict(status='derived',task=task,wall_seconds=result['wall_seconds']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('human-root','proof-path','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=float,default=2700)
    a=p.parse_args();r=derive(a.human_root,a.proof_path,a.task,a.output,seconds=a.seconds)
    print(json.dumps(dict(status=r['status'],task=a.task,native_paths=r['original_full_native_paths'],wall_seconds=r['wall_seconds'])))
