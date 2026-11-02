"""Independent deterministic input replay, exact slots and actual native-device proofs.

Derived from the qualified input-variability verifier; all spike, physical
clock, CPU/CUDA and concurrent-device checks are retained. Only the sensory
reconstruction and explicit input audit artifact names change.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import truncnorm
from behavioral.pilot.common import sha
from behavioral.research.background_drive_gpu import BACKEND,merge_worker_results,validate_counts
from behavioral.research.background_drive_plan import dispatch,DATA_PHASE,NATIVE_SEED
from behavioral.research.dual_gpu import native_equal
from decision.validation import compare_snapshots


def require(value,message):
    if not value:raise ValueError(message)


def evidence(original,spec,item,task,classes,train_scale):
    """No call to producer: sensory evidence must be exactly unchanged."""
    mu=np.asarray(original,dtype=np.float64)
    if (set(spec)!={'scale'} or spec['scale'] not in (.975,1.,1.025)
            or mu.shape!=(30,len(classes)) or task not in ('3class','4class')
            or not np.isfinite(mu).all() or np.any(mu<0) or train_scale<=0):
        raise ValueError('Independent unchanged input identity differs')
    return mu.copy()


def validate_rows(rows,plan,policy):
    from behavioral.research.case_locked_readout import require_row_policy
    expected={}
    for b in plan['batches'][3:]:
        if b['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is not None:expected[b['setting']['id'],item['index']]=(b,slot,item)
    seen=set();paths=set()
    for row in rows:
        if row['phase']!=DATA_PHASE:continue
        key=row['candidate'],row['index'];require(key in expected and key not in seen,'Unexpected/duplicate image condition')
        b,slot,item=expected[key]
        require(row['setting']==b['setting'] and row['batch']==b['index'] and row['slot']==slot==item['expected_slot']
            and row['repeat']==0 and row['split']=='test_noisy'
            and all(row[n]==item[n] for n in ('source_id','label','noise_level')),'Actual image/noise/slot/model alignment differs')
        require_row_policy(row,policy);p=row['physical_native_path']
        require(p['version']==1 and p['seed']==NATIVE_SEED==row['native_seed'] and p['batch']==b['index'] and p['slot']==slot,'Actual native stream differs')
        path=p['ref'],p['version'],p['batch'],p['slot'],p['seed']
        require(path not in paths,'A native path was duplicated');paths.add(path);seen.add(key)
    require(seen==set(expected),'All input conditions must cover all presented noisy stimuli')
    return dict(status='verified',native_data_paths=len(paths),noisy_images=plan['coverage']['noisy_images'],
        native_repeats_per_image=1,conditions=plan['coverage']['conditions'],technical_replays_excluded=True,
        full_presented_stimulus_coverage=True,final_R10_confirmation=False)


def verify_old_anchor(inv,job,code):
    spec=job['baseline_anchor'];path=inv.get(code+spec['relative_path'])
    require(sha(path)==spec['sha256'],'Published reference raw anchor changed')
    with np.load(path,allow_pickle=False) as a:old={n:a[n] for n in a.files}
    with np.load(inv.get('human_outputs/parallel_workers/gpu0/replay_serial/activity.npz'),allow_pickle=False) as a:actual={n:a[n] for n in a.files}
    check=native_equal(old,actual)
    require(check['passed'] and np.array_equal(old['input_evidence'],actual['input_evidence'])
        and np.array_equal(old['gain_hz'],actual['gain_hz']),'New unchanged input fails exact old native spike/count/raster replay')
    saved=inv.json('human_outputs/parallel_workers/gpu0/baseline_anchor_verification.json')
    require(saved['status']=='verified' and saved['anchor_sha256']==spec['sha256'] and saved['checks']==check,
            'Worker old-reference spike proof differs')
    return dict(status='verified',reference=spec,actual_spike_checks=check,extra_scored_trials=0)


def verify_parallel(inv,job,plan,cfg,cpu,code):
    prefix='human_outputs/';execution=inv.json(prefix+'parallel_execution.json');allocation=dispatch(plan)
    require(job.get('native_execution')==BACKEND and job.get('required_GPU_workers')==2
        and execution['schema']==BACKEND and execution['status']=='complete','Exact complete two-device case-policy executor required')
    require(execution['actual_extra_replay_paths_used_as_data']==0
        and execution['dispatch']==allocation==inv.json(prefix+'parallel_dispatch.json'),'Replay cannot add repetitions or change canonical dispatch')
    workers=execution['workers'];merged=merge_worker_results(plan,workers,complete=True)
    require(merged==inv.json(prefix+'result.json')['batches'],'Canonical results are not the complete disjoint worker union')
    for name in ('behavioral/research/case_parallel_gpu.py','behavioral/research/background_drive_gpu.py','behavioral/research/dual_gpu.py'):
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]
        require(sha(root/name)==sha(inv.get(code+name)),'Executor interpretation changed: '+name)
    gates={};devices=[];arrays={};intervals=[]
    from tools.collect_connected_wang_results import verify_rasters
    for gpu,w in enumerate(workers):
        folder=prefix+f'parallel_workers/gpu{gpu}/';compiled=inv.json(folder+'compiled.json')
        require(w==inv.json(folder+'result.json') and w['config']==cfg.to_dict()==compiled['config']
            and w['physical_pci']==compiled['physical_pci'] and compiled['visible_devices']==str(gpu),
            'Physical device/full2000neuron configuration differs')
        devices.append(w['physical_pci']);gate_path=prefix+w['gate_path']+'/'
        gate=inv.json(gate_path+'report.json')
        require(sha(inv.get(gate_path+'report.json'))==w['gate_sha256']==compiled['gate_sha256']
            and gate['passed'] and gate['source_hashes']==cpu['source_hashes'] and gate['batch_size']==2
            and gate['full_neurons_per_replica']==2000 and gate['runtime_parameter_replacement'],
            'Per-device actual full-neuron CUDA gate differs')
        checks={}
        for name in ('default','mixed_ab','mixed_ba','excitation_only','membrane_only'):
            spec=cpu['cases'][str(cfg.n_choices)]['files'][name+'.npz'];fixture=inv.get(code+'validation_evidence/tunable/'+spec['path'])
            require(sha(fixture)==spec['sha256'],'CPU fixture changed')
            with np.load(fixture,allow_pickle=False) as a:left={n:a[n] for n in a.files}
            with np.load(inv.get(gate_path+name+'.npz'),allow_pickle=False) as a:right={n:a[n] for n in a.files}
            checks[name]=compare_snapshots(left,right)
            require(checks[name]['passed'] and gate['cases'][name]['passed'],'Independent per-device CPU/CUDA check failed')
        gates[str(gpu)]=checks
        for phase in (('serial','parallel') if gpu==0 else ('parallel',)):
            path=folder+'replay_'+phase+'/';metadata=inv.json(path+'batch.json');batch=plan['batches'][allocation['replay_batch_index']]
            require(all(metadata[n]==batch[n] for n in ('index','items','setting','phase'))
                and metadata['decision_readout_policy']==job['decision_readout']
                and metadata['selected_readout_backend']=='exact_case_locked_policy_v1','Actual-image replay policy/slots differ')
            for n,spec in metadata['artifacts'].items():inv.bound(path+n,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as a:raw={n:a[n].copy() for n in a.files}
            validate_counts(raw,cfg.n_choices);verify_rasters(raw,raw['pool_counts'],cfg.n_choices);arrays[gpu,phase]=raw
        record=inv.json(folder+'replay_parallel.json');intervals.append(record)
        require(record['index']==allocation['replay_batch_index'] and np.isfinite([record['native_start'],record['native_end'],record['native_seconds']]).all()
            and record['native_end']>record['native_start']
            and abs(record['native_seconds']-(record['native_end']-record['native_start']))<1e-8,'Invalid measured replay interval')
    require(len(set(devices))==2 and max(r['native_start'] for r in intervals)<min(r['native_end'] for r in intervals),
        'Two distinct concurrently executing physical GPUs required')
    checks={};serial=arrays[0,'serial']
    for gpu in (0,1):
        actual=arrays[gpu,'parallel'];checks[str(gpu)]=native_equal(serial,actual)
        require(checks[str(gpu)]['passed'] and np.array_equal(serial['input_evidence'],actual['input_evidence'])
            and np.array_equal(serial['gain_hz'],actual['gain_hz']),'Actual input/count/raster replay differs across devices')
    approval=inv.json(prefix+'parallel_replay_approved.json')
    require(sha(inv.get(prefix+'parallel_replay_approved.json'))==execution['replay_proof_sha256']
        and approval['checks']==checks and approval['physical_devices']==devices
        and approval['replay_paths_not_counted_as_extra_repetitions'],'Actual-image replay approval differs')
    owner=allocation['replay_owner'];replay=allocation['replay_batch_index']
    for name in ('activity.npz','readout.npz','selected_readout.npz','background_drive.json','batch.json'):
        require(sha(inv.get(prefix+f'batches/batch_{replay:04d}/'+name))==sha(inv.get(prefix+f'parallel_workers/gpu{owner}/replay_parallel/'+name)),
            'Canonical replay is not the approved actual native path')
    serial_t=inv.json(prefix+'parallel_workers/gpu0/replay_serial.json')
    measured_speedup=2*serial_t['native_seconds']/(max(r['native_end'] for r in intervals)-min(r['native_start'] for r in intervals))
    return dict(status='verified',backend=BACKEND,physical_pci=devices,independent_cpu_cuda=gates,
        actual_image_replay=checks,canonical_batches=len(merged),extra_replay_paths_used_as_data=0,
        measured_two_device_native_throughput_speedup=measured_speedup,
        replay_overlap_seconds=min(r['native_end'] for r in intervals)-max(r['native_start'] for r in intervals))


def check_background_arrays(arrays,k,scale):
    if set(arrays)!={'background_e_hz','background_i_hz'} or k not in (3,4) or scale not in (.975,1.,1.025):
        raise ValueError('Actual physical parameter array identity differs')
    expected_e=np.concatenate([np.r_[np.full(k*240,2392.*scale),np.full(1600-k*240,2400.*scale)] for _ in range(20)])
    expected_i=np.full(8000,2400.*scale)
    for name,expected in [('background_e_hz',expected_e),('background_i_hz',expected_i)]:
        value=arrays[name]
        require(value.dtype==np.float64 and value.shape==expected.shape and np.array_equal(value,expected),
                'Actual standalone background parameter values differ')


def verify_background_arguments(inv,path,cfg,setting,meta):
    file=inv.get(path+'background_arguments.npz')
    require(sha(file)==meta['actual_background_arguments_sha256'],'Actual standalone argument binding differs')
    with np.load(file,allow_pickle=False) as z:arrays={n:z[n] for n in z.files}
    check_background_arrays(arrays,cfg.n_choices,setting['background_drive']['scale'])


def verify_parameter_effect(inv,path,job,code):
    with np.load(inv.get(code+job['baseline_anchor']['relative_path']),allow_pickle=False) as z:old={n:z[n] for n in z.files}
    with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as z:new={n:z[n] for n in z.files}
    require(np.array_equal(old['input_evidence'],new['input_evidence']) and np.array_equal(old['gain_hz'],new['gain_hz']),
            'Parameter sensitivity changes the sensory input')
    check=native_equal(old,new);saved=inv.json(path+'background_effect.json')
    require(not check['passed'] and not check['checks']['pool_counts'] and check['checks']['time_ms']
            and saved['native_comparison']==check and saved['status']=='verified_same_input_parameter_response'
            and saved['reference_anchor_sha256']==job['baseline_anchor']['sha256']
            and saved['technical_not_an_extra_human_trial'], 'Native background coefficient did not change the actual raw response')
