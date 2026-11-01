"""Independent actual-image and CPU/CUDA verification of the two-GPU R10 executor.

Every canonical batch is separately replayed by the parent collector. Here the
extra device replays prove execution equivalence and are excluded from R10.
"""
from __future__ import annotations
import numpy as np
from behavioral.pilot.common import sha
from behavioral.research.case_parallel_gpu import BACKEND,dispatch,merge_worker_results,validate_counts
from behavioral.research.dual_gpu import native_equal
from decision.validation import compare_snapshots


def require(value,message):
    if not value:raise ValueError(message)


def verify_parallel(inv,job,plan,cfg,cpu,code):
    prefix='human_outputs/';execution=inv.json(prefix+'parallel_execution.json');allocation=dispatch(plan)
    require(job.get('native_execution')==BACKEND and job.get('required_GPU_workers')==2
        and execution['schema']==BACKEND and execution['status']=='complete','Exact complete two-device case-policy executor required')
    require(execution['actual_extra_replay_paths_used_as_data']==0
        and execution['dispatch']==allocation==inv.json(prefix+'parallel_dispatch.json'),'Replay cannot add repetitions or change canonical dispatch')
    workers=execution['workers'];merged=merge_worker_results(plan,workers,complete=True)
    require(merged==inv.json(prefix+'result.json')['batches'],'Canonical results are not the complete disjoint worker union')
    for name in ('behavioral/research/case_parallel_gpu.py','behavioral/research/dual_gpu.py'):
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
    for name in ('activity.npz','readout.npz','selected_readout.npz','batch.json'):
        require(sha(inv.get(prefix+f'batches/batch_{replay:04d}/'+name))==sha(inv.get(prefix+f'parallel_workers/gpu{owner}/replay_parallel/'+name)),
            'Canonical replay is not the approved actual native path')
    serial_t=inv.json(prefix+'parallel_workers/gpu0/replay_serial.json')
    measured_speedup=2*serial_t['native_seconds']/(max(r['native_end'] for r in intervals)-min(r['native_start'] for r in intervals))
    return dict(status='verified',backend=BACKEND,physical_pci=devices,independent_cpu_cuda=gates,
        actual_image_replay=checks,canonical_batches=len(merged),extra_replay_paths_used_as_data=0,
        measured_two_device_native_throughput_speedup=measured_speedup,
        replay_overlap_seconds=min(r['native_end'] for r in intervals)-max(r['native_start'] for r in intervals))
