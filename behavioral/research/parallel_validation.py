"""Independent acceptance of the two-device execution, including actual image replay."""
from __future__ import annotations
import math
import zipfile
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from .parallel_gpu import BACKEND,dispatch,merge_worker_results,validate_counts
from .dual_gpu import native_equal
from decision.validation import compare_snapshots
from decision.extended_validation import source_hashes


def require(value,message):
    if not value:raise ValueError(message)


def adoption_receipt(path,repo):
    """Accept only the preserved, independently checked dual-device experiment."""
    path=Path(path);repo=Path(repo);proof=read(path)
    require(proof['schema']=='full_wang_dual_gpu_verified_v1' and proof['status']=='verified'
        and proof['version']==1 and proof['parallel_native_execution_faster']
        and proof['new_independent_image_repetitions']==0
        and proof['full_neurons_per_replica']==2000 and proof['replicas_per_physical_gpu']==20,
        'A complete independent full-neuron dual-GPU receipt is required')
    state_root=path.parent.parent
    run=state_root.name;jobs=repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    require(sha(jobs)==proof['jobs_manifest_sha256'],'Dual-GPU submitted source manifest changed')
    manifest=read(jobs);job=manifest['jobs'][0]
    require(job['kernel_slug']==proof['ref'] and sha(job['bundle_path'])==job['bundle_sha256'],'Dual-GPU source identity changed')
    inventory=state_root/'artifact_inventory'/(job['job']+'.json')
    require(sha(inventory)==proof['inventory_sha256'] and read(inventory)['backup_complete'],'Dual-GPU artifacts are not fully preserved')
    with zipfile.ZipFile(job['bundle_path']) as archive:cpu=__import__('json').loads(archive.read('validation_evidence/tunable/report.json'))
    require(cpu['passed'] and cpu['source_hashes']==source_hashes(),'Dual-GPU proof belongs to different native equations')
    for k in ('3','4'):
        case=proof['cases'][k]
        require(case['status']=='verified' and len(set(case['physical_pci']))==2
            and case['measured_native_only_speedup']>1
            and all(v['passed'] for v in case['exact_native_replay'].values())
            and set(case['independent_cpu_cuda_checks'])=={'0','1'}
            and all(len(v)==5 and all(check['passed'] for check in v.values()) for v in case['independent_cpu_cuda_checks'].values()),
            'Two independently replayed physical devices are required for both tasks')
    return dict(schema='dual_gpu_adoption_receipt_v1',verified_proof_sha256=sha(path),
        verified_proof_path=str(path.resolve()),probe_ref=proof['ref'],probe_version=1,
        jobs_manifest_sha256=proof['jobs_manifest_sha256'],inventory_sha256=proof['inventory_sha256'],
        unchanged_native_source_hashes=cpu['source_hashes'],actual_image_replay_required=True,
        probe_is_not_a_human_fit=True)


def verify_parallel(inv,job,plan,cfg,cpu,code):
    """Call only after canonical batches have passed serial input/readout checks."""
    prefix='human_outputs/';proof=inv.json(prefix+'parallel_execution.json')
    require(job['native_execution']==BACKEND and proof['schema']==BACKEND and proof['status']=='complete',
        'Explicit complete parallel execution required')
    require(proof['actual_extra_replay_paths_used_as_data']==0 and proof['dispatch']==dispatch(plan),
        'Replay checks cannot create additional neural observations')
    require(inv.json(prefix+'parallel_dispatch.json')==dispatch(plan),'Saved device dispatch differs')
    receipt=inv.json(code+'validation_evidence/dual_gpu_adoption.json')
    require(receipt==job['dual_gpu_adoption_receipt'] and receipt['unchanged_native_source_hashes']==cpu['source_hashes'],
        'Registered dual-device adoption receipt differs')
    workers=proof['workers'];merged=merge_worker_results(plan,workers,complete=True)
    require(merged==inv.json(prefix+'result.json')['batches'],'Canonical result is not the complete disjoint worker union')
    checks={};pcis=[];arrays={};intervals=[];replay=dispatch(plan)['replay_batch_index']
    from tools.collect_connected_wang_results import verify_rasters
    for gpu in (0,1):
        folder=prefix+f'parallel_workers/gpu{gpu}/';worker=inv.json(folder+'result.json');compiled=inv.json(folder+'compiled.json')
        require(worker==workers[gpu] and worker['gpu']==gpu and worker['config']==cfg.to_dict()==compiled['config']
            and worker['physical_pci']==compiled['physical_pci'] and compiled['visible_devices']==str(gpu),
            'Physical device/full native configuration differs')
        pcis.append(worker['physical_pci']);gate_path=prefix+worker['gate_path']+'/'
        gate=inv.json(gate_path+'report.json')
        require(sha(inv.get(gate_path+'report.json'))==worker['gate_sha256']==compiled['gate_sha256']
            and gate['passed'] and gate['source_hashes']==cpu['source_hashes'] and gate['batch_size']==2
            and gate['full_neurons_per_replica']==2000 and gate['runtime_parameter_replacement'],
            'Per-device full-neuron CUDA gate differs')
        comparisons={}
        for name in ('default','mixed_ab','mixed_ba','excitation_only','membrane_only'):
            spec=cpu['cases'][str(cfg.n_choices)]['files'][name+'.npz'];fixture=inv.get(code+'validation_evidence/tunable/'+spec['path'])
            require(sha(fixture)==spec['sha256'],'CPU fixture changed')
            with np.load(fixture,allow_pickle=False) as f:left={n:f[n] for n in f.files}
            with np.load(inv.get(gate_path+name+'.npz'),allow_pickle=False) as f:right={n:f[n] for n in f.files}
            comparisons[name]=compare_snapshots(left,right)
            require(comparisons[name]['passed'] and gate['cases'][name]['passed'],'Independent per-device CPU/CUDA comparison failed')
        checks[str(gpu)]=comparisons
        for phase in (('serial','parallel') if gpu==0 else ('parallel',)):
            path=folder+'replay_'+phase+'/';metadata=inv.json(path+'batch.json')
            require(all(metadata[key]==plan['batches'][replay][key] for key in ('index','items','setting','phase')),
                'Actual-image replay batch/slot/input setting changed')
            for name,spec in metadata['artifacts'].items():inv.bound(path+name,spec)
            with np.load(inv.get(path+'activity.npz'),allow_pickle=False) as f:raw={n:f[n].copy() for n in f.files}
            validate_counts(raw,cfg.n_choices);verify_rasters(raw,raw['pool_counts'],cfg.n_choices);arrays[gpu,phase]=raw
        timing=inv.json(folder+'replay_parallel.json');intervals.append(timing)
        require(timing['index']==replay and math.isfinite(timing['native_start']) and math.isfinite(timing['native_end'])
            and timing['native_start']<timing['native_end'] and math.isclose(timing['native_end']-timing['native_start'],timing['native_seconds'],rel_tol=1e-9),
            'Actual image replay timing is invalid')
    require(len(set(pcis))==2 and max(t['native_start'] for t in intervals)<min(t['native_end'] for t in intervals),
        'Two distinct concurrently executing physical devices required')
    replay_checks={};left=arrays[0,'serial']
    for gpu in (0,1):
        right=arrays[gpu,'parallel'];replay_checks[str(gpu)]=native_equal(left,right)
        require(replay_checks[str(gpu)]['passed'] and np.array_equal(left['input_evidence'],right['input_evidence'])
            and np.array_equal(left['gain_hz'],right['gain_hz']),'Real image spikes or schedules differ under parallel execution')
    approved=inv.json(prefix+'parallel_replay_approved.json')
    require(sha(inv.get(prefix+'parallel_replay_approved.json'))==proof['replay_proof_sha256']
        and approved['checks']==replay_checks and approved['actual_input_batch']==replay
        and approved['replay_paths_not_counted_as_extra_repetitions'],'Actual-image replay approval differs')
    owner=dispatch(plan)['replay_owner'];canonical=prefix+f'batches/batch_{replay:04d}/'
    source=prefix+f'parallel_workers/gpu{owner}/replay_parallel/'
    for name in ('activity.npz','readout.npz','selected_readout.npz','batch.json'):
        require(sha(inv.get(canonical+name))==sha(inv.get(source+name)),'Canonical replay is not the approved actual native path')
    return dict(status='verified',backend=BACKEND,physical_pci=pcis,independent_cpu_cuda=checks,
        actual_image_replay=replay_checks,actual_image_batch=replay,canonical_batches=len(merged),
        extra_replay_paths_used_as_data=0,serial_meaning_preserved=True,
        execution_proof_sha256=sha(inv.get(prefix+'parallel_execution.json')))
