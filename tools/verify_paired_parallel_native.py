"""Independent two-device parity, overlap and canonical-coverage verification."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import sha
from decision.validation import compare_snapshots
from tools.collect_connected_wang_results import verify_rasters

BACKEND='two_gpu_paired_learning_R1_v1'
GATES=('default','mixed_ab','mixed_ba','excitation_only','membrane_only')


def require(value,message):
    if not value:raise ValueError(message)


def canonical_raster(raw,prefix):
    values=[np.asarray(raw[prefix+'_'+n]) for n in ('indices','times_ms','trial_ids','pool_ids')]
    order=np.lexsort((values[3],values[2],values[0],np.rint(values[1]/.1).astype(np.int64)))
    return [v[order] for v in values]


def replay_equal(left,right,k):
    for value in (left,right):
        counts=value['pool_counts'];clock=value['time_ms']
        require(counts.shape==(20,k,30000) and counts.dtype.kind in 'iu' and
            np.all((counts>=0)&(counts<=240)), 'Replay full-neuron population counts differ')
        require(clock.shape==(30000,) and np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8),
            'Replay physical clock differs')
        verify_rasters(value,counts,k)
    for name in ('pool_counts','time_ms','input_evidence','gain_hz'):
        require(np.array_equal(left[name],right[name]),'Serial/concurrent actual input/count equality failed: '+name)
    for prefix in ('raster','raster_i'):
        require(all(np.array_equal(a,b) for a,b in zip(canonical_raster(left,prefix),canonical_raster(right,prefix))),
            'Serial/concurrent canonical neuron raster equality failed')
    return dict(passed=True,counts_clock_inputs_and_canonical_rasters_equal=True)


def concurrent_interval(records):
    require(len(records)==2,'Two physical replay intervals required')
    for r in records:
        values=[r['native_start'],r['native_end'],r['native_seconds']]
        require(np.isfinite(values).all() and r['native_end']>r['native_start']
            and abs(r['native_seconds']-(r['native_end']-r['native_start']))<1e-8,
            'Invalid measured native execution interval')
    overlap=min(r['native_end'] for r in records)-max(r['native_start'] for r in records)
    require(overlap>0,'No measured concurrent native execution on the two devices')
    return float(overlap)


def canonical_coverage(plan,execution,result):
    expected={str(g):list(range(g,len(plan['batches']),2)) for g in (0,1)}
    require(execution.get('schema')==BACKEND and execution.get('status')=='complete'
        and execution.get('actual_extra_replay_paths_used_as_data')==0, 'Incomplete or re-counted parallel execution')
    workers=execution['workers'];require(len(workers)==2,'Exactly two device result records required')
    rows=[];devices=[]
    for g,w in enumerate(workers):
        require(type(w.get('gpu')) is int and w['gpu']==g and w.get('status')=='complete'
            and w['assigned_batches']==expected[str(g)],'Device/assignment/coverage changed')
        require([r['index'] for r in w['batches']]==expected[str(g)],'Missing or duplicated canonical device batch')
        devices.append(w['physical_pci'])
        for r in w['batches']:
            b=plan['batches'][r['index']]
            require(r['n']==sum(i is not None for i in b['items']) and r['candidate']==b['setting']['id']
                and r['phase']==b['phase'],'Parallel result candidate/slot/phase differs')
            rows.append(dict(r,gpu=g))
    require(all(isinstance(d,str) and d for d in devices) and len(set(devices))==2,
        'Two distinct CUDA-visible PCI devices were not established')
    rows.sort(key=lambda r:r['index'])
    require(rows==result['batches'] and sum(r['n'] for r in rows)==result['trial_count'],
        'Canonical native result union or actual trial count differs')
    return dict(batches_by_gpu=expected,physical_devices=devices,canonical_batches=len(rows),
        canonical_trials=sum(r['n'] for r in rows),extra_replay_paths_used_as_observations=0)


def verify_parallel(inv,job,cpu,code,cfg,result,prefix='human_outputs/'):
    require(job.get('native_execution')==BACKEND and job.get('required_GPU_workers')==2,
        'Explicit two-device paired R1 backend required')
    plan=job['native_plan'];require(plan['stage']=='robust_connector_search','R1 screen scope differs')
    execution=inv.json(prefix+'parallel_execution.json');coverage=canonical_coverage(plan,execution,result)
    replay=next(b['index'] for b in plan['batches'] if any(i is not None and 'control' not in i for i in b['items']))
    dispatch=dict(batches_by_gpu=coverage['batches_by_gpu'],replay_batch_index=replay,
        replay_owner=replay%2,native_plan_sha256=plan['plan_sha256'])
    require(execution['dispatch']==dispatch==inv.json(prefix+'parallel_dispatch.json'),'Parallel canonical dispatch differs')
    approval=inv.json(prefix+'parallel_replay_approved.json')
    require(approval['status']=='verified' and approval['actual_input_batch']==replay
        and approval['replay_paths_not_counted_as_extra_repetitions'] is True
        and sha(inv.get(prefix+'parallel_replay_approved.json'))==execution['replay_proof_sha256'],
        'Missing exact actual-input concurrent replay gate')
    def arrays(path):
        with np.load(inv.get(prefix+path+'/activity.npz'),allow_pickle=False) as a:
            return {n:a[n].copy() for n in a.files}
    serial=arrays('parallel_workers/gpu0/replay_serial');checks={};gates={};intervals=[]
    for g,w in enumerate(execution['workers']):
        folder=f'parallel_workers/gpu{g}'
        require(w['config']==cfg.to_dict(),'Physical worker full-neuron config changed')
        compiled=inv.json(prefix+folder+'/compiled.json')
        require(compiled['physical_pci']==w['physical_pci'] and compiled['visible_devices']==str(g)
            and compiled['config']==cfg.to_dict(),'CUDA-visible device/config differs')
        gate_path='gpu_validation' if g==0 else folder+'/gpu_validation'
        require(w['gate_path']==gate_path and w['gate_sha256']==sha(inv.get(prefix+gate_path+'/report.json')),
            'Physical worker CPU/CUDA gate identity differs')
        gate=inv.json(prefix+gate_path+'/report.json')
        require(gate['passed'] and gate['full_neurons_per_replica']==2000 and gate['batch_size']==2
            and gate['source_hashes']==cpu['source_hashes'] and gate['runtime_parameter_replacement'] is True,
            'Full-neuron CPU/CUDA gate failed on a physical device')
        values={}
        for name in GATES:
            spec=cpu['cases'][str(cfg.n_choices)]['files'][name+'.npz']
            with np.load(inv.get(code+'validation_evidence/tunable/'+spec['path']),allow_pickle=False) as a:reference={n:a[n] for n in a.files}
            with np.load(inv.get(prefix+gate_path+'/'+name+'.npz'),allow_pickle=False) as a:actual={n:a[n] for n in a.files}
            value=compare_snapshots(reference,actual)
            require(value['passed'] and gate['cases'][name]['passed'], 'Independent physical-device CPU/CUDA replay failed')
            values[name]=value
        gates[str(g)]=values
        parallel=arrays(folder+'/replay_parallel');checks[str(g)]=replay_equal(serial,parallel,cfg.n_choices)
        interval=inv.json(prefix+folder+'/replay_parallel.json')
        require(interval['index']==replay,'Concurrent replay used the wrong actual image batch')
        intervals.append(interval)
    overlap=concurrent_interval(intervals)
    require(approval['physical_devices']==coverage['physical_devices'],'Replay PCI provenance changed')
    replay_equal(arrays('parallel_workers/gpu'+str(replay%2)+'/replay_parallel'),
        arrays('batches/batch_'+f'{replay:04d}'),cfg.n_choices)
    return dict(status='verified',schema=BACKEND,coverage=coverage,physical_device_CPU_CUDA=gates,
        actual_input_replay=checks,measured_replay_overlap_seconds=overlap,
        replay_batch_index=replay,extra_replays_not_used_as_data=True)
