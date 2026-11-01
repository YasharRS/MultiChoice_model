# R1 paired-learning adapter; parent behavioral/research/case_parallel_gpu.py SHA256 64686692efdd4377e3b6c2197165c230c8e9eab1d30942ec20f93844d0cce1b0.
"""Two physical GPUs for a paired-learning full-Wang R1 screen.

The parent compiler, parameter replacement, clock, replica assignment and
serial/concurrent actual-input checks are retained. This separate backend
accepts registered varying circuit/input settings and saves all raw thresholds;
no fixed behavioral readout or calibrated human observation is assumed.
A real two-device replay and CPU/CUDA gate must pass before canonical batches.
"""
from __future__ import annotations
from dataclasses import asdict
import json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.gpu import validate_plan
from behavioral.research.connector_gpu import batch_input
from behavioral.research.dual_gpu import native_equal,wait_file
from bridge.evidence_capsule import EvidenceCapsule
from bridge.runner import progress
from decision.config import WangConfig

BACKEND='two_gpu_paired_learning_R1_v1'


def dispatch(plan):
    validate_plan(plan)
    if plan['stage']!='robust_connector_search' or not 1<=len(plan['candidates'])<=3:
        raise ValueError('Only an explicit paired-learning R1 connector screen is covered')
    known={c['id']:c for c in plan['candidates']}
    if len(known)!=len(plan['candidates']):raise ValueError('Distinct physical candidates required')
    for batch in plan['batches']:
        setting=batch['setting'];candidate=known.get(setting['id'])
        if candidate is None or any(setting[key]!=candidate[key] for key in ('evidence_case','gain','contrast','window_ms','circuit')):
            raise ValueError('Canonical candidate/input/circuit assignment changed')
    indices=[b['index'] for b in plan['batches']]
    if indices!=list(range(len(indices))):raise ValueError('Contiguous original batch indices required')
    replay=next((b['index'] for b in plan['batches'] if any(i is not None and 'control' not in i for i in b['items'])),None)
    if replay is None:raise ValueError('An actual image-input replay is required')
    return dict(batches_by_gpu={str(g):indices[g::2] for g in (0,1)},replay_batch_index=replay,
        replay_owner=replay%2,native_plan_sha256=plan['plan_sha256'])


def worker_environment(gpu,build_root):
    if type(gpu) is not int or gpu not in (0,1):raise ValueError('Exactly physical-device selectors0 and1 required')
    return dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),WANG_BUILD_ROOT=str(build_root),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')


def validate_counts(raw,k):
    counts=raw['pool_counts'];times=raw['time_ms']
    if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts<0) or np.any(counts>240)
            or times.shape!=(30000,) or not np.allclose(times,np.arange(30000)*.1,atol=1e-8,rtol=0)):
        raise ValueError('Full native geometry/clock differs')
    # Zero activity is valid evidence of silence, never replaced with spikes.


def save_batch(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job):
    from decision.runner import _array_payload
    from decision.readout import causal_rates,threshold_readout
    if (cfg.n_choices not in (3,4) or cfg.batch_size!=20 or cfg.n_e!=1600 or cfg.n_i!=400
            or cfg.pool_size!=240 or cfg.dt_ms!=.1 or cfg.duration_ms!=3000 or cfg.stim_on_ms!=50):
        raise ValueError('Exact full20x2000 native clock and physical onset required')
    if valid!=[slot for slot,item in enumerate(batch['items']) if item is not None] or len(batch['items'])!=20:
        raise ValueError('Canonical native slots or padding changed')
    if parameters.to_dict()!=batch['setting']['circuit'] or 50+batch['setting']['window_ms']>cfg.stim_off_ms:
        raise ValueError('Locked circuit metadata or actual sensory envelope changed')
    if (np.asarray(e).shape!=(20,30,cfg.n_choices) or not np.isfinite(e).all() or np.any(e<0)
            or not np.isfinite(gain) or gain<=0):
        raise ValueError('Aligned nonnegative sensory input and positive gain required')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);validate_counts(raw,cfg.n_choices)
    rates=causal_rates(raw['pool_counts'],dt_ms=.1,pool_size=240,window_ms=50);t=raw['time_ms']
    np.savez_compressed(folder/'activity.npz',**_array_payload(raw),input_evidence=e,gain_hz=gain)
    fields={f'h{h:g}_{key}':v for h in THRESHOLDS for key,v in threshold_readout(rates,t,threshold_hz=h,stimulus_on_ms=50).items()}
    np.savez_compressed(folder/'readout.npz',**fields)
    setting=batch['setting'];name=setting['evidence_case']
    metadata=dict(batch,valid_slots=valid,padded_slots=[s for s in range(20) if s not in valid],native_seed=cfg.seed,
        circuit_parameters=parameters.to_dict(),input_window_ms=[50,50+setting['window_ms']],model_sha256=capsule.cases[name]['mapping_sha256'],
        evidence_case=name,evidence_capsule_sha256=job['evidence_capsule']['manifest_sha256'],
        bin_boundaries_ms=(np.rint(np.linspace(50,50+setting['window_ms'],31)/.1)*.1).tolist(),raster_slot=0,
        readout_thresholds_hz=list(THRESHOLDS),readout_scope='posthoc_internal_CV_grid_not_a_locked_policy',
        artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.iterdir() if p.is_file()})
    write(folder/'batch.json',metadata);return metadata


def merge_worker_results(plan,workers,complete=False):
    allocation=dispatch(plan);seen=set();records=[]
    if len(workers)!=2:raise ValueError('Both device result records are required')
    for gpu,worker in enumerate(workers):
        if worker['gpu']!=gpu or worker['assigned_batches']!=allocation['batches_by_gpu'][str(gpu)]:
            raise ValueError('Device allocation changed')
        for row in worker.get('batches',[]):
            index=row['index']
            if index in seen or index not in worker['assigned_batches']:raise ValueError('Native batch duplicated or attributed to another device')
            batch=plan['batches'][index];n=sum(i is not None for i in batch['items'])
            if row['n']!=n or row['candidate']!=batch['setting']['id'] or row['phase']!=batch['phase']:
                raise ValueError('Canonical image/label/padding batch changed')
            seen.add(index);records.append(dict(row,gpu=gpu))
    if complete and (seen!=set(range(len(plan['batches']))) or any(w['status']!='complete' for w in workers)):
        raise ValueError('All canonical batches must finish before declaring completion')
    return sorted(records,key=lambda r:r['index'])


def physical_device(folder):
    code=folder/'device.cu';binary=folder/'device_probe'
    code.write_text('#include <cuda_runtime.h>\n#include <cstdio>\nint main(){int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||n!=1)return 2;char pci[64];if(cudaDeviceGetPCIBusId(pci,64,0)!=cudaSuccess)return 3;printf("%s\\n",pci);return 0;}\n')
    subprocess.run(['nvcc',str(code),'-o',str(binary)],check=True,timeout=90)
    return subprocess.run([str(binary)],capture_output=True,text=True,check=True,timeout=30).stdout.strip()


def child(payload):
    gpu=payload['gpu'];root=Path(payload['root']);folder=root/'parallel_workers'/f'gpu{gpu}'
    folder.mkdir(parents=True,exist_ok=False);deadline=payload['work_deadline'];job=payload['job'];plan=job['native_plan'];allocation=dispatch(plan)
    cfg=WangConfig(**payload['config']);source=Path(payload['source'])
    capsule=EvidenceCapsule(source,job['evidence_capsule']['manifest_sha256'],job['tasks'][0],job['expected_checkpoint_sha256'][job['tasks'][0]])
    temp=Path(os.environ['WANG_BUILD_ROOT']);temp.mkdir(parents=True,exist_ok=False)
    result=dict(status='starting',gpu=gpu,assigned_batches=allocation['batches_by_gpu'][str(gpu)],batches=[],config=cfg.to_dict())
    def stage(phase,**fields):write(folder/'progress.json',dict(phase=phase,**fields))
    try:
        pci=physical_device(folder);result['physical_pci']=pci;stage('gpu_validation')
        with (folder/'gate.log').open('w') as stream:
            subprocess.run([sys.executable,'-u','-m','decision.extended_validation','--output',str(temp/'gate'),
                '--reference',payload['validation_dir'],'--k',str(cfg.n_choices)],stdout=stream,stderr=subprocess.STDOUT,
                check=True,timeout=max(1,min(600,deadline-time.monotonic())))
        gate_folder=root/'gpu_validation' if gpu==0 else folder/'gpu_validation'
        shutil.copytree(temp/'gate',gate_folder,ignore=shutil.ignore_patterns('cuda_build'))
        gate=read(gate_folder/'report.json')
        if not gate['passed']:raise ValueError('Physical-device CPU/CUDA parity failed')
        result['gate_path']=gate_folder.relative_to(root).as_posix();result['gate_sha256']=sha(gate_folder/'report.json')
        stage('compiling')
        import brian2 as br
        from decision.extended import build_extended_network
        from decision.inputs import RateSchedule
        model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=temp/'native')
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]
        model.run();br.device.build(directory=str(temp/'native'),run=False)
        write(folder/'compiled.json',dict(physical_pci=pci,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],config=cfg.to_dict(),gate_path=result['gate_path'],gate_sha256=result['gate_sha256']))
        for device in (0,1):wait_file(root/'parallel_workers'/f'gpu{device}'/'compiled.json',deadline)
        def evaluate(index,destination):
            if deadline-time.monotonic()<60:raise TimeoutError('Insufficient budget for a whole native batch')
            start=time.monotonic();batch=plan['batches'][index]
            e,gain,valid,parameters,schedule=batch_input(capsule,batch,cfg)
            native_start=time.monotonic()
            br.device.run(run_args=model.run_args(RateSchedule(schedule),parameters),results_directory='current_results',with_output=False)
            native_end=time.monotonic()
            raw=model.collect();save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job)
            for name in br.device.run_args_arrays:
                path=(temp/'native/static_arrays'/name).resolve()
                if path.parent==(temp/'native/static_arrays').resolve() and path.name.startswith('init_') and path.is_file():path.unlink()
            return dict(index=index,candidate=batch['setting']['id'],phase=batch['phase'],n=len(valid),wall_seconds=time.monotonic()-start,
                native_start=native_start,native_end=native_end,native_seconds=native_end-native_start)
        replay=allocation['replay_batch_index'];stage('actual_input_replay')
        if gpu==0:
            serial=evaluate(replay,folder/'replay_serial');write(folder/'replay_serial.json',serial)
        wait_file(root/'parallel_workers/gpu0/replay_serial.json',deadline)
        wait_file(root/'parallel_replay_start.json',deadline)
        parallel=evaluate(replay,folder/'replay_parallel');write(folder/'replay_parallel.json',parallel)
        wait_file(root/'parallel_replay_approved.json',deadline)
        times=[]
        for index in result['assigned_batches']:
            if deadline-time.monotonic()<(max(times)*1.2 if times else 60):raise TimeoutError('No budget for another complete native batch')
            stage('native_batches',batch=index,batches_done=len(result['batches']))
            target=root/'batches'/f'batch_{index:04d}'
            if index==replay:
                shutil.copytree(folder/'replay_parallel',target);record=dict(parallel,replay_reused=True)
            else:record=evaluate(index,target)
            result['batches'].append(record);times.append(record['wall_seconds']);write(folder/'result.json',result)
        result['status']='complete'
    except Exception as exc:
        result.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc))
        (folder/'failure.txt').write_text(traceback.format_exc())
    finally:write(folder/'result.json',result)
    return result


def run_stage(job,inputs,output,deadline,validation_dir):
    from decision.runner import gpu_preflight,_stop
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError(root)
    plan=job['native_plan'];allocation=dispatch(plan)
    if type(job.get('native_seed')) is not int or job['native_seed']!=1729:
        raise ValueError('Registered paired R1 neural seed1729 required')
    if job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not True or job['circuit_variant']!='extended_runtime_v2':
        raise ValueError('Explicit paired-learning full-Wang R1 parallel backend required')
    if (job.get('snn_case') not in ('sg','class_stdp') or job.get('paired_learning_comparison') is not True
            or job.get('readout_kind')!='all_registered_thresholds'):
        raise ValueError('Distinct paired-learning SNN identity and full posthoc threshold-grid scope required')
    cfg=WangConfig(job['n_choices'],batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=job['stimulus_envelope_ms'])
    report=dict(schema='intrinsic_wang_gpu_report_v1',status='starting',job=job,config=cfg.to_dict(),snn_training=False,
        recurrent_fitting=True,human_fitting=False,human_data_uploaded=False,cpu_fallback=False,optimized_circuit_parameters=['w_plus','inhibition_scale'],
        circuit_variant='extended_runtime_v2',sensory_kind='prepared_evidence_capsule',native_execution=BACKEND,
        screen_scope='paired_learning_R1_internal_source_subset',diagnostic_readout_only=True)
    result=dict(schema='human_pilot_native_result_v1',status='starting',stage=plan['stage'],batches=[],planned_batches=len(plan['batches']),
        native_plan_sha256=plan['plan_sha256'],evidence_capsule_sha256=job['evidence_capsule']['manifest_sha256'],human_rows_used=False,
        full_neurons_per_replica=2000,snn_training=False,sensory_kind='prepared_evidence_capsule')
    processes=[];streams=[];started=time.monotonic();work_deadline=deadline-300;last=0
    write(root/'native_plan.json',plan);write(root/'result.json',result);write(root/'parallel_dispatch.json',allocation)
    try:
        report['gpu_preflight']=gpu_preflight()
        if len(report['gpu_preflight']['gpu'].strip().splitlines())<2:raise ValueError('Two physical GPUs required; no serial or CPU fallback')
        code_root=Path(__file__).resolve().parents[2];source=(code_root/job['evidence_capsule']['relative_directory']).resolve()
        if not source.is_relative_to(code_root):raise ValueError('Immutable sensory source escaped its bundle')
        capsule=EvidenceCapsule(source,job['evidence_capsule']['manifest_sha256'],job['tasks'][0],job['expected_checkpoint_sha256'][job['tasks'][0]])
        report['evidence_capsule_sha256']=job['evidence_capsule']['manifest_sha256']
        for batch in plan['batches']:batch_input(capsule,batch,cfg)
        for gpu in (0,1):
            payload=dict(job=job,config=asdict(cfg),gpu=gpu,root=str(root),source=str(source),validation_dir=str(validation_dir),work_deadline=work_deadline)
            path=root/f'parallel_payload{gpu}.json';write(path,payload);log=(root/f'parallel_gpu{gpu}.log').open('w');streams.append(log)
            environment=worker_environment(gpu,Path('/kaggle/temp')/(job['job']+'-'+str(os.getpid()))/f'gpu{gpu}')
            processes.append(subprocess.Popen([sys.executable,'-u','-m',__name__,'--payload',str(path)],env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        while any(p.poll() is None for p in processes):
            now=time.monotonic()
            if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('A physical-device worker failed; retain all outputs')
            if now>=work_deadline:raise TimeoutError('Parallel native work budget exhausted')
            folders=[root/'parallel_workers'/f'gpu{g}' for g in (0,1)]
            if all((f/'compiled.json').exists() for f in folders):
                compiled=[read(f/'compiled.json') for f in folders]
                if len({r['physical_pci'] for r in compiled})!=2:raise ValueError('The two workers selected one physical device')
                if (folders[0]/'replay_serial.json').exists() and not (root/'parallel_replay_start.json').exists():
                    write(root/'parallel_replay_start.json',dict(actual_input_batch=allocation['replay_batch_index'],physical_devices=[r['physical_pci'] for r in compiled]))
                if all((f/'replay_parallel.json').exists() for f in folders) and not (root/'parallel_replay_approved.json').exists():
                    def arrays(path):
                        with np.load(path/'activity.npz',allow_pickle=False) as a:return {n:a[n].copy() for n in a.files}
                    serial=arrays(folders[0]/'replay_serial');checks={}
                    for gpu,folder in enumerate(folders):
                        actual=arrays(folder/'replay_parallel');validate_counts(actual,cfg.n_choices)
                        if not np.array_equal(serial['input_evidence'],actual['input_evidence']) or not np.array_equal(serial['gain_hz'],actual['gain_hz']):raise ValueError('Actual image schedules changed across devices')
                        checks[str(gpu)]=native_equal(serial,actual)
                    if not all(v['passed'] for v in checks.values()):raise ValueError('Real-image native spikes changed under concurrent execution')
                    replay_times=[read(f/'replay_parallel.json')['wall_seconds'] for f in folders]
                    intervals=[read(f/'replay_parallel.json') for f in folders]
                    if max(r['native_start'] for r in intervals)>=min(r['native_end'] for r in intervals):
                        raise ValueError('The two physical devices did not execute the replay concurrently')
                    remaining=max(len(allocation['batches_by_gpu'][str(g)])-(allocation['replay_owner']==g) for g in (0,1))
                    forecast=remaining*max(replay_times)*1.15
                    if forecast>work_deadline-now:raise TimeoutError('Measured first-batch forecast cannot complete the canonical plan within budget')
                    write(root/'parallel_replay_approved.json',dict(status='verified',checks=checks,actual_input_batch=allocation['replay_batch_index'],
                        replay_paths_not_counted_as_extra_repetitions=True,forecast_remaining_seconds=forecast,physical_devices=[r['physical_pci'] for r in compiled]))
            workers=[]
            for gpu,folder in enumerate(folders):
                path=folder/'result.json'
                workers.append(read(path) if path.exists() else dict(gpu=gpu,assigned_batches=allocation['batches_by_gpu'][str(gpu)],batches=[],status='starting'))
            if any(w['status'] in ('failed','partial') for w in workers):raise RuntimeError('A worker stopped before full canonical coverage')
            completed=merge_worker_results(plan,workers)
            if completed!=result['batches']:
                result['batches']=completed;write(root/'result.json',result)
            if now-last>=10:
                phase='paired_learning_R1_screen' if (root/'parallel_replay_approved.json').exists() else 'parallel_gpu_validation_and_compile'
                progress(root,phase,condition=f'two physical GPUs / {len(result["batches"])}/{len(plan["batches"])} canonical batches',
                    batches_done=len(result['batches']),batches_total=len(plan['batches']),remaining_work_seconds=max(0,work_deadline-now));last=now
            time.sleep(.25)
        if any(p.returncode for p in processes):raise RuntimeError('A parallel worker exited unsuccessfully')
        workers=[read(root/'parallel_workers'/f'gpu{g}'/'result.json') for g in (0,1)]
        result.update(status='complete',batches=merge_worker_results(plan,workers,complete=True))
        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')
        write(root/'parallel_execution.json',dict(schema=BACKEND,status='complete',dispatch=allocation,workers=workers,
            replay_proof_sha256=sha(root/'parallel_replay_approved.json'),actual_extra_replay_paths_used_as_data=0))
        report.update(status='complete',worker_exit_code=0,result=result)
    except Exception as exc:
        report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc));result.update(status=report['status'],error=report['error'])
        (root/'failure.txt').write_text(traceback.format_exc())
    finally:
        for process in processes:
            if process.poll() is None:_stop(process)
        for stream in streams:stream.close()
        write(root/'result.json',result);report.setdefault('result',result);report['wall_seconds']=time.monotonic()-started
        report['artifacts']={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in root.rglob('*') if p.is_file() and p.name!='report.json'}
        write(root/'report.json',report)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--payload',type=Path,required=True);args=parser.parse_args()
    value=child(read(args.payload));raise SystemExit(0 if value['status']=='complete' else 2)
