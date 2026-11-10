"""Full2000-neuron area-matched NMDA test on frozen current image evidence.
The declared circuit/input interfaces differ; stepping, precision,
raw-image anchor, physical isolation and saving logic are retained.
"""
from __future__ import annotations
from dataclasses import asdict
import json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,write,sha,THRESHOLDS
from behavioral.pilot.gpu import validate_plan
from behavioral.research.recurrence_interaction_input import batch_input,metadata_capsule,verify_fixed_parent
from behavioral.research.recurrence_interaction_plan import PARENT_PHASE
from behavioral.research.dual_gpu import native_equal,wait_file
from behavioral.research.recurrence_interaction_plan import dispatch,native_seed_for_job,STAGE,DATA_PHASE
from behavioral.research.recurrence_interaction_plan import load_capsule as EvidenceCapsule
from bridge.runner import progress
from decision.config import WangConfig

BACKEND='two_gpu_goal37_recurrence_interaction_v1'


def worker_environment(gpu,build_root):
    if type(gpu) is not int or gpu not in (0,1):raise ValueError('Exactly physical-device selectors0 and1 required')
    return dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),WANG_BUILD_ROOT=str(build_root),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONPATH=str(Path(__file__).resolve().parents[2]))


def validate_counts(raw,k):
    counts=raw['pool_counts'];times=raw['time_ms']
    if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts<0) or np.any(counts>240)
            or times.shape!=(30000,) or not np.allclose(times,np.arange(30000)*.1,atol=1e-8,rtol=0)):
        raise ValueError('Full native geometry/clock differs')
    # Zero activity is valid evidence of silence, never replaced with spikes.


def save_batch(folder,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit):
    from behavioral.research.case_parallel_gpu import save_batch as preserved_save
    expected,eg,ev,ep,_,ea=batch_input(capsule,batch,cfg)
    if (not np.array_equal(expected,e) or eg!=gain or ev!=valid or ep!=parameters or ea!=audit):
        raise ValueError('Replayed sensory evidence/audit/physical parameters differ')
    metadata=preserved_save(folder,batch,raw,e,gain,valid,parameters,metadata_capsule(capsule,batch),cfg,job)
    path=Path(folder)/'human_bridge.json';write(path,audit)
    metadata.update(human_bridge_sha256=sha(path),human_bridge_spec=audit['spec'])
    metadata['artifacts'][path.name]=dict(bytes=path.stat().st_size,sha256=sha(path))
    if batch['phase']==PARENT_PHASE:
        proof=verify_fixed_parent(raw,e,gain,job)
        parent_path=Path(folder)/'fixed_parent_verification.json';write(parent_path,proof)
        metadata['artifacts'][parent_path.name]=dict(bytes=parent_path.stat().st_size,sha256=sha(parent_path))
    write(Path(folder)/'batch.json',metadata);return metadata


def verify_old_anchor(raw,job):
    code_root=Path(__file__).resolve().parents[2]
    spec=job['baseline_anchor'];path=(code_root/spec['relative_path']).resolve()
    if not path.is_relative_to(code_root) or sha(path)!=spec['sha256']:
        raise ValueError('Bound old actual-input anchor changed')
    with np.load(path,allow_pickle=False) as archive:reference={n:archive[n] for n in archive.files}
    check=native_equal(reference,raw)
    if (not check['passed'] or not np.array_equal(reference['input_evidence'],raw['input_evidence'])
            or not np.array_equal(reference['gain_hz'],raw['gain_hz'])):
        raise ValueError('Unchanged input no longer reproduces old full Wang native spikes')
    return dict(status='verified',anchor_sha256=spec['sha256'],checks=check,
        source_ref=spec['ref'],source_version=spec['version'],source_batch=spec['batch'],
        technical_anchor_not_a_scored_new_trial=True)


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
    infeasible=any(w.get('scientific_nominal_ineligible',False) for w in workers)
    expected=set(range(6 if infeasible else len(plan['batches'])))
    if complete and (seen!=expected or any(w['status']!='complete' for w in workers) or len({w.get('scientific_nominal_ineligible',False) for w in workers})!=1):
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
        gate_folder=root/'gpu_validation' if gpu==0 else folder/'gpu_validation'
        with (folder/'gate.log').open('w') as stream:
            try:
                gate_result=subprocess.run([sys.executable,'-u','-m','decision.protected_kinetic_validation','--output',str(temp/'gate'),
                    '--reference',payload['validation_dir'],'--k',str(cfg.n_choices)],stdout=stream,stderr=subprocess.STDOUT,
                    check=False,timeout=max(1,min(1200,deadline-time.monotonic())))
            finally:
                if (temp/'gate').exists():shutil.copytree(temp/'gate',gate_folder,ignore=shutil.ignore_patterns('cuda_build'))
        if gate_result.returncode:raise RuntimeError('Physical gate failed; all available gate artifacts preserved')
        gate=read(gate_folder/'report.json')
        if not gate['passed']:raise ValueError('Physical-device CPU/CUDA parity failed')
        result['gate_path']=gate_folder.relative_to(root).as_posix();result['gate_sha256']=sha(gate_folder/'report.json')
        stage('compiling')
        import brian2 as br
        from decision.synaptic_precision import build_synaptic_network as build_extended_network
        from decision.standalone_argument_readback import run_verified_argument_transport
        from decision.inputs import RateSchedule
        from decision.cuda_toolchain import configure_brian2cuda, build_with_verified_standard
        compiler_setup=configure_brian2cuda(br)
        model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=RateSchedule(np.zeros((30000,20,cfg.n_choices))),build_directory=temp/'native')
        model.run();compile_check=build_with_verified_standard(br.device,temp/'native',run=False)
        write(folder/'compiled.json',dict(physical_pci=pci,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],config=cfg.to_dict(),gate_path=result['gate_path'],gate_sha256=result['gate_sha256'],compiler_setup=compiler_setup,compile_check=compile_check))
        for device in (0,1):wait_file(root/'parallel_workers'/f'gpu{device}'/'compiled.json',deadline)
        def evaluate(index,destination):
            if deadline-time.monotonic()<60:raise TimeoutError('Insufficient budget for a whole native batch')
            start=time.monotonic();batch=plan['batches'][index]
            e,gain,valid,parameters,schedule,audit=batch_input(capsule,batch,cfg)
            native_start=time.monotonic()
            receipt=root/'argument_receipts'/(destination.relative_to(root).as_posix().replace('/','__')+'.json')
            run_verified_argument_transport(br.device,model.run_args(RateSchedule(schedule),parameters),receipt_path=receipt,results_directory='current_results',with_output=False)
            native_end=time.monotonic()
            raw=model.collect();metadata=save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)
            metadata['runtime_argument_receipt']=dict(relative_path=receipt.relative_to(root).as_posix(),sha256=sha(receipt))
            write(destination/'batch.json',metadata)
            for name in br.device.run_args_arrays:
                path=(temp/'native/static_arrays'/name).resolve()
                if path.parent==(temp/'native/static_arrays').resolve() and path.name.startswith('init_') and path.is_file():path.unlink()
            return dict(index=index,candidate=batch['setting']['id'],phase=batch['phase'],n=len(valid),wall_seconds=time.monotonic()-start,
                native_start=native_start,native_end=native_end,native_seconds=native_end-native_start)
        replay=allocation['replay_batch_index'];stage('actual_input_replay')
        if gpu==0:
            serial=evaluate(replay,folder/'replay_serial')
            with np.load(folder/'replay_serial/activity.npz',allow_pickle=False) as archive:
                proof=verify_old_anchor({n:archive[n] for n in archive.files},job)
            write(folder/'baseline_anchor_verification.json',proof);write(folder/'replay_serial.json',serial)
        wait_file(root/'parallel_workers/gpu0/replay_serial.json',deadline)
        wait_file(root/'parallel_replay_start.json',deadline)
        parallel=evaluate(replay,folder/'replay_parallel');write(folder/'replay_parallel.json',parallel)
        wait_file(root/'parallel_replay_approved.json',deadline)
        parent_index=allocation['parent_anchor_batch_index']
        parent_record=evaluate(parent_index,folder/'replay_parent')
        write(folder/'replay_parent.json',parent_record)
        # Every device proves the protected current head AND kinetics. These
        # technical paths never become extra observations or repetitions.
        for device in (0,1):wait_file(root/'parallel_workers'/f'gpu{device}'/'replay_parent.json',deadline)
        nominal_index=4+gpu
        nominal=evaluate(nominal_index,folder/'nominal_control')
        with np.load(folder/'nominal_control/selected_readout.npz',allow_pickle=False) as a:
            selected={n:a[n].copy() for n in a.files}
        from behavioral.research.control_eligibility import preferred_response
        if gpu==0:
            nominal_gate=dict(background_crossings=int(np.count_nonzero(~selected['timeout'])))
        else:
            nominal_gate=dict(preferred=preferred_response(plan['batches'][nominal_index]['items'],selected['choice'],cfg.n_choices))
        write(folder/'nominal_gate.json',dict(gpu=gpu,parameter_key=plan['point']['parameter_key'],**nominal_gate))
        # Publish BEFORE rendezvous, including scientific failures. A failed
        # nominal must not strand the other worker or trigger technical retry.
        gates=[wait_file(root/'parallel_workers'/f'gpu{device}'/'nominal_gate.json',deadline) for device in (0,1)]
        gates=[read(root/'parallel_workers'/f'gpu{device}'/'nominal_gate.json') for device in (0,1)]
        if any(g['parameter_key']!=plan['point']['parameter_key'] for g in gates):raise ValueError('Nominal point changed across workers')
        eligible=gates[0]['background_crossings']<=1 and gates[1]['preferred']['eligible']
        result['scientific_nominal_ineligible']=not eligible
        result['nominal_controls']=dict(background_crossings=gates[0]['background_crossings'],preferred=gates[1]['preferred'])
        write(folder/'result.json',result)
        times=[]
        for index in result['assigned_batches']:
            if not eligible and index>=6:continue
            if deadline-time.monotonic()<(max(times)*1.2 if times else 60):raise TimeoutError('No budget for another complete native batch')
            stage('native_batches',batch=index,batches_done=len(result['batches']))
            target=root/'batches'/f'batch_{index:04d}'
            if index==replay:
                shutil.copytree(folder/'replay_parallel',target);record=dict(parallel,replay_reused=True)
            elif index==parent_index:
                shutil.copytree(folder/'replay_parent',target);record=dict(parent_record,technical_parent_reused=True)
            elif index==nominal_index:
                shutil.copytree(folder/'nominal_control',target);record=dict(nominal,nominal_precheck_reused=True)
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
    varied_inputs=job.get('varied_sensory_parameters',[])
    changes_connector=False
    if job.get('native_execution')!=BACKEND or job.get('recurrent_fitting') is not True or job.get('coupling_fitting') is not changes_connector or job['circuit_variant']!='three_coordinate_recurrence_interaction_v37':
        raise ValueError('Explicit locked full-Wang parallel backend required')
    from behavioral.research.case_locked_readout import validate_policy
    validate_policy(job['decision_readout'])
    cfg=WangConfig(job['n_choices'],batch_size=20,seed=native_seed_for_job(job),stim_on_ms=50,stim_off_ms=job['stimulus_envelope_ms'])
    report=dict(schema='intrinsic_wang_gpu_report_v1',status='starting',job=job,config=cfg.to_dict(),snn_training=False,
        recurrent_fitting=True,coupling_fitting=False,human_fitting=False,human_data_uploaded=False,cpu_fallback=False,optimized_circuit_parameters=job['changed_parameters'],
        circuit_variant='three_coordinate_recurrence_interaction_v37',sensory_kind='prepared_evidence_capsule',native_execution=BACKEND,
        reference_circuit_parameters=plan['batches'][0]['setting']['circuit'],varied_sensory_parameters=varied_inputs,repeated_scope=plan['coverage'].get('scope','full_clean_noisy_evaluation'))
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
                phase=DATA_PHASE if (root/'parallel_replay_approved.json').exists() else 'parallel_gpu_validation_and_compile'
                progress(root,phase,condition=f'two physical GPUs / {len(result["batches"])}/{len(plan["batches"])} canonical batches',
                    batches_done=len(result['batches']),batches_total=len(plan['batches']),remaining_work_seconds=max(0,work_deadline-now));last=now
            time.sleep(.25)
        if any(p.returncode for p in processes):raise RuntimeError('A parallel worker exited unsuccessfully')
        workers=[read(root/'parallel_workers'/f'gpu{g}'/'result.json') for g in (0,1)]
        result.update(status='complete',batches=merge_worker_results(plan,workers,complete=True))
        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')
        result['scientific_nominal_ineligible']=workers[0]['scientific_nominal_ineligible']
        result['scientific_status']='native_control_infeasible' if result['scientific_nominal_ineligible'] else 'native_paths_complete'
        result['actual_native_image_paths']=sum(b['n'] for b in result['batches'] if b['phase']==DATA_PHASE)
        report['scientific_status']=result['scientific_status']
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
