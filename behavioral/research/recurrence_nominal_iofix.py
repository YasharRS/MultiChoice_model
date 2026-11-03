"""Validate two physical GPUs with unchanged full Wang circuits before adoption.

This probe does not fit, simplify or retrain any model. Each child compiles the
same 20-replica graph, runs once alone and once concurrently, and saves raw
spikes. Only CPU/CUDA parity plus exact replay allows reporting a speedup.
"""
from __future__ import annotations
import json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from decision.standalone_argument_readback import run_verified_argument_transport
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.runner import progress


def wait_file(path,deadline):
    while not Path(path).exists():
        if time.monotonic()>deadline:raise TimeoutError('Dual-GPU coordination deadline')
        time.sleep(.1)


def native_equal(left,right):
    """GPU atomic raster ordering may differ inside one 0.1-ms bin."""
    checks={key:bool(np.array_equal(left[key],right[key])) for key in ('pool_counts','time_ms')}
    for prefix in ('raster','raster_i'):
        def canonical(value):
            a=[np.asarray(value[prefix+'_'+name]) for name in ('indices','times_ms','trial_ids','pool_ids')]
            order=np.lexsort((a[3],a[2],a[0],np.rint(a[1]/.1).astype(np.int64)))
            return [x[order] for x in a]
        checks[prefix]=all(np.array_equal(a,b) for a,b in zip(canonical(left),canonical(right)))
    return dict(passed=all(checks.values()),checks=checks)


def validate_native_geometry(raw,k):
    counts=raw['pool_counts'];times=raw['time_ms']
    if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'ui' or np.any(counts<0)
            or np.any(counts>240) or not np.all(np.any(counts,axis=(1,2))) or times.shape!=(30000,)
            or not np.allclose(times,np.arange(30000)*.1,rtol=0,atol=1e-8)):
        raise ValueError('Full20x2000 native coverage or physical clock differs')


def child(payload):
    root=Path(payload['root']);folder=root/f"gpu{payload['gpu']}";folder.mkdir();k=payload['k'];deadline=payload['deadline']
    # Check the actual CUDA-visible PCI device, not the nvidia-smi inventory.
    code=folder/'device.cu';binary=folder/'device_probe'
    code.write_text('#include <cuda_runtime.h>\n#include <cstdio>\nint main(){int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||n!=1)return 2;char pci[64];if(cudaDeviceGetPCIBusId(pci,64,0)!=cudaSuccess)return 3;printf("%s\\n",pci);return 0;}\n')
    subprocess.run(['nvcc',str(code),'-o',str(binary)],check=True,timeout=90)
    device=subprocess.run([str(binary)],check=True,capture_output=True,text=True,timeout=30).stdout.strip()
    temp=Path('/kaggle/temp')/root.name/f"gpu{payload['gpu']}";temp.mkdir(parents=True)
    with (folder/'gate.log').open('w') as log:
        gate_command=[sys.executable,'-u','-m','decision.recurrence_ablation_validation_iofix','--output',str(temp/'gate'),'--reference',payload['reference'],'--k',str(k)]
        try:
            gate_result=subprocess.run(gate_command,check=False,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(600,deadline-time.monotonic())))
        finally:
            if (temp/'gate').exists():shutil.copytree(temp/'gate',folder/'gate',ignore=shutil.ignore_patterns('cuda_build'))
    if gate_result.returncode:raise RuntimeError('CUDA gate failed; all available gate artifacts preserved')
    if not read(folder/'gate/report.json')['passed']:raise ValueError('Full-size CPU/CUDA gate failed on physical GPU '+device)
    import brian2 as br
    from decision.config import WangConfig
    from decision.recurrence_ablation import RecurrenceCircuit as ExtendedCircuit,build_recurrence_network as build_extended_network
    from decision.inputs import RateSchedule
    from decision.runner import _array_payload
    cfg=WangConfig(k,batch_size=20,duration_ms=3000,stim_on_ms=50,stim_off_ms=1050,seed=1729)
    rates=np.zeros((30000,20,k))
    for slot in range(20):
        rates[500:10500,slot,:]=40*(1-.256/(k-1));rates[500:10500,slot,slot%k]=40*(1+.256)
    schedule=RateSchedule(rates);model=build_extended_network(cfg,backend='cuda_standalone',stimulus_rates_hz=schedule,build_directory=temp/'native')
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]
    model.run();br.device.build(directory=str(temp/'native'),run=False)
    write(folder/'compiled.json',dict(physical_pci=device,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],config=cfg.to_dict()))
    wait_file(root/'gpu0/compiled.json',deadline);wait_file(root/'gpu1/compiled.json',deadline)
    if payload['gpu']==1:wait_file(root/'gpu0/sequential.json',deadline)
    timings={}
    for phase in ('sequential','parallel'):
        if phase=='parallel':wait_file(root/'parallel_start.json',deadline)
        start=time.monotonic();run_verified_argument_transport(br.device,model.run_args(schedule,ExtendedCircuit()),receipt_path=folder/(phase+'_arguments.json'),results_directory=phase,with_output=False);end=time.monotonic()
        raw=_array_payload(model.collect())
        validate_native_geometry(raw,k)
        path=folder/(phase+'.npz');np.savez_compressed(path,**raw)
        timings[phase]=dict(start=start,end=end,native_seconds=end-start,activity_sha256=sha(path),activity_bytes=path.stat().st_size)
        write(folder/(phase+'.json'),timings[phase])
    controls=run_nominal_controls(model,cfg,root,payload['gpu'],payload['job'])
    report=dict(status='complete',k=k,gpu=payload['gpu'],physical_pci=device,config=cfg.to_dict(),timings=timings,
        cpu_cuda_gate_sha256=sha(folder/'gate/report.json'),neural_repeats_per_image=0,human_data_used=False)
    report['nominal_controls']=controls
    write(folder/'report.json',report);return report


def run_stage(job,inputs,output,deadline,validation_dir):
    from decision.runner import gpu_preflight,_stop
    root=Path(output);root.mkdir(parents=True,exist_ok=True);started=time.monotonic();processes=[];streams=[]
    report=dict(schema='full_Wang_true_recurrence_canary_v29',status='starting',job=job,snn_training=False,human_fitting=False,model_parameters_fitted=False,cpu_fallback=False,cases={})
    try:
        hardware=gpu_preflight();report['gpu_preflight']=hardware
        if len(hardware['gpu'].strip().splitlines())<2:raise RuntimeError('Two physical CUDA devices are required; no retry or CPU fallback')
        for k in (job['n_choices'],):
            folder=root/f'K{k}';folder.mkdir();progress(root,'dual_gpu_validation',condition=f'{k}choice full Wang / two physical GPUs')
            processes=[];streams=[]
            for gpu in (0,1):
                environment=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
                payload=folder/f'payload{gpu}.json';write(payload,dict(root=str(folder),gpu=gpu,k=k,deadline=deadline-300,reference=str(validation_dir),job=job))
                log=(folder/f'gpu{gpu}.log').open('w');streams.append(log)
                processes.append(subprocess.Popen([sys.executable,'-u','-m',__name__,'--payload',str(payload)],env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            last=0
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('A full Wang device validation/benchmark child failed')
                if time.monotonic()>deadline-300:raise TimeoutError('Dual-GPU probe work budget; retain all available results')
                if all((folder/f'gpu{gpu}/sequential.json').exists() for gpu in (0,1)) and not (folder/'parallel_start.json').exists():
                    devices=[read(folder/f'gpu{gpu}/compiled.json')['physical_pci'] for gpu in (0,1)]
                    if len(set(devices))!=2:raise ValueError('Both workers selected the same physical GPU')
                    write(folder/'parallel_start.json',dict(start=time.monotonic(),devices=devices))
                    progress(root,'dual_gpu_parallel_timing',condition=f'{k}choice 2x20 full circuits')
                if time.monotonic()-last>20:write(root/'report.json',report);last=time.monotonic()
                time.sleep(.2)
            if any(p.returncode for p in processes):raise RuntimeError('Native timing child failed')
            workers=[read(folder/f'gpu{gpu}/report.json') for gpu in (0,1)];arrays={}
            for gpu in (0,1):
                for phase in ('sequential','parallel'):
                    with np.load(folder/f'gpu{gpu}/{phase}.npz',allow_pickle=False) as a:arrays[gpu,phase]={n:a[n].copy() for n in a.files}
            checks={str(gpu):native_equal(arrays[gpu,'sequential'],arrays[gpu,'parallel']) for gpu in (0,1)}
            checks['across_devices']=native_equal(arrays[0,'sequential'],arrays[1,'sequential'])
            if not all(c['passed'] for c in checks.values()):raise ValueError('Concurrent full Wang execution changed native spikes')
            nominal=old_anchor_and_nominal_checks(job,k,arrays,workers)
            sequential=sum(w['timings']['sequential']['native_seconds'] for w in workers)
            parallel=max(w['timings']['parallel']['end'] for w in workers)-min(w['timings']['parallel']['start'] for w in workers)
            report['cases'][str(k)]=dict(status='verified',checks=checks,workers=workers,sequential_native_seconds=sequential,parallel_native_seconds=parallel,
                measured_native_only_speedup=sequential/parallel,compilation_excluded_from_speedup=True,nominal=nominal)
            for stream in streams:stream.close()
            streams=[];write(root/'report.json',report)
        report['status']='complete'
    except Exception as exc:
        report.update(status='failed',error=type(exc).__name__+': '+str(exc));(root/'failure.txt').write_text(traceback.format_exc())
    finally:
        for process in processes:
            if process.poll() is None:_stop(process)
        for stream in streams:stream.close()
        report['wall_seconds']=time.monotonic()-started;write(root/'report.json',report)
    return report





def nominal_programs(k,gains):
    if k not in (3,4) or gains!=[1.,4.,16.,64.]:raise ValueError('Unregistered nominal program')
    for phase,gain in [('background_control',0.)]+[('rotating_g'+str(int(g)),g) for g in gains]:
        rates=np.zeros((20,k));items=[]
        for slot in range(20):
            target=slot%(k+1)-1
            kind='background' if phase=='background_control' else 'equal' if target<0 else 'preferred'
            item=dict(control=kind,preferred=target,slot=slot,gain=gain)
            if kind!='background':rates[slot]=40.*gain
            if kind=='preferred':
                rates[slot]=40.*gain*(1.-.256/(k-1));rates[slot,target]=40.*gain*(1.+.256)
            items.append(item)
        if not np.isfinite(rates).all() or np.any(rates<0) or np.max(rates)*.1/1000>1:
            raise ValueError('Poisson Hz domain exceeded; no clipping')
        yield phase,gain,rates,items


def run_nominal_controls(model,cfg,root,gpu,job):
    from decision.inputs import RateSchedule
    from decision.recurrence_ablation import RecurrenceCircuit
    from decision.runner import _array_payload
    from decision.readout import causal_rates
    from behavioral.research.case_locked_readout import apply_policy
    from behavioral.research.control_eligibility import preferred_response
    parameters=RecurrenceCircuit.from_dict(job['recurrence_points'][gpu])
    if [p['recurrence_disabled'] for p in job['recurrence_points']]!=[False,True]:
        raise ValueError('One complete on and one complete off arm required')
    gains=job['nominal_gains']
    if gains!=[1.,4.,16.,64.]:raise ValueError('Prospective label-free nominal drive range changed')
    folder=root/f'gpu{gpu}'/'nominal';folder.mkdir();saved=[];k=cfg.n_choices
    for phase,gain,rates,items in nominal_programs(k,gains):
        tape=np.zeros((30000,20,k));tape[500:10500]=rates
        path=folder/phase;path.mkdir()
        write(root/f'gpu{gpu}'/'nominal_progress.json',dict(phase=phase,gain=gain,parameters=parameters.to_dict()))
        start=time.monotonic();br=__import__('brian2')
        run_verified_argument_transport(br.device,model.run_args(RateSchedule(tape),parameters),receipt_path=path/'arguments.json',results_directory='nominal_current',with_output=False)
        end=time.monotonic();raw=_array_payload(model.collect());counts=raw['pool_counts'];clock=raw['time_ms']
        if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
                or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
            raise ValueError('Full neuronal clock/geometry required; silence is a valid result')
        decoded=apply_policy(causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.),clock,
            job['decision_readout'],window_ms=1000.)
        np.savez_compressed(path/'activity.npz',**raw,stimulus_rates_hz=rates)
        np.savez_compressed(path/'readout.npz',**decoded)
        value=dict(phase=phase,gain=gain,parameters=parameters.to_dict(),items=items,actual_neurons_per_replica=2000,
            replicas=20,native_seed=1729,config=cfg.to_dict(),decision_readout=job['decision_readout'],
            native_start=start,native_end=end,native_seconds=end-start,new_image_paths=0,
            native_control_paths=20,activity_sha256=sha(path/'activity.npz'),readout_sha256=sha(path/'readout.npz'))
        if phase=='background_control':value['background_crossings']=int(np.count_nonzero(~decoded['timeout']))
        else:value['preferred_response']=preferred_response(items,decoded['choice'],k)
        write(path/'batch.json',value);saved.append(value)
    return saved


def old_anchor_and_nominal_checks(job,k,arrays,workers):
    spec=job['nominal_anchor'];code_root=Path(__file__).resolve().parents[2]
    path=(code_root/spec['relative_path']).resolve()
    if not path.is_relative_to(code_root) or sha(path)!=spec['sha256']:
        raise ValueError('Bound original full20-replica nominal anchor changed')
    with np.load(path,allow_pickle=False) as a:reference={n:a[n] for n in a.files}
    original=native_equal(reference,arrays[0,'sequential'])
    if not original['passed']:raise ValueError('Switch-on changed original full2000-neuron activity')
    start=max(w['timings']['parallel']['start'] for w in workers)
    end=min(w['timings']['parallel']['end'] for w in workers)
    if end<=start:raise ValueError('Distinct physical devices did not overlap')
    summaries=[]
    for worker in workers:
        rows=worker['nominal_controls'];gpu=worker['gpu']
        if len(rows)!=5 or {v['phase'] for v in rows}!={'background_control','rotating_g1','rotating_g4','rotating_g16','rotating_g64'}:
            raise ValueError('Every prospective drive/control case required')
        if any(v['parameters']!=job['recurrence_points'][gpu] for v in rows):
            raise ValueError('On/off parameters changed')
        bg=next(v for v in rows if v['phase']=='background_control')
        summaries.append(dict(parameters=bg['parameters'],background_crossings=bg['background_crossings'],
            preferred_controls=[dict(gain=v['gain'],response=v['preferred_response'])
                for v in rows if v['phase']!='background_control']))
    return dict(original_default_replay=original,original_anchor=spec,physical_overlap_seconds=end-start,
        nominal_cases=summaries,new_native_control_paths=200,new_native_image_paths=0,
        failed_untuned_control_is_not_recurrent_necessity=True,human_fit_accepted=False,goal_complete=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--payload',type=Path,required=True);a=p.parse_args();child(read(a.payload))
