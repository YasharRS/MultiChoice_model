"""Independent full-size CPU/CUDA and per-replica parameter-replacement gates."""
from __future__ import annotations
from dataclasses import asdict,replace
from pathlib import Path
import gc,json,time
import numpy as np
from .config import WangConfig
from .inputs import RateSchedule
from .model import build_network
from .extended import ExtendedCircuit as CircuitParameters,build_extended_network as build_tunable_network,parameter_vectors_extended as parameter_vectors
from .validation import (_snapshot,_trial_snapshot,compare_snapshots,deterministic_replay,
                         _batch_inputs,_canonical_stream,_hash,_json,_claim_output)

CASES={'default':[CircuitParameters(),CircuitParameters()],
       'mixed_ab':[CircuitParameters(1.45,.8,75.,.9,.5,30.),CircuitParameters(1.85,1.2,150.,1.1,1.2,12.)],
       'mixed_ba':[CircuitParameters(1.85,1.2,150.,1.1,1.2,12.),CircuitParameters(1.45,.8,75.,.9,.5,30.)],
       'excitation_only':[CircuitParameters(selective_recurrence_scale=.5),CircuitParameters(selective_recurrence_scale=1.2)],
       'membrane_only':[CircuitParameters(excitatory_tau_ms=30.),CircuitParameters(excitatory_tau_ms=12.)]}


def source_hashes():
    root=Path(__file__).parent
    return {name:_hash(root/name) for name in ('config.py','model.py','inputs.py','validation.py','tunable.py','tunable_validation.py','extended.py','extended_validation.py')}


def fixture(k):
    cfg=WangConfig(k,batch_size=2,duration_ms=10,stim_on_ms=1,stim_off_ms=9)
    single=replace(cfg,batch_size=1)
    replay,e,i=_batch_inputs(deterministic_replay(single),deterministic_replay(single,seed=1830),single)
    replay['stimulus_e']=None;rates=np.zeros((100,2,k))
    for pool in range(k):
        rates[20+pool*3,0,pool]=10000.;rates[40+pool*4,1,pool]=10000.
    rates[[9,10,11,89,90,91],0,0]=10000.;rates[[12,88],1,k-1]=10000.
    return cfg,RateSchedule(rates),replay,e,i


def single_inputs(cfg,schedule,replay,e,i,slot):
    single=replace(cfg,batch_size=1);tape={}
    for name,value in replay.items():
        if value is None:tape[name]=None;continue
        size=cfg.n_i if name=='background_i' else cfg.n_e
        indices,times=value;keep=(indices>=slot*size)&(indices<(slot+1)*size)
        tape[name]=(indices[keep]-slot*size,times[keep])
    return single,RateSchedule(schedule.rates_hz[:,slot:slot+1]),tape,e[slot*cfg.n_e:(slot+1)*cfg.n_e],i[slot*cfg.n_i:(slot+1)*cfg.n_i]


def cpu_snapshot(cfg,schedule,replay,e,i,parameters=None,reference=False,dense=False):
    import brian2 as br
    kwargs=dict(stimulus_rates_hz=schedule,replay=replay,monitor_state=True,implementation='dense' if dense else 'population_exact')
    if reference:model=build_network(cfg,**kwargs)
    else:
        initial=parameters[0] if dense else CircuitParameters()
        model=build_tunable_network(cfg,parameters=initial,**kwargs)
        if not dense:model.set_parameters(parameters)
    model.E.V=e*br.mV;model.I.V=i*br.mV;model.run();result=_snapshot(model)
    del model;gc.collect();return result


def run_cpu(output,n_choices=(3,4)):
    root=_claim_output(output);started=time.monotonic();report=dict(schema='extended_wang_cpu_v1',passed=True,source_hashes=source_hashes(),cases={})
    for k in n_choices:
        cfg,schedule,replay,e,i=fixture(k);folder=root/f'K{k}';folder.mkdir();snapshots={}
        reference=cpu_snapshot(cfg,schedule,replay,e,i,reference=True)
        checks={}
        for name,parameters in CASES.items():
            print('EXTENDED_CPU '+json.dumps(dict(task=k,case=name)),flush=True)
            snapshot=cpu_snapshot(cfg,schedule,replay,e,i,parameters)
            if name=='default':checks['default_vs_original']=compare_snapshots(reference,snapshot)
            else:
                for slot in (0,1):
                    args=single_inputs(cfg,schedule,replay,e,i,slot)
                    isolated=cpu_snapshot(*args,[parameters[slot]])
                    checks[f'{name}_slot{slot}_isolated']=compare_snapshots(isolated,_trial_snapshot(snapshot,slot,cfg))
                # An explicit dense graph with the same intrinsic parameters is
                # independent of the population-sum reduction and runtime setter.
                if name=='mixed_ab':
                    for slot in (0,1):
                        args=single_inputs(cfg,schedule,replay,e,i,slot)
                        dense=cpu_snapshot(*args,[parameters[slot]],dense=True)
                        checks[f'dense_slot{slot}']=compare_snapshots(dense,_trial_snapshot(snapshot,slot,cfg))
            snapshots[name]=snapshot;np.savez_compressed(folder/(name+'.npz'),**snapshot)
        # Numerical sensitivity is required; parameter names alone do not prove
        # they enter the executed voltage/conductance equations.
        changed={key:bool(not np.allclose(snapshots['default'][key],snapshots['mixed_ab'][key],rtol=1e-9,atol=1e-12))
                 for key in ('e_state_gea','e_state_gi','e_state_gen','e_state_spre','e_state_V_mV')}
        checks['selective_gain_enters_nmda']=dict(passed=not np.allclose(snapshots['default']['e_state_gen'],snapshots['excitation_only']['e_state_gen'],rtol=1e-9,atol=1e-12))
        checks['membrane_tau_enters_voltage']=dict(passed=not np.allclose(snapshots['default']['e_state_V_mV'],snapshots['membrane_only']['e_state_V_mV'],rtol=1e-9,atol=1e-12))
        vectors=parameter_vectors(cfg,CASES['mixed_ab'])
        arrays=dict(initial_e=e,initial_i=i,rates=schedule.rates_hz)
        for name,value in replay.items():
            if value is not None:arrays[name+'_indices'],arrays[name+'_times_ms']=value
        np.savez_compressed(folder/'fixture.npz',**arrays)
        paths=[folder/'fixture.npz',*[folder/(name+'.npz') for name in CASES]]
        result=dict(config=asdict(cfg),checks=checks,sensitivity=changed,
            background_rates_checked=bool(np.all(vectors['background_i_hz'][:400]==2160) and np.all(vectors['background_i_hz'][400:]==2640)),
            passed=all(c['passed'] for c in checks.values()) and all(changed.values()),
            files={p.name:dict(path=p.relative_to(root).as_posix(),sha256=_hash(p)) for p in paths})
        result['passed']=result['passed'] and result['background_rates_checked'];report['cases'][str(k)]=result;report['passed'] &= result['passed']
        _json(root/'report.json',dict(report,wall_seconds=time.monotonic()-started))
    return report


def run_gpu(output,reference_dir,k,deadline_seconds=600):
    import brian2 as br
    root=_claim_output(output);reference_dir=Path(reference_dir);reference=json.loads((reference_dir/'report.json').read_text());started=time.monotonic()
    if not reference['passed'] or reference['source_hashes']!=source_hashes():raise ValueError('Tunable CPU proof/source mismatch')
    case=reference['cases'][str(k)]
    for spec in case['files'].values():
        if _hash(reference_dir/spec['path'])!=spec['sha256']:raise ValueError('Tunable CPU fixture hash mismatch')
    cfg=WangConfig(**case['config'])
    with np.load(reference_dir/case['files']['fixture.npz']['path'],allow_pickle=False) as a:
        schedule=RateSchedule(a['rates']);e=a['initial_e'].copy();i=a['initial_i'].copy()
        replay={name:(a[name+'_indices'].copy(),a[name+'_times_ms'].copy()) for name in ('background_e','background_i')};replay['stimulus_e']=None
    build=root/'cuda_build';model=build_tunable_network(cfg,backend='cuda_standalone',stimulus_rates_hz=schedule,replay=replay,monitor_state=True,build_directory=build)
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc if s not in ('-use_fast_math','--use_fast_math')]
    model.E.V=e*br.mV;model.I.V=i*br.mV;model.run();br.device.build(directory=str(build),run=False)
    report=dict(schema='extended_wang_gpu_v1',passed=True,source_hashes=source_hashes(),cases={},
                full_neurons_per_replica=2000,batch_size=2,runtime_parameter_replacement=True)
    for name,parameters in CASES.items():
        if time.monotonic()-started>deadline_seconds:raise TimeoutError('Tunable GPU validation budget')
        br.device.run(run_args=model.run_args(schedule,parameters),results_directory='run_'+name,with_output=False)
        snapshot=_snapshot(model)
        with np.load(reference_dir/case['files'][name+'.npz']['path'],allow_pickle=False) as a:expected={key:a[key] for key in a.files}
        check=compare_snapshots(expected,snapshot);np.savez_compressed(root/(name+'.npz'),**snapshot)
        report['cases'][name]=check;report['passed'] &= check['passed'];print('EXTENDED_GPU '+json.dumps(dict(case=name,passed=check['passed'])),flush=True)
    report['wall_seconds']=time.monotonic()-started;_json(root/'report.json',report);return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',type=Path);p.add_argument('--k',type=int,choices=(3,4))
    a=p.parse_args();r=run_gpu(a.output,a.reference,a.k) if a.reference else run_cpu(a.output)
    print(json.dumps(dict(passed=r['passed'])));raise SystemExit(0 if r['passed'] else 1)
