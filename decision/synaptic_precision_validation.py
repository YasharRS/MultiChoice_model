"""Independent full-size reference, dense, replica and standalone parity gates.

No human/vision table is loaded. Deterministic sensory pulses in these fixtures
test physical implementation, not the mean-matched stochastic human condition.
"""
from dataclasses import asdict
from pathlib import Path
import gc
import json
import time
import numpy as np
from .extended_validation import fixture, single_inputs
from .model import build_network
from .synaptic_precision import SynapticCircuit, build_synaptic_network
from .validation import _snapshot, _trial_snapshot, compare_snapshots, _hash, _json, _claim_output


def parameter_cases():
    low=SynapticCircuit(inhibitory_tau_ms=6.,ampa_decay_ms=1.5,gaba_decay_ms=3.,sensory_event_scale=.6)
    high=SynapticCircuit(inhibitory_tau_ms=16.,ampa_decay_ms=3.,gaba_decay_ms=8.,sensory_event_scale=2.5)
    return dict(default=[SynapticCircuit(),SynapticCircuit()],mixed_ab=[low,high],mixed_ba=[high,low],
        inhibitory_tau_only=[SynapticCircuit(inhibitory_tau_ms=6.),SynapticCircuit(inhibitory_tau_ms=16.)],
        ampa_only=[SynapticCircuit(ampa_decay_ms=1.),SynapticCircuit(ampa_decay_ms=4.)],
        gaba_only=[SynapticCircuit(gaba_decay_ms=2.5),SynapticCircuit(gaba_decay_ms=10.)],
        sensory_only=[SynapticCircuit(sensory_event_scale=.5),SynapticCircuit(sensory_event_scale=3.)])


def source_hashes():
    root=Path(__file__).parent
    names=('config.py','model.py','inputs.py','validation.py','tunable.py','extended.py',
        'extended_validation.py','nmda_charge.py','nmda_conductance_graph.py',
        'synaptic_precision.py','synaptic_precision_graph.py','synaptic_precision_validation.py',
        'standalone_arguments.py','standalone_argument_readback.py')
    return {n:_hash(root/n) for n in names}


def snapshot(cfg,schedule,replay,e,i,parameters=None,reference=False,dense=False):
    import brian2 as br
    kwargs=dict(stimulus_rates_hz=schedule,replay=replay,monitor_state=True,
        implementation='dense' if dense else 'population_exact')
    if reference:model=build_network(cfg,**kwargs)
    else:
        model=build_synaptic_network(cfg,parameters=parameters[0] if dense else SynapticCircuit(),**kwargs)
        if not dense:model.set_parameters(parameters)
    model.E.V=e*br.mV;model.I.V=i*br.mV;model.run()
    result=_snapshot(model)
    del model
    gc.collect()
    return result


def impulse_check():
    """Executed Euler decay versus closed-form impulses, independent of reduction.

    The auxiliary six-cell unit test is not a substitute for the separate
    2,000-neuron dense/network tests and is never counted as a neural trial.
    """
    import brian2 as br
    br.set_device('runtime');br.start_scope();br.prefs.codegen.target='numpy'
    br.defaultclock.dt=.1*br.ms
    taus=np.array([1.,2.,4.,2.5,5.,10.])
    cells=br.NeuronGroup(len(taus),'dg/dt=-g/tau : 1\ntau : second (constant)',method='euler')
    cells.tau=taus*br.ms;cells.g=1.
    record=br.StateMonitor(cells,'g',record=True,when='start')
    br.Network(cells,record).run(500*br.ms)
    actual=np.asarray(record.g[:]);ticks=np.arange(actual.shape[1])
    expected=(1.-.1/taus[:,None])**ticks[None,:]
    expected_areas=taus*(1.-(1.-.1/taus)**len(ticks))
    actual_areas=actual.sum(axis=1)*.1
    return dict(passed=bool(np.allclose(actual,expected,rtol=1e-12,atol=1e-13)
        and np.allclose(actual_areas,expected_areas,rtol=1e-12,atol=1e-13)),
        tau_ms=taus.tolist(),executed_area_ms=actual_areas.tolist(),
        closed_form_area_ms=expected_areas.tolist(),state_max_abs=float(np.max(np.abs(actual-expected))),
        auxiliary_cells=6,auxiliary_not_neural_data=True)


def run_cpu(output,n_choices=(3,4)):
    root=_claim_output(output);started=time.monotonic();cpu=time.process_time();cases=parameter_cases()
    report=dict(schema='synaptic_precision_full_neuron_cpu_v30',passed=True,source_hashes=source_hashes(),
        parameter_cases={n:[p.to_dict() for p in rows] for n,rows in cases.items()},cases={},
        isolated_impulse=impulse_check(),human_outcomes_used=False,neural_human_fit_performed=False,
        technical_fixed_pulses_not_mean_matched_human_condition=True)
    report['passed'] &= report['isolated_impulse']['passed']
    for k in n_choices:
        cfg,schedule,replay,e,i=fixture(k);folder=root/f'K{k}';folder.mkdir();checks={};values={}
        print('SYNAPTIC_CPU '+json.dumps(dict(task=k,case='original_reference')),flush=True)
        reference=snapshot(cfg,schedule,replay,e,i,reference=True)
        np.savez_compressed(folder/'original_reference.npz',**reference)
        for name,parameters in cases.items():
            print('SYNAPTIC_CPU '+json.dumps(dict(task=k,case=name)),flush=True)
            value=snapshot(cfg,schedule,replay,e,i,parameters);values[name]=value
            if name=='default':checks['default_vs_original']=compare_snapshots(reference,value)
            if name in ('mixed_ab','mixed_ba'):
                for slot in (0,1):
                    args=single_inputs(cfg,schedule,replay,e,i,slot)
                    isolated=snapshot(*args,[parameters[slot]])
                    checks[f'{name}_slot{slot}_isolated']=compare_snapshots(isolated,_trial_snapshot(value,slot,cfg))
                    if name=='mixed_ab':
                        dense=snapshot(*args,[parameters[slot]],dense=True)
                        checks[f'{name}_slot{slot}_dense']=compare_snapshots(dense,_trial_snapshot(value,slot,cfg))
            np.savez_compressed(folder/(name+'.npz'),**value)
            _json(root/'progress.json',dict(task=k,case=name,wall_seconds=time.monotonic()-started,
                actual_process_seconds=time.process_time()-cpu))
        sensitivity=dict(inhibitory_tau_only=('i_state_V_mV',),ampa_only=('e_state_gea','i_state_gea'),
            gaba_only=('e_state_gi','i_state_gi'),sensory_only=('e_state_gea',))
        for case,keys in sensitivity.items():
            for key in keys:
                checks[case+'_enters_'+key]=dict(passed=not np.allclose(
                    values['default'][key],values[case][key],rtol=1e-9,atol=1e-12))
        arrays=dict(initial_e=e,initial_i=i,rates=schedule.rates_hz)
        for name,tape in replay.items():
            if tape is not None:arrays[name+'_indices'],arrays[name+'_times_ms']=tape
        np.savez_compressed(folder/'fixture.npz',**arrays)
        paths=[folder/'fixture.npz',folder/'original_reference.npz',*[folder/(n+'.npz') for n in cases]]
        report['cases'][str(k)]=dict(config=asdict(cfg),checks=checks,
            full_neurons_per_replica=2000,independently_simulated_replicas=2,
            passed=all(v['passed'] for v in checks.values()),
            files={p.name:dict(path=p.relative_to(root).as_posix(),sha256=_hash(p)) for p in paths})
        report['passed'] &= report['cases'][str(k)]['passed']
        _json(root/'report.json',dict(report,actual_process_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-started))
    return report


def run_gpu(output,reference_dir,k,watchdog_seconds=1200):
    import brian2 as br
    from .config import WangConfig
    from .inputs import RateSchedule
    from .standalone_argument_readback import run_verified_argument_transport
    root=_claim_output(output);reference_dir=Path(reference_dir)
    reference=json.loads((reference_dir/'report.json').read_text());cases=parameter_cases()
    if not reference['passed'] or reference['source_hashes']!=source_hashes():
        raise ValueError('Exact full synaptic CPU proof/source required')
    if reference['parameter_cases']!={n:[p.to_dict() for p in rows] for n,rows in cases.items()}:
        raise ValueError('Registered physical fixtures changed')
    case=reference['cases'][str(k)]
    for spec in case['files'].values():
        if _hash(reference_dir/spec['path'])!=spec['sha256']:raise ValueError('CPU fixture bytes changed')
    cfg=WangConfig(**case['config'])
    with np.load(reference_dir/case['files']['fixture.npz']['path'],allow_pickle=False) as a:
        schedule=RateSchedule(a['rates']);e=a['initial_e'].copy();i=a['initial_i'].copy()
        replay={n:(a[n+'_indices'].copy(),a[n+'_times_ms'].copy()) for n in ('background_e','background_i')}
        replay['stimulus_e']=None
    started=time.monotonic();build=root/'cuda_build'
    model=build_synaptic_network(cfg,backend='cuda_standalone',stimulus_rates_hz=schedule,
        replay=replay,monitor_state=True,build_directory=build)
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc=[s for s in
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc
        if s not in ('-use_fast_math','--use_fast_math')]
    model.E.V=e*br.mV;model.I.V=i*br.mV;model.run();br.device.build(directory=str(build),run=False)
    report=dict(schema='synaptic_precision_full_neuron_gpu_v30',passed=True,source_hashes=source_hashes(),
        cases={},CPU_reference_sha256=_hash(reference_dir/'report.json'),full_neurons_per_replica=2000,
        batch_size=2,runtime_parameter_replacement=True,actual_argument_readback_required=True)
    for name,parameters in cases.items():
        if time.monotonic()-started>watchdog_seconds:raise TimeoutError('Physical fixture operational watchdog')
        run_verified_argument_transport(br.device,model.run_args(schedule,parameters),
            receipt_path=root/(name+'_arguments.json'),results_directory='run_'+name,with_output=False)
        value=_snapshot(model)
        with np.load(reference_dir/case['files'][name+'.npz']['path'],allow_pickle=False) as a:
            expected={n:a[n] for n in a.files}
        check=compare_snapshots(expected,value);np.savez_compressed(root/(name+'.npz'),**value)
        report['cases'][name]=check;report['passed'] &= check['passed']
        print('SYNAPTIC_GPU '+json.dumps(dict(case=name,passed=check['passed'])),flush=True)
        _json(root/'report.json',dict(report,wall_seconds=time.monotonic()-started))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--reference',type=Path)
    parser.add_argument('--k',type=int,choices=(3,4))
    args=parser.parse_args()
    result=run_gpu(args.output,args.reference,args.k) if args.reference else run_cpu(
        args.output,(args.k,) if args.k else (3,4))
    print(json.dumps(dict(passed=result['passed'])),flush=True)
    raise SystemExit(0 if result['passed'] else 1)
