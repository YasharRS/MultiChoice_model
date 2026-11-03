"""Full2000-neuron CPU/dense/CUDA validation for the explicit NMDA control.

These short identical-input fixtures establish implementation, not nominal
responsiveness, useful human choices, speed or identifiability of parameters.
"""
from dataclasses import asdict
from pathlib import Path
import gc
import json
import time
import numpy as np
from .extended_validation import fixture, single_inputs, CASES as RETAINED_CASES
from .model import build_network
from .nmda_charge import ExtendedCircuit, build_extended_network, charge_matched_scale, impulse_summary
from .validation import (_snapshot, _trial_snapshot, compare_snapshots,
                         _hash, _json, _claim_output)


def parameter_cases():
    cases = {name: [ExtendedCircuit.from_dict(p.to_dict()) for p in rows]
             for name, rows in RETAINED_CASES.items()}
    low = ExtendedCircuit(tau_nmda_ms=75., nmda_conductance_scale=charge_matched_scale(75.))
    high = ExtendedCircuit(tau_nmda_ms=150., nmda_conductance_scale=charge_matched_scale(150.))
    cases.update(charge_ab=[low, high], charge_ba=[high, low],
                 amplitude_only=[ExtendedCircuit(nmda_conductance_scale=.75),
                                 ExtendedCircuit(nmda_conductance_scale=1.25)])
    return cases


def source_hashes():
    root = Path(__file__).parent
    names = ('config.py', 'model.py', 'inputs.py', 'validation.py', 'tunable.py',
             'extended.py', 'extended_validation.py', 'nmda_conductance_graph.py',
             'nmda_charge.py', 'nmda_charge_validation.py')
    return {n: _hash(root/n) for n in names}


def snapshot(cfg, schedule, replay, e, i, parameters=None, reference=False, dense=False):
    import brian2 as br
    kwargs = dict(stimulus_rates_hz=schedule, replay=replay, monitor_state=True,
                  implementation='dense' if dense else 'population_exact')
    if reference:
        model = build_network(cfg, **kwargs)
    else:
        initial = parameters[0] if dense else ExtendedCircuit()
        model = build_extended_network(cfg, parameters=initial, **kwargs)
        if not dense:
            model.set_parameters(parameters)
    model.E.V = e*br.mV
    model.I.V = i*br.mV
    model.run()
    result = _snapshot(model)
    del model
    gc.collect()
    return result


def run_cpu(output, n_choices=(3, 4)):
    root = _claim_output(output)
    started, cpu = time.monotonic(), time.process_time()
    cases = parameter_cases()
    report = dict(schema='nmda_area_control_full_neuron_cpu_v29', passed=True,
                  source_hashes=source_hashes(), parameter_cases={n: [p.to_dict() for p in rows]
                  for n, rows in cases.items()}, isolated_gates={str(t): impulse_summary(t) for t in (75.,100.,150.)},
                  cases={}, human_outcomes_used=False, neural_human_fit_performed=False)
    for k in n_choices:
        cfg, schedule, replay, e, i = fixture(k)
        folder = root/f'K{k}'
        folder.mkdir()
        reference = snapshot(cfg, schedule, replay, e, i, reference=True)
        checked, values = {}, {}
        for name, parameters in cases.items():
            print('NMDA_CPU ' + json.dumps(dict(task=k, case=name)), flush=True)
            value = snapshot(cfg, schedule, replay, e, i, parameters)
            values[name] = value
            if name == 'default':
                checked['default_vs_original'] = compare_snapshots(reference, value)
            if name in ('charge_ab', 'charge_ba', 'amplitude_only'):
                for slot in (0, 1):
                    args = single_inputs(cfg, schedule, replay, e, i, slot)
                    isolated = snapshot(*args, [parameters[slot]])
                    checked[f'{name}_slot{slot}_isolated'] = compare_snapshots(isolated, _trial_snapshot(value, slot, cfg))
                    if name == 'charge_ab':
                        dense = snapshot(*args, [parameters[slot]], dense=True)
                        checked[f'{name}_slot{slot}_dense'] = compare_snapshots(dense, _trial_snapshot(value, slot, cfg))
            np.savez_compressed(folder/(name+'.npz'), **value)
        checked['amplitude_enters_excitatory_NMDA'] = dict(passed=not np.allclose(
            values['default']['e_state_gen'], values['amplitude_only']['e_state_gen'], rtol=1e-9, atol=1e-12))
        checked['amplitude_enters_inhibitory_NMDA'] = dict(passed=not np.allclose(
            values['default']['i_state_gen'], values['amplitude_only']['i_state_gen'], rtol=1e-9, atol=1e-12))
        checked['amplitude_enters_voltage'] = dict(passed=not np.allclose(
            values['default']['e_state_V_mV'], values['amplitude_only']['e_state_V_mV'], rtol=1e-9, atol=1e-12))
        arrays = dict(initial_e=e, initial_i=i, rates=schedule.rates_hz)
        for name, tape in replay.items():
            if tape is not None:
                arrays[name+'_indices'], arrays[name+'_times_ms'] = tape
        np.savez_compressed(folder/'fixture.npz', **arrays)
        paths = [folder/'fixture.npz', *[folder/(n+'.npz') for n in cases]]
        report['cases'][str(k)] = dict(config=asdict(cfg), checks=checked,
            full_neurons_per_replica=2000, independently_simulated_replicas=2,
            passed=all(v['passed'] for v in checked.values()),
            files={p.name: dict(path=p.relative_to(root).as_posix(), sha256=_hash(p)) for p in paths})
        report['passed'] &= report['cases'][str(k)]['passed']
        _json(root/'report.json', dict(report, actual_process_seconds=time.process_time()-cpu,
                                      wall_seconds=time.monotonic()-started))
    return report


def run_gpu(output, reference_dir, k, watchdog_seconds=900):
    import brian2 as br
    from .config import WangConfig
    from .inputs import RateSchedule
    root = _claim_output(output)
    reference_dir = Path(reference_dir)
    reference = json.loads((reference_dir/'report.json').read_text())
    if not reference['passed'] or reference['source_hashes'] != source_hashes():
        raise ValueError('Exact NMDA-amplitude CPU proof required')
    cases = parameter_cases()
    if reference['parameter_cases'] != {n: [p.to_dict() for p in rows] for n, rows in cases.items()}:
        raise ValueError('Isolated-gate scales or physical parameters changed')
    case = reference['cases'][str(k)]
    for item in case['files'].values():
        if _hash(reference_dir/item['path']) != item['sha256']:
            raise ValueError('NMDA CPU snapshot changed')
    cfg = WangConfig(**case['config'])
    with np.load(reference_dir/case['files']['fixture.npz']['path'], allow_pickle=False) as a:
        schedule, e, i = RateSchedule(a['rates']), a['initial_e'].copy(), a['initial_i'].copy()
        replay = {n: (a[n+'_indices'].copy(), a[n+'_times_ms'].copy()) for n in ('background_e','background_i')}
        replay['stimulus_e'] = None
    started = time.monotonic()
    model = build_extended_network(cfg, backend='cuda_standalone', stimulus_rates_hz=schedule,
                                   replay=replay, monitor_state=True, build_directory=root/'cuda_build')
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [s for s in
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc
        if s not in ('-use_fast_math','--use_fast_math')]
    model.E.V, model.I.V = e*br.mV, i*br.mV
    model.run()
    br.device.build(directory=str(root/'cuda_build'), run=False)
    report = dict(schema='nmda_area_control_full_neuron_gpu_v29', passed=True,
                  source_hashes=source_hashes(), cases={}, parameter_cases=reference['parameter_cases'],
                  CPU_reference_sha256=_hash(reference_dir/'report.json'), full_neurons_per_replica=2000,
                  batch_size=2, runtime_parameter_replacement=True)
    for name, parameters in cases.items():
        if time.monotonic()-started > watchdog_seconds:
            raise TimeoutError('NMDA CUDA fixture operational watchdog')
        br.device.run(run_args=model.run_args(schedule, parameters), results_directory='run_'+name, with_output=False)
        value = _snapshot(model)
        with np.load(reference_dir/case['files'][name+'.npz']['path'], allow_pickle=False) as a:
            expected = {n: a[n] for n in a.files}
        check = compare_snapshots(expected, value)
        np.savez_compressed(root/(name+'.npz'), **value)
        report['cases'][name] = check
        report['passed'] &= check['passed']
        print('NMDA_GPU '+json.dumps(dict(case=name, passed=check['passed'])), flush=True)
    _json(root/'report.json', dict(report, wall_seconds=time.monotonic()-started))
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--k', type=int, choices=(3,4))
    args = parser.parse_args()
    result = run_gpu(args.output, args.reference, args.k) if args.reference else run_cpu(
        args.output, (args.k,) if args.k else (3,4))
    print(json.dumps(dict(passed=result['passed'])))
    raise SystemExit(0 if result['passed'] else 1)
