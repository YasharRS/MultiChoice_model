"""Replay the prospectively registered kinetic CPU fixtures on each CUDA device.

The portable index relocates hash-bound files; it never rewrites the original
CPU report or changes the model, tolerances, inputs, parameters or neuron count.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from .synaptic_precision import SynapticCircuit, build_synaptic_network
from .synaptic_precision_validation import source_hashes
from .validation import _snapshot, compare_snapshots


def digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound_file(root, spec):
    path = (Path(root) / spec['relative_path']).resolve()
    if not path.is_relative_to(Path(root).resolve()) or digest(path) != spec['sha256']:
        raise ValueError('Portable CPU fixture path/hash differs')
    return path


def load_index(root, k):
    root = Path(root)
    index = json.loads((root / 'index.json').read_text())
    if index['source_hashes'] != source_hashes():
        raise ValueError('Exact CPU-validated physical implementation required')
    original = json.loads(bound_file(root, index['original_report']).read_text())
    if original['source_hashes'] != index['source_hashes']:
        raise ValueError('Original CPU source proof differs')
    task = index['tasks'][str(k)]
    expected = {c['id'] for c in original['cases'] if c['task'] == f'{k}class'}
    if set(task['cases']) != expected | {'default'}:
        raise ValueError('Both registered points in both physical slot orders required')
    if task['config'] != original['tasks'][f'{k}class']['config']:
        raise ValueError('Original CPU fixture configuration differs')
    original_cases = {c['id']: c for c in original['cases']}
    for name, case in task['cases'].items():
        bound_file(root, case['snapshot'])
        if name != 'default':
            saved = original_cases[name]
            if case['parameters'] != saved['parameters'] or case['snapshot']['sha256'] != saved['snapshot']['sha256']:
                raise ValueError('New physical values or saved CPU arrays differ')
        elif (case['parameters'] != [SynapticCircuit().to_dict()] * 2
              or case['snapshot']['sha256'] != original['tasks'][f'{k}class']['default']['sha256']):
            raise ValueError('Default physical circuit changed')
    if task['fixture']['sha256'] != original['tasks'][f'{k}class']['fixture']['sha256']:
        raise ValueError('Original deterministic inputs changed')
    bound_file(root, task['fixture'])
    return index, task


def run_gpu(output, reference_dir, k, watchdog_seconds=1200):
    import brian2 as br
    from .config import WangConfig
    from .inputs import RateSchedule
    from .standalone_argument_readback import run_verified_argument_transport
    root, reference_dir = Path(output), Path(reference_dir)
    root.mkdir(parents=True, exist_ok=False)
    index, task = load_index(reference_dir, k)
    cfg = WangConfig(**task['config'])
    if (cfg.n_e, cfg.n_i, cfg.batch_size, cfg.dt_ms) != (1600, 400, 2, .1):
        raise ValueError('Full two-replica technical circuit required')
    with np.load(bound_file(reference_dir, task['fixture']), allow_pickle=False) as a:
        schedule = RateSchedule(a['rates'].copy())
        e, i = a['initial_e'].copy(), a['initial_i'].copy()
        replay = {n: (a[n+'_indices'].copy(), a[n+'_times_ms'].copy()) for n in ('background_e', 'background_i')}
        replay['stimulus_e'] = None
    started = time.monotonic()
    build = root / 'cuda_build'
    model = build_synaptic_network(cfg, backend='cuda_standalone', stimulus_rates_hz=schedule,
                                  replay=replay, monitor_state=True, build_directory=build)
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [
        s for s in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc
        if s not in ('-use_fast_math', '--use_fast_math')]
    model.E.V, model.I.V = e * br.mV, i * br.mV
    model.run()
    br.device.build(directory=str(build), run=False)
    report = dict(schema='protected_kinetic_full_neuron_gpu_v30', passed=True, source_hashes=source_hashes(),
                  cases={}, CPU_reference_sha256=index['original_report']['sha256'],
                  portable_index_sha256=digest(reference_dir/'index.json'),
                  full_neurons_per_replica=2000, batch_size=2, runtime_parameter_replacement=True,
                  actual_argument_readback_required=True)
    for name, case in task['cases'].items():
        if time.monotonic() - started > watchdog_seconds:
            raise TimeoutError('New-value physical fixture operational watchdog')
        parameters = [SynapticCircuit.from_dict(p) for p in case['parameters']]
        run_verified_argument_transport(br.device, model.run_args(schedule, parameters),
            receipt_path=root/(name+'_arguments.json'), results_directory='run_'+name, with_output=False)
        value = _snapshot(model)
        with np.load(bound_file(reference_dir, case['snapshot']), allow_pickle=False) as a:
            expected = {n: a[n] for n in a.files}
        check = compare_snapshots(expected, value)
        np.savez_compressed(root/(name+'.npz'), **value)
        report['cases'][name] = check
        report['passed'] &= check['passed']
        report['wall_seconds'] = time.monotonic() - started
        (root/'report.json').write_text(json.dumps(report, indent=2))
        print('PROTECTED_KINETIC_GPU '+json.dumps(dict(case=name, passed=check['passed'])), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--k', type=int, choices=(3, 4), required=True)
    a = p.parse_args()
    result = run_gpu(a.output, a.reference, a.k)
    raise SystemExit(0 if result['passed'] else 1)
