"""Compare one full-neuron CUDA device against the exact saved K3 CPU fixture."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import brian2 as br
from decision.synaptic_precision import SynapticCircuit, build_synaptic_network
from decision.synaptic_precision_validation import fixture
from decision.inputs import RateSchedule
from decision.standalone_argument_readback import run_verified_argument_transport
from decision.validation import _snapshot, compare_snapshots

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(reference, output):
    reference, output = Path(reference).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg, _, _, _, _ = fixture(3)
    if (cfg.n_e, cfg.n_i, cfg.batch_size, cfg.dt_ms) != (1600, 400, 2, .1):
        raise ValueError('Exact full-neuron two-replica clock required')
    with np.load(reference/'fixture.npz', allow_pickle=False) as src:
        schedule = RateSchedule(src['rates'].copy())
        e, i = src['initial_e'].copy(), src['initial_i'].copy()
        replay = {n: (src[n+'_indices'].copy(), src[n+'_times_ms'].copy()) for n in ('background_e','background_i')}
        replay['stimulus_e'] = None
    circuit = json.loads((reference/'parameters.json').read_text())
    param = SynapticCircuit.from_dict(circuit)
    tick = time.monotonic()
    model = build_synaptic_network(cfg, backend='cuda_standalone', stimulus_rates_hz=schedule,
        replay=replay, monitor_state=True, build_directory=output/'cuda_build')
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [
        x for x in br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc
        if x not in ('-use_fast_math', '--use_fast_math')]
    model.E.V, model.I.V = e*br.mV, i*br.mV
    model.run()
    br.device.build(directory=str(output/'cuda_build'), run=False)
    run_verified_argument_transport(br.device, model.run_args(schedule, [param,param]),
        receipt_path=output/'arguments.json', results_directory='run_exact', with_output=False)
    actual = _snapshot(model)
    np.savez_compressed(output/'cuda_snapshot.npz', **actual)
    with np.load(reference/'snapshot.npz', allow_pickle=False) as src:
        expected = {n: src[n].copy() for n in src.files}
    comparison = compare_snapshots(expected, actual)
    report = {'schema':'goal35_exact_t11_cuda_control_v1', 'passed':comparison['passed'],
        'comparison':comparison, 'fixture_sha256':digest(reference/'fixture.npz'),
        'cpu_snapshot_sha256':digest(reference/'snapshot.npz'),
        'parameters_sha256':digest(reference/'parameters.json'),
        'cuda_snapshot_sha256':digest(output/'cuda_snapshot.npz'),
        'argument_receipt_sha256':digest(output/'arguments.json'), 'wall_seconds':time.monotonic()-tick}
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = run(args.reference, args.output)
    print(json.dumps(report), flush=True)
    raise SystemExit(0 if report['passed'] else 1)
