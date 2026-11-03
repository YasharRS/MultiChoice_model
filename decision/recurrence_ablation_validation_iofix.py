"""CUDA parity for the independently reviewed full-neuron recurrence switches."""
from dataclasses import fields
from pathlib import Path
import argparse
import json
import time
import numpy as np
from .standalone_argument_readback import run_verified_argument_transport
from .config import WangConfig
from .inputs import RateSchedule
from .recurrence_ablation import RecurrenceCircuit, build_recurrence_network
from .validation import _snapshot, compare_snapshots, _claim_output, _hash, _json


def run_gpu(output, reference_dir, k, watchdog_seconds=900):
    import brian2 as br
    root, reference_dir = _claim_output(output), Path(reference_dir)
    reference = json.loads((reference_dir / 'report.json').read_text())
    if reference['status'] != 'verified_CPU_only' or not reference['passed']:
        raise ValueError('Completed recurrence-switch CPU proof required')
    code_root = Path(__file__).resolve().parents[1]
    for name, digest in reference['source_hashes'].items():
        if _hash(code_root / name) != digest:
            raise ValueError('Retained recurrence source differs: '+name)
    proof = json.loads((reference_dir / 'independent_review/review.json').read_text())
    if (proof['status'] != 'verified_CPU_only' or not proof['passed']
            or proof['producer']['sha256'] != _hash(reference_dir / 'report.json')):
        raise ValueError('Independent original-dense review required')
    old = json.loads((reference_dir / 'retained/report.json').read_text())
    if _hash(reference_dir / 'retained/report.json') != reference['retained_CPU_reference']['sha256']:
        raise ValueError('Original external fixture report differs')
    case, oldcase = reference['cases'][str(k)], old['cases'][str(k)]
    cfg = WangConfig(**{f.name:case['config'][f.name] for f in fields(WangConfig)})
    fixture_path = reference_dir / 'retained' / oldcase['files']['fixture.npz']['path']
    if _hash(fixture_path) != oldcase['files']['fixture.npz']['sha256']:
        raise ValueError('Same original stimuli/initial conditions required')
    with np.load(fixture_path, allow_pickle=False) as arrays:
        schedule = RateSchedule(arrays['rates'])
        e, i = arrays['initial_e'].copy(), arrays['initial_i'].copy()
        replay = {n:(arrays[n+'_indices'].copy(),arrays[n+'_times_ms'].copy())
                  for n in ('background_e','background_i')}
        replay['stimulus_e'] = None
    params = {name:[RecurrenceCircuit.from_dict(p) for p in rows]
              for name,rows in reference['parameter_cases'].items()}
    started = time.monotonic()
    model = build_recurrence_network(cfg, backend='cuda_standalone', stimulus_rates_hz=schedule,
        replay=replay, monitor_state=True, build_directory=root/'cuda_build')
    br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc = [arg for arg in
        br.prefs.devices.cuda_standalone.cuda_backend.extra_compile_args_nvcc
        if arg not in ('-use_fast_math','--use_fast_math')]
    model.E.V, model.I.V = e*br.mV, i*br.mV
    model.run()
    br.device.build(directory=str(root/'cuda_build'),run=False)
    report = dict(schema='true_recurrence_ablation_full_neuron_gpu_v29',passed=True,
        source_hashes=reference['source_hashes'],CPU_reference_sha256=_hash(reference_dir/'report.json'),
        CPU_independent_review_sha256=_hash(reference_dir/'independent_review/review.json'),
        parameter_cases=reference['parameter_cases'],cases={},full_neurons_per_replica=2000,
        batch_size=2,runtime_parameter_replacement=True,behavioral_necessity_established=False)
    for name, parameters in params.items():
        if time.monotonic()-started > watchdog_seconds:
            raise TimeoutError('Operational CUDA fixture watchdog')
        run_verified_argument_transport(br.device,model.run_args(schedule,parameters),receipt_path=root/(name+'_arguments.json'),results_directory='run_'+name,with_output=False)
        measured = _snapshot(model)
        spec = case['files'][name+'.npz'];path = reference_dir/spec['path']
        if _hash(path) != spec['sha256']:
            raise ValueError('Bound CPU transient changed')
        with np.load(path,allow_pickle=False) as arrays:
            expected={n:arrays[n] for n in arrays.files}
        check=compare_snapshots(expected,measured)
        report['cases'][name]=check;report['passed'] &= check['passed']
        np.savez_compressed(root/(name+'.npz'),**measured)
        _json(root/'report.json',dict(report,wall_seconds=time.monotonic()-started))
        print('RECURRENCE_GPU '+json.dumps(dict(case=name,passed=check['passed'])),flush=True)
    _json(root/'report.json',dict(report,wall_seconds=time.monotonic()-started))
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--k',type=int,choices=(3,4),required=True)
    a=p.parse_args();r=run_gpu(a.output,a.reference,a.k)
    print(json.dumps(dict(passed=r['passed'])))
    raise SystemExit(0 if r['passed'] else 1)
