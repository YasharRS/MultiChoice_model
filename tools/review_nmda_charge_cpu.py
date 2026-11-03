"""Independent original-dense replay and analytic gate checks for the new control."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from dataclasses import asdict
from pathlib import Path
import gc
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from decision.extended_validation import fixture, single_inputs
from decision.model import build_network
from decision.validation import _snapshot, _trial_snapshot, compare_snapshots
from tools.audit_archived_operating_controls import bind, bound
from tools.kaggle_parallel_vision import write_json
from tools.nmda_charge_graph_source import verify


def isolated_product_solution(tau):
    # Independent affine-recurrence solution, not the producer's iterative loop.
    # s[n+1] = a[n]*s[n]+b[n], x[n]=(.95)**n, dt=.1ms.
    ticks = np.arange(100000, dtype=np.float64)
    x = np.power(.95, ticks)
    a = 1.-.1/tau-.05*x
    b = .05*x
    products = np.cumprod(a)
    after = products*np.cumsum(b/products)
    before = np.r_[0., after[:-1]]
    area = float(before.sum()*.1)
    return dict(area_ms=area, centroid_ms=float(np.dot(ticks*.1, before)*.1/area),
                peak_gate=float(before.max()))


def original_dense(cfg, schedule, replay, e, i, tau, amplitude):
    import brian2 as br
    # No new tunable/generated/charge graph is used in this replay.
    model = build_network(cfg, stimulus_rates_hz=schedule, replay=replay,
                          monitor_state=True, implementation='dense')
    model.E.namespace['tau_NMDA_decay'] = tau*br.ms
    for name in ('nmda_ee', 'nmda_ei'):
        synapse = model.objects[name]
        synapse.w = np.asarray(synapse.w[:]).copy()*amplitude
    model.E.V, model.I.V = e*br.mV, i*br.mV
    model.run()
    value = _snapshot(model)
    del model
    gc.collect()
    return value


def review(registration, output):
    registration, output = Path(registration).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent physical review')
    output.mkdir(parents=True)
    tick, cpu = time.monotonic(), time.process_time()
    reg = json.loads(registration.read_text(encoding='utf-8-sig'))
    for name, digest in reg['source_sha256'].items():
        if bind(ROOT/name)['sha256'] != digest:
            raise ValueError('Registered independent physical source changed')
    registration_model = bound(reg['model_registration'])
    for name, digest in registration_model['source_sha256'].items():
        if bind(ROOT/name)['sha256'] != digest:
            raise ValueError('Completed producer source changed')
    if not verify(ROOT):
        raise ValueError('Undeclared graph change')
    report = bound(reg['CPU_reference'])
    if not report['passed'] or set(report['cases']) != {'3','4'}:
        raise ValueError('Both full-neuron task proofs required')
    path = Path(reg['CPU_reference']['path']).parent
    isolated = {str(t): isolated_product_solution(t) for t in (75.,100.,150.)}
    for tau, actual in isolated.items():
        expected = report['isolated_gates'][tau]
        for key in actual:
            if abs(actual[key]-expected[key]) > 1e-10*max(1., abs(expected[key])):
                raise ValueError('Independent isolated-gate solution differs')
    checks = {}
    for k in (3,4):
        case = report['cases'][str(k)]
        if (not case['passed'] or case['full_neurons_per_replica'] != 2000
                or not all(v['passed'] for v in case['checks'].values())):
            raise ValueError('Incomplete original implementation checks')
        for spec in case['files'].values():
            if bind(path/spec['path'])['sha256'] != spec['sha256']:
                raise ValueError('Completed physical snapshot changed')
        golden = reg['original_golden_defaults'][str(k)]
        if bind(golden['path']) != golden:
            raise ValueError('Independent historical original-default fixture changed')
        with np.load(golden['path'], allow_pickle=False) as a:
            original = {n:a[n] for n in a.files}
        with np.load(path/case['files']['default.npz']['path'], allow_pickle=False) as a:
            new_default = {n:a[n] for n in a.files}
        unchanged = compare_snapshots(original, new_default)
        if not unchanged['passed']:
            raise ValueError('New default does not match independent original golden')
        cfg, schedule, replay, e, i = fixture(k)
        if asdict(cfg) != case['config']:
            raise ValueError('Physical test geometry changed')
        with np.load(path/case['files']['charge_ab.npz']['path'], allow_pickle=False) as a:
            population = {n:a[n] for n in a.files}
        independent = []
        for slot, tau in enumerate((75.,150.)):
            amplitude = isolated['100.0']['area_ms']/isolated[str(tau)]['area_ms']
            saved = report['parameter_cases']['charge_ab'][slot]
            if (saved['tau_nmda_ms'] != tau
                    or abs(saved['nmda_conductance_scale']-amplitude) > 1e-10):
                raise ValueError('Recorded isolated-area scale differs')
            args = single_inputs(cfg, schedule, replay, e, i, slot)
            print('INDEPENDENT_NMDA_DENSE '+json.dumps(dict(task=k, slot=slot, tau=tau)), flush=True)
            # Replay using the byte-exact producer amplitude after independently
            # verifying its derivation; avoids testing a rounded different model.
            dense = original_dense(*args, tau, saved['nmda_conductance_scale'])
            check = compare_snapshots(dense, _trial_snapshot(population, slot, cfg))
            target = output/f'original_dense_K{k}_slot{slot}.npz'
            np.savez_compressed(target, **dense)
            if not check['passed']:
                raise ValueError('Independent original dense NMDA control differs')
            independent.append(dict(slot=slot, tau_nmda_ms=tau, proof=bind(target), comparison=check))
        checks[str(k)] = dict(original_default=unchanged, original_dense_replays=independent,
                              original_producer_checks=case['checks'])
    result = dict(schema='independent_NMDA_area_control_full_neuron_CPU_v29', status='verified',
        registration=bind(registration), model_registration=reg['model_registration'],
        CPU_reference=reg['CPU_reference'], isolated_product_solution=isolated, checks=checks,
        old_default_physics_preserved=True, both_tasks_full2000_neurons=True,
        preserved_delay_refractory_precision_clock=True, new_independent_dense_runs=4,
        new_human_fits=0, no_GPU_runtime_claim=True, nominal_control_eligibility_unverified=True,
        human_fit_accepted=False, protected_best_changed=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(output/'review.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    answer = review(args.registration, args.output)
    print(json.dumps(dict(status=answer['status'])))
