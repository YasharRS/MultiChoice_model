"""Requalify a registered historical nominal-control shortlist at current readouts.

No image trajectories, human outcomes, fitting, simulation or dispatch. The old
seed1729 controls are prior physical evidence, not current-seed qualification or
measurements of any new SNN/head. All old checkpoints and failures remain intact.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import ast
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.readout import causal_rates
from decision.config import WangConfig
from tools.kaggle_parallel_vision import write_json
from tools.windows_artifact_inventory import WindowsArtifactInventory

CORE = ('decision/config.py', 'decision/model.py', 'decision/tunable.py',
        'decision/extended.py', 'decision/inputs.py', 'bridge/schedule.py',
        'behavioral/research/intrinsic_plan.py', 'behavioral/research/intrinsic_gpu.py')


def bind(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Frozen archive input changed')
    return read(spec['path'])


def load_inputs(registration):
    reg = read(registration)
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Registered source changed: ' + name)
    for task, spec in reg['tasks'].items():
        jobs, state, prior = bound(spec['jobs']), bound(spec['terminal_state']), bound(spec['prior_review'])
        if prior['status'] != 'verified' or prior['jobs_manifest_sha256'] != spec['jobs']['sha256']:
            raise ValueError('Verified exact historical bank required')
        if len(jobs['jobs']) != 1:
            raise ValueError('Exactly one historical version per task required')
        job = jobs['jobs'][0]
        terminal = state['jobs'][job['job']]
        if (job['tasks'] != [task] or terminal['version_number'] != 1
                or terminal['ref'] != job['kernel_slug']
                or prior['jobs'][0]['ref'] != job['kernel_slug'] or prior['jobs'][0]['version'] != 1):
            raise ValueError('Task or exact submitted version changed')
        inv = WindowsArtifactInventory(spec['inventory']['path'], job, state['jobs'][job['job']],
                                       Path(spec['terminal_state']['path']).parent)
        if not inv.value['backup_complete'] or bind(inv.path) != spec['inventory']:
            raise ValueError('Complete preserved exact-version artifacts required')
        # Nominal controls bypass SNN/connector. Reuse is supported only by
        # byte-identical physical core sources, not by old visual fit scores.
        physical_sources = {}
        for name in CORE:
            matches = [n for n in inv.files if n.endswith('/' + name)]
            if len(matches) != 1 or sha(inv.get(matches[0])) != sha(ROOT / name):
                raise ValueError('Historical physical core differs: ' + name)
            physical_sources[name] = bind(inv.get(matches[0]))
        connector = 'behavioral/research/connector_gpu.py'
        old_connector = next(n for n in inv.files if n.endswith('/' + connector))
        def batch_ast(source):
            node = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'batch_input')
            return ast.dump(node, include_attributes=False)
        if batch_ast(inv.get(old_connector).read_text(encoding='utf-8-sig')) != batch_ast((ROOT / connector).read_text(encoding='utf-8-sig')):
            raise ValueError('Historical nominal-input function changed')
        physical_sources[connector + ':batch_input_AST_equal'] = bind(inv.get(old_connector))
        cfg = WangConfig(**inv.json('human_outputs/payload.json')['config'])
        if (cfg.n_choices != int(task[0]) or cfg.batch_size != 20 or cfg.n_e != 1600
                or cfg.n_i != 400 or cfg.pool_size != 240 or cfg.seed != 1729 or cfg.dt_ms != .1
                or cfg.duration_ms != 3000. or cfg.stim_on_ms != 50. or cfg.stim_off_ms != 1050.):
            raise ValueError('Historical physical configuration differs')
        yield reg, task, spec, job, inv, physical_sources


def expected_rates(items, k):
    result = np.zeros((20, 30, k), dtype=np.float64)
    for slot, item in enumerate(items):
        if item is None or 'control' not in item:
            raise ValueError('Only twenty actual nominal controls may be read')
        if item['control'] == 'background':
            continue
        rates = np.full(k, 40.)
        if item['control'] == 'preferred':
            rates[:] = 40. * (1. - .256 / (k - 1))
            rates[item['preferred']] = 40. * (1. + .256)
        elif item['control'] != 'equal':
            raise ValueError('Unknown nominal stimulus')
        result[slot] = rates
    return result


def control_data(inv, batch, k):
    prefix = f"human_outputs/batches/batch_{batch['index']:04d}/"
    meta = inv.json(prefix + 'batch.json')
    if (meta['setting'] != batch['setting'] or meta['items'] != batch['items']
            or meta['native_seed'] != 1729 or meta['input_window_ms'] != [50, 1050.]
            or meta['valid_slots'] != list(range(20)) or meta['padded_slots']):
        raise ValueError('Historical schedule, seed or physical slots changed')
    path = inv.get(prefix + 'activity.npz')
    with np.load(path, allow_pickle=False) as source:
        counts, clock = source['pool_counts'].copy(), source['time_ms'].copy()
        tape = source['input_evidence'] * source['gain_hz']
    if (counts.shape != (20, k, 30000)
            or not np.allclose(clock, np.arange(30000) * .1, rtol=0, atol=1e-8)
            or not np.allclose(tape, expected_rates(batch['items'], k), rtol=0, atol=1e-12)):
        raise ValueError('Full-neuron clock, counts or outcome-independent nominal Hz tape differs')
    return counts, clock, bind(path), meta


def audit(registration, output):
    registration, output = Path(registration).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each operating-point audit')
    tick, cpu = time.monotonic(), time.process_time()
    cases = []
    for reg, task, spec, job, inv, sources in load_inputs(registration):
        k = int(task[0])
        for candidate_id in spec['shortlist']:
            candidate = next(c for c in job['native_plan']['candidates'] if c['id'] == candidate_id)
            batches = [b for b in job['native_plan']['batches'] if b['setting']['id'] == candidate_id]
            if len(batches) != 2 or {b['phase'] for b in batches} != {'background_control', 'rotating_control'}:
                raise ValueError('Exact background/rotating nominal-control pair required')
            background = preferred = None
            evidence = []
            for batch in batches:
                counts, clock, path, meta = control_data(inv, batch, k)
                rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
                values = apply_policy(rates, clock, spec['current_readout'], window_ms=1000.)
                if batch['phase'] == 'background_control':
                    background = int(np.count_nonzero(~values['timeout']))
                else:
                    preferred = preferred_response(batch['items'], values['choice'], k)
                evidence.append(dict(batch=batch['index'], phase=batch['phase'], raw=path,
                                     maximum_causal_rate_hz=float(rates.max())))
            cases.append(dict(task=task, historical_candidate_id=candidate_id, circuit=candidate['circuit'],
                current_readout=spec['current_readout'], background_crossings=background,
                preferred_control=preferred, prior_control_supported=background <= 1 and preferred['eligible'],
                controls=evidence, unchanged_physical_core_sources=sources, actual_historical_paths_reused=40,
                old_seed=1729, new_native_paths=0, current_seed_revalidation_required=True,
                current_head_human_score_available=False))
            print(json.dumps(dict(task=task, candidate=candidate_id, background=background,
                                 preferred_accuracy=preferred['preferred_accuracy'],
                                 prior_control_supported=cases[-1]['prior_control_supported'])), flush=True)
    result = dict(schema='historical_nominal_operating_point_transfer_audit_v29',
        status='independent_review_pending', registration=bind(registration), cases=cases,
        historical_paths_reused=sum(c['actual_historical_paths_reused'] for c in cases),
        new_native_paths=0, new_human_fits=0, human_outcomes_read=False, image_trajectories_read=False,
        old_SNN_head_scores_transferred=False, same_controls_not_independent_repetitions=True,
        protected_best_changed=False, human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    answer = audit(args.registration, args.output)
    print(json.dumps(dict(status=answer['status'], supported=sum(c['prior_control_supported'] for c in answer['cases']))))
