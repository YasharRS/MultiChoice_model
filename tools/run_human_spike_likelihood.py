"""Refine the human-trained bridge objective, reusing frozen Ridge warm heads.

No SNN extraction, GPU simulation or held-response evaluation is performed.
Every nonconverged/deadline fit remains invalid and is checkpointed explicitly.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.human_spike_bridge import (LAMBDAS, PREFIXES, ridge_grid,
    evidence, diagnostic_probabilities, choice_summary, qualify)
from behavioral.research.human_spike_likelihood import fit, crossentropy
from tools.run_human_spike_bridge import binding, mean_scores
from tools.kaggle_parallel_vision import write_json

BASE = ROOT.parent/'work/pooled_human_fit_20261101'
REGISTRATION = ROOT/'research/HUMAN_GUIDED_BRIDGE_LIKELIHOOD_20261102.json'


def checked():
    reg = read(REGISTRATION)
    for key in ('authorization', 'parent_registration', 'parent_fitting', 'TRAIN_only_trigger'):
        if binding(reg[key]['path']) != reg[key]:
            raise ValueError('Prerequisite changed: '+key)
    if reg['lambdas'] != list(LAMBDAS) or reg['held_outcomes_used']:
        raise ValueError('Exact prospectively registered learning refinement required')
    if read(reg['TRAIN_only_trigger']['path'])['held_outcomes_read']:
        raise ValueError('Refinement must follow TRAIN-only diagnosis')
    return reg


def worker(plan_path, output):
    plan, output = read(plan_path), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each numerical attempt')
    output.mkdir(parents=True)
    start = time.monotonic(); deadline = start+1200-10
    for name, digest in plan['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Bound numerical source changed')
    if binding(REGISTRATION) != plan['registration']:
        raise ValueError('Bound registration changed')
    f = plan['features']; k = len(f['classes'])
    for key in ('phi', 'clean_phi', 'prior', 'visual_probabilities'):
        if binding(f[key]['path']) != f[key]:
            raise ValueError('Frozen features or prior changed')
    phi = np.load(f['phi']['path'], mmap_mode='r', allow_pickle=False)
    clean = np.load(f['clean_phi']['path'], mmap_mode='r', allow_pickle=False)
    prior = np.load(f['prior']['path'], allow_pickle=False)
    visual_p = np.load(f['visual_probabilities']['path'], allow_pickle=False)
    lengths = np.array(f['lengths_s'])
    labels = np.array([r['label'] for r in f['samples']]); noise = np.array([r['noise_level'] for r in f['samples']])
    result = dict(schema='human_spike_likelihood_TRAIN_heads_v1', task=plan['task'], status='running',
        contexts=[], held_outcomes_evaluated=False, Wang_simulated=False, SNN_retrained=False,
        human_fit_accepted=False, goal_complete=False)
    def progress(**extra):
        if time.monotonic() >= deadline:
            raise TimeoutError('Per-worker save watchdog; no unbounded unchanged fits')
        data = dict(task=plan['task'], phase='human_TRAIN_forward_likelihood', pid=os.getpid(),
            measured_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start,
            remaining_watchdog_seconds=max(0, deadline-time.monotonic()), **extra)
        write_json(output/'progress.json', data)
        print('HUMAN_BRIDGE '+__import__('json').dumps(data), flush=True)
    try:
        for ctx in plan['contexts']:
            progress(context=ctx['name'], contexts_done=len(result['contexts']), phase_detail='start_innerfits')
            if binding(ctx['targets']['path']) != ctx['targets'] or binding(ctx['warm_model']['path']) != ctx['warm_model']:
                raise ValueError('OwnTRAIN supervision or exact warm head changed')
            with np.load(ctx['targets']['path'], allow_pickle=False) as z:
                full, tr, va = z['full'], z['inner_train'], z['inner_valid']
            with np.load(ctx['warm_model']['path'], allow_pickle=False) as z:
                warm = z['inner_weights']; old_full = z['weights']
            values = {a: [] for a in LAMBDAS}; score_rows = {a: [] for a in LAMBDAS}
            trials, weights = [], np.zeros_like(warm)
            baseline = []
            for number in range(3):
                baseline.append(choice_summary(va[number], visual_p, labels, noise))
                for j, alpha in enumerate(LAMBDAS):
                    progress(context=ctx['name'], inner_fold=number, alpha=alpha,
                        contexts_done=len(result['contexts']), phase_detail='bounded_likelihood_fit')
                    record, w = fit(phi, tr[number], prior, warm[number, j], alpha, lengths, seconds=30.)
                    record.update(inner_fold=number, warm_source=ctx['warm_model'])
                    if record['status'] == 'converged':
                        weights[number, j] = w
                        validation = crossentropy(w, phi, va[number], lengths)
                        record['inner_held_crossentropy'] = validation
                        values[alpha].append(validation)
                        p = diagnostic_probabilities(evidence(phi, w), lengths)
                        score_rows[alpha].append(choice_summary(va[number], p, labels, noise))
                    trials.append(record)
                    write_json(output/(ctx['name']+'_attempts.json'), dict(status='partial', trials=trials))
                    np.savez_compressed(output/(ctx['name']+'_inner_checkpoint.npz'), inner_weights=weights)
            eligible = [a for a in LAMBDAS if len(values[a]) == 3]
            if not eligible:
                result['contexts'].append(dict(name=ctx['name'], grouping=ctx['grouping'], fold=ctx['fold'],
                    status='invalid_all_regularizers', attempts=trials, ownTRAIN_gate_qualified=False))
                write_json(output/'result.json', result)
                continue
            errors = {a: float(np.mean(values[a])) for a in eligible}
            best = min(errors.values()); alpha = max(a for a in eligible if errors[a] <= best+1e-12)
            if alpha == ctx['warm_alpha']:
                full_warm = old_full
            else:
                full_warm = ridge_grid(phi[:, np.array(PREFIXES)-1], full, prior, (alpha,))[0]['weights']
            progress(context=ctx['name'], alpha=alpha, contexts_done=len(result['contexts']), phase_detail='final_ownTRAIN_head')
            fitted, w = fit(phi, full, prior, full_warm, alpha, lengths, seconds=30.)
            if fitted['status'] != 'converged':
                result['contexts'].append(dict(name=ctx['name'], grouping=ctx['grouping'], fold=ctx['fold'],
                    status='invalid_final_fit', attempts=trials, final_attempt=fitted, ownTRAIN_gate_qualified=False))
                write_json(output/'result.json', result)
                continue
            clean_e = evidence(clean, w); positive = clean_e[clean_e > 0]
            scale = float(np.quantile(positive, .95)) if len(positive) else 0.
            e = evidence(phi, w)
            maximum = float(max(e.max(), clean_e.max()) * 40*f['native_gain']/scale*.0001) if scale > 0 else None
            new, old = mean_scores(score_rows[alpha]), mean_scores(baseline)
            gate = maximum is not None and qualify(new, old, positive_scale=scale, maximum_step_probability=maximum, k=k)
            model = output/(ctx['name']+'_model.npz')
            np.savez_compressed(model, weights=w, inner_weights=weights, final_warm_weights=full_warm)
            path = output/(ctx['name']+'_evidence.npz')
            np.savez_compressed(path, evidence=e, diagnostic_probabilities=diagnostic_probabilities(e, lengths))
            record = dict(name=ctx['name'], grouping=ctx['grouping'], fold=ctx['fold'], status='converged',
                train_signature=ctx['train_signature'], alpha=alpha, valid_regularizers=eligible,
                inner_held_crossentropy={str(a): v for a, v in errors.items()}, attempts=trials, final_attempt=fitted,
                inner_diagnostic=new, visual_inner_diagnostic=old, ownTRAIN_gate_qualified=bool(gate),
                clean_visual_TRAIN_positive_scale95=scale, maximum_Poisson_step_probability=maximum,
                model=binding(model), evidence=binding(path), feature_plan=binding(plan_path), held_responses_used=False)
            write_json(output/(ctx['name']+'_lock.json'), record)
            result['contexts'].append(record)
            write_json(output/'result.json', result)
        source = [c for c in result['contexts'] if c['grouping'] == 'source']
        all_valid = len(result['contexts']) == 10 and all(c['status'] == 'converged' for c in result['contexts'])
        result.update(status='TRAIN_likelihood_heads_locked' if all_valid else 'incomplete_or_invalid',
            all_contexts_converged=all_valid, source_contexts_qualified=sum(c['ownTRAIN_gate_qualified'] for c in source),
            ready_for_native_preparation=all_valid and sum(c['ownTRAIN_gate_qualified'] for c in source) >= 3)
    except Exception as exc:
        result.update(status='failed_or_incomplete', error=type(exc).__name__+': '+str(exc), ready_for_native_preparation=False)
    result['worker_wall_seconds'] = time.monotonic()-start
    write_json(output/'result.json', result)
    return result


def run(prepared, parent_fitting, output):
    reg = checked()
    prepared, parent_fitting, output = Path(prepared).resolve(), Path(parent_fitting).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Never overwrite a fitting attempt')
    manifest = read(prepared)
    if manifest['status'] != 'prepared' or binding(parent_fitting/'outer_ledger.json') != reg['parent_fitting']:
        raise ValueError('Verified immutable Ridge warm heads required')
    output.mkdir(parents=True)
    controller = dict(schema='human_spike_likelihood_controller_v1', pid=os.getpid(), status='running',
        prepared=binding(prepared), parent_ledger=reg['parent_fitting'], registration=binding(REGISTRATION),
        authorization=reg['authorization'], started_at=datetime.now(timezone.utc).isoformat(), attempts=[],
        new_native_jobs=0, human_fit_accepted=False, goal_complete=False)
    write_json(output/'controller.json', controller)
    code = ('tools/run_human_spike_likelihood.py', 'behavioral/research/human_spike_likelihood.py',
        'behavioral/research/human_spike_bridge.py', 'tools/run_human_spike_bridge.py')
    plans = {}
    for task in ('3class', '4class'):
        original = read(manifest['tasks'][task]['worker_plan']['path'])
        result = read(parent_fitting/task/'result.json')
        if result['status'] != 'TRAIN_heads_locked':
            raise ValueError('All original Ridge heads must be converged and saved')
        for context in original['contexts']:
            old = next(v for v in result['contexts'] if v['name'] == context['name'])
            context.update(warm_model=old['model'], warm_alpha=old['alpha'])
        original.update(source_sha256={n: sha(ROOT/n) for n in code}, registration=binding(REGISTRATION))
        path = output/(task+'_worker_plan.json'); write_json(path, original); plans[task] = path
    def one(task):
        log = output/(task+'.log'); tick = time.monotonic()
        cmd = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker-plan', str(plans[task]), '--output', str(output/task)]
        with log.open('w', encoding='utf-8') as stream:
            try:
                code = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1200, check=False).returncode
            except subprocess.TimeoutExpired:
                code = -1
        path = output/task/'result.json'; value = read(path) if path.exists() else {}
        return dict(task=task, returncode=code, status=value.get('status', 'no_result'),
            process_wall_seconds=time.monotonic()-tick, result=binding(path) if path.exists() else None,
            log=binding(log), ready_for_native_preparation=value.get('ready_for_native_preparation', False))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(one, ('3class', '4class')))
    ledger = dict(schema='human_spike_likelihood_local_cost_v1',
        status='complete' if all(a['returncode'] == 0 and a['status'] == 'TRAIN_likelihood_heads_locked' for a in attempts) else 'incomplete_or_invalid',
        authorization=reg['authorization'], prior_actual_ledger=reg['parent_fitting'], attempts=attempts,
        additional_process_wall_seconds=sum(a['process_wall_seconds'] for a in attempts),
        local_numerical_cap_seconds_per_task=None, all_prior_costs_retained=True,
        human_fit_accepted=False, goal_complete=False)
    write_json(output/'outer_ledger.json', ledger)
    controller.update(status=ledger['status'], attempts=attempts, ledger=binding(output/'outer_ledger.json'))
    write_json(output/'controller.json', controller)
    return ledger


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-plan', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--parent-fitting', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=30):
            result = worker(args.worker_plan, args.output)
    else:
        result = run(args.prepared, args.parent_fitting, args.output)
    print(__import__('json').dumps(dict(status=result['status'], human_fit_accepted=False, goal_complete=False)))
    raise SystemExit(0 if result['status'] in ('complete', 'TRAIN_likelihood_heads_locked') else 2)
