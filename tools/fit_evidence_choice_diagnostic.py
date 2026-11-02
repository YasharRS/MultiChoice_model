"""Prepare frozen evidence, then bound two own-TRAIN diagnostic workers.

These analytic probability fits do not train SNN/Wang or constitute a connected
neural-model fit. No held responses enter worker optimization.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.evidence_choice_diagnostic import fit, probabilities, score
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.fit_current_R10_human import checked_inputs
from tools.kaggle_parallel_vision import write_json

LOCAL = ROOT.parent/'work/pooled_human_fit_20261101'
REGISTRATION = ROOT/'research/EVIDENCE_CHOICE_DIAGNOSTIC_20261102.json'
RUN = '20261031t201300z-current-r10-20261101t213001z'


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each exact-feature preparation')
    protocol_path = LOCAL/'protocol_01.json'; bank_path = ROOT.parent/'work/kaggle_parallel_vision'/RUN/'verified_01/comparison.json'
    protocol, bank, states = checked_inputs(protocol_path, bank_path)
    jobs_path = Path(read(ROOT/'research/CURRENT_REFERENCE_R10_REGISTRATION_20261101.json')['jobs']['path'])
    jobs = read(jobs_path); output.mkdir(parents=True); tasks = {}
    for task, state in states.items():
        job = next(j for j in jobs['jobs'] if j['tasks'] == [task]); k = int(task[0])
        caproot = bank_path.parent.parent/(task+'_portable/evidence_inputs')
        cap = FrozenCaseEvidenceCapsule(caproot, job['evidence_capsule']['manifest_sha256'], task, job['expected_checkpoint_sha256'][task])
        setting = state['entry']['locked_candidate']; sample = cap.samples['test_noisy']
        raw = cap.arrays['causal-kernel']['test_noisy']; scale = cap.cases['causal-kernel']['positive_scale95']
        normalized = raw/scale
        bounds = (np.rint(np.linspace(50., 50.+setting['window_ms'], 31)/.1)*.1-50.)/1000.
        lengths = np.diff(bounds); full = np.einsum('ntk,t->nk', normalized, lengths)/bounds[-1]
        early = np.einsum('ntk,t->nk', normalized[:, :5], lengths[:5])/bounds[5]
        reference = np.zeros((len(sample), k+2)); counts = np.zeros(len(sample), int)
        for row in state['rows']:
            i = row['index']; s = sample[i]
            if any(row[n] != s[n] for n in ('source_id', 'noise_level', 'label')):
                raise ValueError('Frozen evidence/native stimulus alignment differs')
            np.testing.assert_allclose(full[i]*40.*setting['gain'], row['input_mean_hz'], atol=1e-9, rtol=1e-10)
            column = row['choice'] if row['choice'] >= 0 else k if row['tie'] else k+1
            reference[i, column] += 1; counts[i] += 1
        if not np.all(counts == 10) or len(sample) != 180*k:
            raise ValueError('The actual fixed-model R10 reference must be complete')
        reference /= counts[:, None]; path = output/(task+'.npz')
        np.savez_compressed(path, early=early, full=full, reference=reference,
            source_ids=np.array([s['source_id'] for s in sample]), labels=np.array([s['label'] for s in sample]),
            noise=np.array([s['noise_level'] for s in sample]))
        tasks[task] = dict(path=str(path), sha256=sha(path), classes=list(cap.classes), images=len(sample),
            feature_shape=list(early.shape), source_capsule=str(caproot/'manifest.json'),
            source_capsule_sha256=job['evidence_capsule']['manifest_sha256'], identity=cap.manifest['identity'],
            full_window_ms=setting['window_ms'], early_bins=5, all_bins=30,
            fixed_visual_TRAIN_positive95_scale=scale, reference_native_repeats=10)
    result = dict(schema='frozen_evidence_choice_diagnostic_inputs_v1', status='prepared',
        protocol_path=str(protocol_path), protocol_sha256=sha(protocol_path), native_bank_path=str(bank_path), native_bank_sha256=sha(bank_path),
        tasks=tasks, human_data_included=False, SNN_or_connector_training=False, new_native_paths=0,
        feature_timing='Time-weighted means on actual0.1ms bin boundaries. Full-window evidence is retrospective, not an early causal Wang input.',
        physical_inputs_changed=False, diagnostic_probabilities_not_Wang=True, producer_sha256=sha(__file__))
    write_json(output/'manifest.json', result); return result


def load(prepared, task):
    p = Path(prepared).resolve(); m = read(p)
    if (m['status'] != 'prepared' or m['schema'] != 'frozen_evidence_choice_diagnostic_inputs_v1'
            or sha(m['protocol_path']) != m['protocol_sha256'] or sha(m['native_bank_path']) != m['native_bank_sha256']):
        raise ValueError('Verified original protocol and fixed native reference required')
    item = m['tasks'][task]
    if sha(item['path']) != item['sha256'] or sha(item['source_capsule']) != item['source_capsule_sha256']:
        raise ValueError('Frozen feature/capsule identity changed')
    with np.load(item['path'], allow_pickle=False) as z:
        arrays = {n: z[n].copy() for n in z.files}
    samples = [dict(source_id=str(s), noise_level=float(n), label=int(c)) for s, n, c in zip(arrays['source_ids'], arrays['noise'], arrays['labels'])]
    if len(samples) != 180*int(task[0]) or arrays['early'].shape != arrays['full'].shape or arrays['early'].shape != (len(samples), int(task[0])):
        raise ValueError('Complete class/source/noise feature geometry required')
    protocol = read(m['protocol_path']); humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == task]
    if len(humans) != 20*len(samples) or len({r['subject_id'] for r in humans}) != 20:
        raise ValueError('All original20subjects required')
    return protocol, humans, samples, arrays, m


def worker(plan_path, task):
    plan = read(plan_path); output = Path(plan['output'])/task; output.mkdir(); tick = time.monotonic()
    deadline = tick+plan['worker_seconds']-2
    result = dict(schema='own_TRAIN_frozen_evidence_choice_diagnostic_v1', status='starting', task=task,
        contexts=[], held_outcomes_evaluated=False, actual_Wang_fitted=False, new_native_paths=0, goal_complete=False)
    def progress(**fields):
        value = dict(task=task, stage='analytic_choice_diagnostic_TRAIN_fit', elapsed_seconds=time.monotonic()-tick,
            remaining_seconds=max(0, deadline-time.monotonic()), **fields)
        write_json(output/'progress.json', value); print('EVIDENCE_DIAGNOSTIC '+json.dumps(value), flush=True)
    try:
        for name, digest in plan['code_sha256'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('Bound diagnostic numerical interpretation changed')
        for name in ('prepared', 'budget_source', 'registration'):
            if sha(plan[name]) != plan[name+'_sha256']:
                raise ValueError('Bound input or carried allowance changed')
        protocol, humans, samples, arrays, _ = load(plan['prepared'], task); k = int(task[0])
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train_ids, held_ids = set(fold['train_ids']), set(fold['validation_ids'])
                if train_ids & held_ids or train_ids | held_ids != {r[field] for r in humans}:
                    raise ValueError('Original disjoint grouped folds required')
                train = [r for r in humans if r[field] in train_ids]
                if training_signature(train) != fold['train_signature']:
                    raise ValueError('Own-TRAIN target rows changed')
                progress(grouping=grouping, fold=fold['fold'], phase='two_shared_weight_calibration')
                fitted = fit(train, samples, arrays['early'], arrays['full'], k, deadline=deadline)
                context = dict(grouping=grouping, fold=int(fold['fold']), train_signature=fold['train_signature'], calibration=fitted)
                if fitted['status'] == 'converged':
                    p = probabilities(fitted['weights'], arrays['early'], arrays['full'])
                    context['training_choice_metrics'] = score(train, samples, p, fold['norms'], k)
                result['contexts'].append(context); write_json(output/'result.json', result)
        result['status'] = 'TRAIN_diagnostic_locked' if all(c['calibration']['status'] == 'converged' for c in result['contexts']) else 'invalid_calibrations'
    except Exception as exc:
        result.update(status='failed_or_incomplete', error=type(exc).__name__+': '+str(exc))
    result['worker_wall_seconds'] = time.monotonic()-tick; write_json(output/'result.json', result)
    progress(phase='terminal', status=result['status'], contexts=len(result['contexts'])); return result


def run(prepared, budget_source, output):
    prepared, budget_source, output = [Path(p).resolve() for p in (prepared, budget_source, output)]
    if output.exists():
        raise FileExistsError('Preserve each actual diagnostic fit; no automatic retry')
    for task in ('3class', '4class'):
        load(prepared, task)
    reg = read(REGISTRATION); prior = read(budget_source); remaining = prior['retained_local_fit_seconds']; seconds = 35.
    if (sha(prepared) != reg['prepared']['sha256'] or sha(budget_source) != reg['budget_source']['sha256']
            or remaining != reg['retained_before'] or any(v < seconds+35. for v in remaining.values())):
        raise ValueError('Exact carried budget and final35sreserve required')
    claims = ROOT.parent/'work/pooled_fit_budget_claims'; claims.mkdir(exist_ok=True, parents=True); claim = claims/(sha(budget_source)+'.json')
    with claim.open('x', encoding='utf-8') as stream:
        json.dump(dict(status='claimed', output=str(output), budget_source_sha256=sha(budget_source)), stream)
    output.mkdir(parents=True)
    code = ('tools/fit_evidence_choice_diagnostic.py', 'tools/review_evidence_choice_diagnostic.py',
        'behavioral/research/evidence_choice_diagnostic.py', 'behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_protocol.py', 'behavioral/pilot/observation.py')
    plan = dict(schema='bounded_evidence_choice_diagnostic_fit_plan_v1', output=str(output), worker_seconds=seconds,
        remaining_before_run=remaining, prepared=str(prepared), prepared_sha256=sha(prepared),
        budget_source=str(budget_source), budget_source_sha256=sha(budget_source), registration=str(REGISTRATION),
        registration_sha256=sha(REGISTRATION), code_sha256={n: sha(ROOT/n) for n in code},
        maximum_processes=2, threads_per_process=1, optimization_is_not_neural_likelihood=True, goal_complete=False)
    write_json(output/'plan.json', plan)
    def one(task):
        tick = time.monotonic(); log = output/(task+'.log'); error = None
        command = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker-plan', str(output/'plan.json'), '--task', task]
        with log.open('w', encoding='utf-8') as stream:
            try:
                code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=seconds, check=False).returncode
            except subprocess.TimeoutExpired:
                code = -1; error = 'Retained diagnostic deadline; no retry'
        elapsed = time.monotonic()-tick; path = output/task/'result.json'; value = read(path) if path.exists() else {}
        return dict(task=task, status=value.get('status', 'no_result'), returncode=code, error=error,
            process_wall_seconds=elapsed, retained_after_run=remaining[task]-elapsed,
            result_path=str(path), result_sha256=sha(path) if path.exists() else None, log_path=str(log), log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(one, ('3class', '4class')))
    result = dict(schema='bounded_evidence_choice_diagnostic_ledger_v1',
        status='complete' if all(a['returncode'] == 0 and a['status'] == 'TRAIN_diagnostic_locked' for a in attempts) else 'incomplete_or_failed',
        plan_path=str(output/'plan.json'), plan_sha256=sha(output/'plan.json'), attempts=attempts,
        retained_local_fit_seconds={a['task']: a['retained_after_run'] for a in attempts}, actual_Wang_fitted=False, goal_complete=False)
    write_json(output/'outer_ledger.json', result)
    write_json(claim, dict(status='spent', ledger_path=str(output/'outer_ledger.json'), ledger_sha256=sha(output/'outer_ledger.json')))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--prepare', action='store_true'); p.add_argument('--worker-plan', type=Path)
    p.add_argument('--task', choices=('3class', '4class')); p.add_argument('--prepared', type=Path); p.add_argument('--budget-source', type=Path); p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.prepare:
        value = prepare(a.output)
    elif a.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=30):
            value = worker(a.worker_plan, a.task)
    else:
        value = run(a.prepared, a.budget_source, a.output)
    print(json.dumps(dict(status=value['status']))); raise SystemExit(0 if value['status'] in ('prepared', 'complete', 'TRAIN_diagnostic_locked') else 2)
