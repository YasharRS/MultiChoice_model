"""Bounded own-TRAIN analytic smoothing control plus independent held review."""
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
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.evidence_choice_diagnostic import targets, score
from behavioral.research.native_probability_control import fit_control, soften
from tools.fit_evidence_choice_diagnostic import load
from tools.review_evidence_choice_diagnostic import summarize
from tools.kaggle_parallel_vision import write_json
LOCAL = ROOT.parent/'work/pooled_human_fit_20261101'
REGISTRATION = ROOT/'research/NATIVE_PROBABILITY_CONTROL_20261102.json'


def validate_plan(plan):
    for path, key in ((plan['prepared'], 'prepared_sha256'), (plan['budget_source'], 'budget_source_sha256'),
                      (REGISTRATION, 'registration_sha256')):
        if sha(path) != plan[key]:
            raise ValueError('Bound control data, budget or registration changed')
    for name, digest in plan['code_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Bound control interpretation changed')


def worker(plan_path, task):
    plan = read(plan_path); out = Path(plan['output'])/task; out.mkdir(); tick = time.monotonic()
    result = dict(status='starting', task=task, contexts=[], held_outcomes_used=False, actual_Wang_fitted=False)
    try:
        validate_plan(plan)
        protocol, humans, samples, arrays, _ = load(plan['prepared'], task); k = int(task[0])
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                if time.monotonic()-tick > plan['worker_seconds']-2:
                    raise TimeoutError('Carried control deadline; no retry')
                train = [r for r in humans if r[field] in set(fold['train_ids'])]
                if training_signature(train) != fold['train_signature']:
                    raise ValueError('Own-TRAIN rows changed')
                ids, counts = targets(train, samples, k)
                fitted = fit_control(arrays['reference'][ids], counts, k)
                result['contexts'].append(dict(grouping=grouping, fold=int(fold['fold']), train_signature=fold['train_signature'], calibration=fitted))
                write_json(out/'result.json', result)
        result['status'] = 'TRAIN_control_locked'
    except Exception as exc:
        result.update(status='failed_or_incomplete', error=type(exc).__name__+': '+str(exc))
    result['worker_wall_seconds'] = time.monotonic()-tick; write_json(out/'result.json', result); return result


def run(prepared, budget_source, output):
    prepared, budget_source, output = [Path(p).resolve() for p in (prepared, budget_source, output)]
    if output.exists():
        raise FileExistsError('Preserve every analytic control fit; no retry')
    reg = read(REGISTRATION); prior = read(budget_source); remaining = prior['retained_local_fit_seconds']; seconds = 30.
    if (sha(prepared) != reg['prepared']['sha256'] or sha(budget_source) != reg['budget_source']['sha256']
            or remaining != reg['retained_before'] or any(v < seconds+35. for v in remaining.values())):
        raise ValueError('Use exact remaining budget and preserve final35sreserve')
    claims = ROOT.parent/'work/pooled_fit_budget_claims'; claims.mkdir(exist_ok=True, parents=True); claim = claims/(sha(budget_source)+'.json')
    with claim.open('x', encoding='utf-8') as stream:
        json.dump(dict(status='claimed', output=str(output)), stream)
    output.mkdir(parents=True)
    code = ('tools/fit_native_probability_control.py', 'behavioral/research/native_probability_control.py',
            'behavioral/research/evidence_choice_diagnostic.py', 'tools/fit_evidence_choice_diagnostic.py', 'tools/review_evidence_choice_diagnostic.py')
    if reg['source_files'] != {n: sha(ROOT/n) for n in code}:
        raise ValueError('Control source does not match its prefit registration')
    plan = dict(output=str(output), prepared=str(prepared), prepared_sha256=sha(prepared), budget_source=str(budget_source),
        budget_source_sha256=sha(budget_source), registration_sha256=sha(REGISTRATION), remaining_before_run=remaining,
        worker_seconds=seconds, code_sha256={n: sha(ROOT/n) for n in code}, maximum_processes=2, threads_per_process=1)
    write_json(output/'plan.json', plan)
    def one(task):
        tick = time.monotonic(); log = output/(task+'.log'); error = None
        with log.open('w', encoding='utf-8') as stream:
            try:
                rc = subprocess.run([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), '--worker-plan', str(output/'plan.json'), '--task', task],
                    stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, timeout=seconds, check=False).returncode
            except subprocess.TimeoutExpired:
                rc = -1; error = 'Carried task deadline; no retry'
        elapsed = time.monotonic()-tick; path = output/task/'result.json'; value = read(path) if path.exists() else {}
        return dict(task=task, status=value.get('status', 'missing_result'), returncode=rc, error=error,
            process_wall_seconds=elapsed, retained_after_run=remaining[task]-elapsed,
            result_path=str(path), result_sha256=sha(path) if path.exists() else None, log_path=str(log), log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(one, ('3class', '4class')))
    result = dict(schema='native_probability_control_ledger_v1', status='complete' if all(a['returncode'] == 0 and a['status'] == 'TRAIN_control_locked' for a in attempts) else 'incomplete_or_failed',
        plan_path=str(output/'plan.json'), plan_sha256=sha(output/'plan.json'), attempts=attempts,
        retained_local_fit_seconds={a['task']: a['retained_after_run'] for a in attempts}, actual_Wang_fitted=False, goal_complete=False)
    write_json(output/'outer_ledger.json', result); write_json(claim, dict(status='spent', ledger_path=str(output/'outer_ledger.json'), ledger_sha256=sha(output/'outer_ledger.json')))
    return result


def review(fits, output):
    fits, output = Path(fits).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent smoothing-control review')
    ledger = read(fits/'outer_ledger.json'); plan = read(ledger['plan_path']); original = read(LOCAL/'evidence_choice_comparison_01/comparison.json')
    if ledger['status'] != 'complete' or sha(ledger['plan_path']) != ledger['plan_sha256']:
        raise ValueError('Both bounded own-TRAIN controls must finish first')
    validate_plan(plan)
    output.mkdir(parents=True); tasks = {}; proofs = []
    for task in ('3class', '4class'):
        attempt = next(a for a in ledger['attempts'] if a['task'] == task)
        if sha(attempt['result_path']) != attempt['result_sha256'] or sha(attempt['log_path']) != attempt['log_sha256']:
            raise ValueError('Actual TRAIN control result/log changed')
        fitted = read(attempt['result_path']); protocol, humans, samples, arrays, _ = load(plan['prepared'], task); k = int(task[0]); data = {}
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'; records = []
            for fold in protocol['tasks'][task]['folds'][grouping]:
                c = next(c for c in fitted['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                train = [r for r in humans if r[field] in set(fold['train_ids'])]; held = [r for r in humans if r[field] in set(fold['validation_ids'])]
                if training_signature(train) != c['train_signature']:
                    raise ValueError('TRAIN context changed')
                ids, counts = targets(train, samples, k); q = arrays['reference'][ids]; weights = counts.sum(1)
                d = np.zeros_like(q); d[:, :k] = q[:, :k].sum(1, keepdims=True)/k-q[:, :k]
                cpad = np.pad(counts, ((0, 0), (0, 2))); denominator = np.einsum('n,nk,nk->', weights, d, d)
                numerator = np.sum(cpad*d)-np.einsum('n,nk,nk->', weights, q, d)
                amount = float(min(1., max(0., numerator/denominator))) if denominator > 0 else 0.
                np.testing.assert_allclose(amount, c['calibration']['amount'], rtol=0, atol=1e-12)
                p = soften(arrays['reference'], amount, k); np.testing.assert_array_equal(p[:, k:], arrays['reference'][:, k:])
                metrics = score(held, samples, p, fold['norms'], k)
                records.append(dict(status='valid', fold=int(fold['fold']), held=metrics,
                    margin_passes=dict(choice_jsd=metrics['choice_jsd'] <= fold['norms']['choice_jsd'], accuracy_mae=metrics['accuracy_mae'] <= fold['accuracy_margin'])))
                proofs.append(dict(task=task, grouping=grouping, fold=fold['fold'], amount=amount, native_ties_and_omissions_unchanged=True))
            summary = summarize(records); data[grouping] = dict(control=summary,
                evidence_diagnostic=original['tasks'][task][grouping]['diagnostic']['metrics'],
                Wang_R10=original['tasks'][task][grouping]['wang_R10']['metrics'],
                comparison_scope='One-parameter closed-form Brier control versus two-weight CE evidence decoder; a conservative calibration falsification, not an equal-objective causal intervention.')
        tasks[task] = data
    result = dict(schema='native_probability_smoothing_control_comparison_v1', status='complete', tasks=tasks,
        independently_replayed_contexts=proofs, actual_Wang_fitted=False, no_native_ties_or_omissions_filled=True,
        binding=dict(ledger_path=str(fits/'outer_ledger.json'), ledger_sha256=sha(fits/'outer_ledger.json')),
        retained_local_fit_seconds=ledger['retained_local_fit_seconds'], new_native_paths=0, new_GPU_jobs=0,
        original_evidence_diagnostic_sha256=sha(LOCAL/'evidence_choice_comparison_01/comparison.json'),
        diagnostic_only=True, human_fit_accepted=False, goal_complete=False)
    write_json(output/'comparison.json', result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--worker-plan', type=Path); p.add_argument('--task', choices=('3class', '4class'))
    p.add_argument('--review', action='store_true'); p.add_argument('--fits', type=Path); p.add_argument('--prepared', type=Path); p.add_argument('--budget-source', type=Path); p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=30):
            result = worker(a.worker_plan, a.task)
    elif a.review:
        result = review(a.fits, a.output)
    else:
        result = run(a.prepared, a.budget_source, a.output)
    print(json.dumps(dict(status=result['status']))); raise SystemExit(0 if result['status'] in ('complete', 'TRAIN_control_locked') else 2)
