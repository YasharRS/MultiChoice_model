"""Own-TRAIN lower-readout test; no new neural paths or unchanged refits.

Screen the three compressed H10 views by choice only, then calibrate at most
one plus the H10 unchanged-input control. Preserve all four old H20 cases.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, json, math, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read, sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows, training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.research.shared_variability_fit import train_cases, selectable
from behavioral.research.case_locked_readout import require_row_policy
from tools.fit_input_compression import checked_inputs as compression_inputs
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json

REFERENCE = 'unchanged'
LOCAL = ROOT.parent/'work/pooled_human_fit_20261101'
REGISTRATION = ROOT/'research/LOWER_READOUT_20261102.json'


def complexity(name, case):
    if name == REFERENCE:
        return (0, 0., name)
    spec = case['specification']; lower = 'input' in spec
    physical = spec['input'] if lower else spec
    gain, contrast = physical.get('gain_fraction', 1.), physical.get('contrast_fraction', 1.)
    return (1 + int(lower), (1-gain)+(1-contrast), name)


def select_train(cases):
    valid = [(n, c) for n, c in cases.items() if selectable(c, cases[REFERENCE])
             and math.isfinite(c['training']['total'])]
    if not valid:
        return dict(status='no_valid_candidate', selected=None, held_outcomes_used=False)
    best = min(c['training']['total'] for _, c in valid)
    name, case = min((p for p in valid if p[1]['training']['total'] <= best+1e-12),
                     key=lambda p: complexity(*p))
    return dict(status='selected_from_own_TRAIN', selected=name, train_signature=case['train_signature'],
        selection_training_score=case['training']['total'], allowed_candidates=sorted(cases),
        choice_guard_tolerance=.001, tie_tolerance=1e-12, held_outcomes_used=False)


def choice_screen(train, native, norms, k, reference):
    """No calibration or held outcome enters this inexpensive pre-screen."""
    target = make_target(train, k, norms=norms); sources = {r['source_id'] for r in train}
    records = []; eligible = []
    for name, entry in native.items():
        if 'physical_candidate' not in entry or entry['physical_candidate'] == REFERENCE:
            continue
        rows = [r for r in entry['rows'] if r['source_id'] in sources]
        model = make_native(rows, k)
        if model.groups != target.groups:
            raise ValueError('Own-TRAIN source/noise/class coverage differs')
        valid = np.isfinite(target.matrix).all(axis=1); h, m = target.matrix[valid], model.matrix[valid]
        labels = np.array([g[1] for g in target.groups])[valid]; mid = .5*(h+m)
        jsd = float(np.mean(np.sum(.5*rel_entr(h, mid)+.5*rel_entr(m, mid), axis=1))/np.log(2))
        accuracy = float(np.mean(np.abs(h[np.arange(len(h)), labels]-m[np.arange(len(m)), labels])))
        allowed = (entry['readout_eligible'] and jsd <= reference['training']['choice_jsd']+.001
                   and accuracy <= reference['training']['accuracy_mae']+.001)
        score = .5*(jsd/norms['choice_jsd']+accuracy)
        record = dict(candidate=name, choice_jsd=jsd, accuracy_mae=accuracy,
            screen_score=score, eligible=bool(allowed), native_paths=len(rows), held_outcomes_used=False)
        records.append(record)
        if allowed:
            eligible.append((record, entry))
    if not eligible:
        chosen = None
    else:
        best = min(p[0]['screen_score'] for p in eligible)
        chosen = min((p for p in eligible if p[0]['screen_score'] <= best+1e-12),
            key=lambda p: complexity(p[0]['candidate'], p[1]))[0]['candidate']
    return dict(chosen=chosen, records=records, training_signature=training_signature(train),
        metric='mean(JSD/TRAINchoiceScale, accuracyMAEfraction)', held_outcomes_used=False)


def checked_inputs(bank_path):
    path = Path(bank_path).resolve(); bank = read(path)
    if (bank['schema'] != 'full_spiking_lower_threshold_views_v1'
            or bank['status'] != 'derived_source_policy_reproduced' or bank['new_neural_paths'] != 0
            or bank['human_outcomes_used'] or bank['human_parameters_fitted']
            or bank['producer_sha256'] != sha(ROOT/'tools/derive_lower_readout_views.py')):
        raise ValueError('Complete actual-spike lower-threshold derivation required')
    for key in ('reference', 'input'):
        if sha(bank[key]['path']) != bank[key]['sha256']:
            raise ValueError('Parent physical native bank changed')
    for name, digest in bank['readout_code_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Causal readout changed after native projection')
    protocol, native, _, _ = compression_inputs(bank['input']['path'])
    old_ledger = read(LOCAL/'input_compression_fit_01/outer_ledger.json')
    if old_ledger['status'] != 'complete':
        raise ValueError('Every original H20 calibration must be complete')
    originals = {}
    for task in ('3class', '4class'):
        attempt = next(a for a in old_ledger['attempts'] if a['task'] == task)
        if attempt['returncode'] != 0 or sha(attempt['result_path']) != attempt['result_sha256']:
            raise ValueError('Completed H20 cases changed')
        originals[task] = read(attempt['result_path'])
        points = bank['tasks'][task]['points']; h = bank['chosen_bounds_from_controls'][task]['chosen_threshold_hz']
        if h not in (10., 15.) or bank['chosen_bounds_from_controls'][task]['human_outcomes_used']:
            raise ValueError('Technical-only control qualification required')
        if len(points) != 4 or {p['physical_candidate'] for p in points.values()} != set(native[task]):
            raise ValueError('All four paired physical inputs require qualified views')
        for name, point in points.items():
            if sha(point['endpoint_path']) != point['endpoint_sha256'] or point['policy']['threshold_hz'] != h:
                raise ValueError('Qualified view identity differs')
            rows = read_native(point['endpoint_path']); source = native[task][point['physical_candidate']]
            expected = {r['index']: r for r in source['rows']}
            if len(rows) != len(expected) or {r['index'] for r in rows} != set(expected):
                raise ValueError('Full stimulus coverage required for every view')
            for row in rows:
                require_row_policy(row, point['policy']); old = expected[row['index']]
                changed = {'choice', 'tie', 'timeout', 'L_s', 'gap_hz', 'threshold_hz'}
                if any(row[key] != value for key, value in old.items() if key not in changed):
                    raise ValueError('Physical image/stream/circuit identity changed in readout view')
            native[task][name] = dict(rows=rows, specification=point['specification'],
                physical_candidate=point['physical_candidate'], readout_eligible=point['readout_eligible'],
                native_proof=dict(path=point['endpoint_path'], sha256=point['endpoint_sha256']))
    return protocol, native, originals, bank


def lower_reference(native):
    matches = [n for n, p in native.items() if p.get('physical_candidate') == REFERENCE]
    if len(matches) != 1:
        raise ValueError('One unchanged-input lower-threshold control required')
    return matches[0]


def worker(plan_path, task):
    plan = read(plan_path); tick = time.monotonic(); deadline = tick+plan['worker_seconds']-2
    output = Path(plan['output'])/task; output.mkdir()
    result = dict(schema='own_TRAIN_lower_readout_task_v1', status='starting', task=task, contexts=[],
                  held_outcomes_evaluated=False, new_native_paths=0, goal_complete=False)
    def progress(fields):
        value = dict(fields, task=task, elapsed_seconds=time.monotonic()-tick,
                     remaining_seconds=max(0, deadline-time.monotonic()))
        write_json(output/'progress.json', value); print('LOWER_READOUT_FIT '+json.dumps(value), flush=True)
    try:
        for name, digest in plan['code_sha256'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('Bound fitting interpretation changed')
        for name in ('bank', 'budget_source', 'registration'):
            if sha(plan[name]) != plan[name+'_sha256']:
                raise ValueError('Registered input or carried budget changed')
        protocol, native, originals, _ = checked_inputs(plan['bank']); k = int(task[0])
        humans = [r for r in read_rows(protocol['dataset']['trials_path']) if r['task'] == task]
        if len(humans) != (10800 if k == 3 else 14400) or len({r['subject_id'] for r in humans}) != 20:
            raise ValueError('Original complete human cohort required')
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train_ids, held_ids = set(fold['train_ids']), set(fold['validation_ids'])
                if train_ids & held_ids or train_ids | held_ids != {r[field] for r in humans}:
                    raise ValueError('Original disjoint source/subject folds required')
                train = [r for r in humans if r[field] in train_ids]
                if training_signature(train) != fold['train_signature']:
                    raise ValueError('Original TRAIN rows changed')
                original = next(c for c in originals[task]['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                folder = output/(grouping+'_'+str(fold['fold'])); folder.mkdir(); old = {}
                for name, item in original['cases'].items():
                    if sha(item['path']) != item['sha256']:
                        raise ValueError('Cached H20 calibration changed')
                    shutil.copyfile(item['path'], folder/(name+'.json')); old[name] = read(item['path'])
                screening = choice_screen(train, native[task], fold['norms'], k, old[REFERENCE])
                allowed = [*old, lower_reference(native[task])]
                if screening['chosen'] is not None:
                    allowed.append(screening['chosen'])
                cases = train_cases(train, {n: native[task][n] for n in allowed}, fold['norms'], k, folder,
                    deadline=deadline, histogram_limit=.35, parametric_limit=1.65, progress=progress)
                context = dict(grouping=grouping, fold=int(fold['fold']), train_signature=fold['train_signature'],
                    screening=screening, selected=select_train(cases), own_allowed_candidates=sorted(allowed),
                    held_outcomes_used=False, old_H20_cases_reused=True,
                    cases={n: dict(path=str(folder/(n+'.json')), sha256=sha(folder/(n+'.json')), status=c['status']) for n, c in cases.items()})
                result['contexts'].append(context); write_json(output/'result.json', result)
        result['status'] = 'own_TRAIN_selection_locked'
    except Exception as exc:
        result.update(status='failed_or_incomplete', error=type(exc).__name__+': '+str(exc))
    result['worker_wall_seconds'] = time.monotonic()-tick; write_json(output/'result.json', result)
    progress(dict(stage='terminal', status=result['status'], contexts=len(result['contexts'])))
    return result


def run(bank_path, budget_source, output):
    bank_path, budget_source, output = [Path(p).resolve() for p in (bank_path, budget_source, output)]
    if output.exists():
        raise FileExistsError('Preserve every numerical attempt; no automatic retry')
    checked_inputs(bank_path); registration = read(REGISTRATION); prior = read(budget_source)
    carried = registration['local_fit']; seconds = carried['worker_seconds']; remaining = prior['retained_local_fit_seconds']
    if (budget_source != Path(carried['budget_source']['path']) or sha(budget_source) != carried['budget_source']['sha256']
            or remaining != carried['retained_before'] or any(v < seconds+35 for v in remaining.values())):
        raise ValueError('Preserve exact carried budget and finalR10reserve')
    claims = ROOT.parent/'work/pooled_fit_budget_claims'; claims.mkdir(exist_ok=True, parents=True)
    claim = claims/(sha(budget_source)+'.json')
    with claim.open('x', encoding='utf-8') as stream:
        json.dump(dict(status='claimed', output=str(output), budget_source_sha256=sha(budget_source)), stream)
    output.mkdir(parents=True)
    code = ('tools/fit_lower_readout.py', 'tools/derive_lower_readout_views.py', 'tools/review_lower_readout.py',
        'behavioral/research/shared_variability_fit.py', 'behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_confidence_support.py', 'behavioral/research/current_R10_fit.py')
    plan = dict(schema='lower_readout_local_TRAIN_fit_plan_v1', output=str(output), worker_seconds=seconds,
        remaining_before_run=remaining, bank=str(bank_path), bank_sha256=sha(bank_path),
        budget_source=str(budget_source), budget_source_sha256=sha(budget_source), registration=str(REGISTRATION),
        registration_sha256=sha(REGISTRATION), code_sha256={n: sha(ROOT/n) for n in code},
        maximum_processes=2, threads_per_process=1, no_held_outcome_fitting=True, new_native_paths=0, goal_complete=False)
    write_json(output/'plan.json', plan)
    def one(task):
        tick = time.monotonic(); log = output/(task+'.log'); error = None
        cmd = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker-plan', str(output/'plan.json'), '--task', task]
        with log.open('w', encoding='utf-8') as stream:
            try:
                code = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=seconds, check=False).returncode
            except subprocess.TimeoutExpired:
                code = -1; error = 'Retained task deadline; no retry'
        elapsed = time.monotonic()-tick; path = output/task/'result.json'; value = read(path) if path.exists() else {}
        return dict(task=task, status=value.get('status', 'no_result'), returncode=code, error=error,
            process_wall_seconds=elapsed, retained_after_run=remaining[task]-elapsed, result_path=str(path),
            result_sha256=sha(path) if path.exists() else None, log_path=str(log), log_sha256=sha(log))
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(one, ('3class', '4class')))
    ledger = dict(schema='own_TRAIN_lower_readout_fit_ledger_v1',
        status='complete' if all(a['returncode'] == 0 and a['status'] == 'own_TRAIN_selection_locked' for a in attempts) else 'incomplete_or_failed',
        plan_path=str(output/'plan.json'), plan_sha256=sha(output/'plan.json'), attempts=attempts,
        retained_local_fit_seconds={a['task']: a['retained_after_run'] for a in attempts}, goal_complete=False)
    write_json(output/'outer_ledger.json', ledger)
    write_json(claim, dict(status='spent', ledger_path=str(output/'outer_ledger.json'), ledger_sha256=sha(output/'outer_ledger.json')))
    return ledger


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--worker-plan', type=Path); p.add_argument('--task', choices=('3class', '4class'))
    for n in ('bank', 'budget-source', 'output'):
        p.add_argument('--'+n, type=Path)
    a = p.parse_args()
    if a.worker_plan:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots', timeout=30):
            value = worker(a.worker_plan, a.task)
    else:
        if any(getattr(a, n) is None for n in ('bank', 'budget_source', 'output')):
            p.error('All registered actual fitting inputs required')
        value = run(a.bank, a.budget_source, a.output)
    print(json.dumps(dict(status=value['status']))); raise SystemExit(0 if value['status'] in ('complete', 'own_TRAIN_selection_locked') else 2)
