"""Independently verify actual urgency rows and own-TRAIN screen arithmetic."""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha, write
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import read_rows, training_signature
from tools.fit_input_compression import checked_inputs
from tools.fit_pooled_observation import read_native


def metrics(target, rows):
    selected = {r['source_id'] for r in target.rows}
    native = make_native([r for r in rows if r['source_id'] in selected], target.k)
    if target.groups != native.groups:
        raise ValueError('Independent own-TRAIN conditions differ')
    good = np.isfinite(target.matrix).all(axis=1); h, m = target.matrix[good], native.matrix[good]
    total = h+m; d = np.zeros_like(h)
    for p in (h, m):
        positive = p > 0
        d[positive] += .5*p[positive]*np.log2(2*p[positive]/total[positive])
    jsd = float(d.sum(axis=1).mean()); labels = np.asarray([g[1] for g in target.groups])[good]
    accuracy = float(np.mean([abs(a[label]-b[label]) for a, b, label in zip(h, m, labels)]))
    return dict(choice_jsd=jsd, accuracy_mae=accuracy, choice_score=(jsd/target.norms['choice_jsd']+accuracy)/2)


def review(bank_path, output):
    bank_path, output = Path(bank_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each independent review')
    bank = read(bank_path); reg = read(bank['registration']['path']); tick = time.monotonic()
    if (bank['status'] != 'own_TRAIN_stability_screen_locked' or bank['new_native_paths'] != 0 or bank['new_fits'] != 0
            or bank['held_outcomes_evaluated'] or bank['producer_sha256'] != sha(ROOT/'tools/screen_collapsing_readout.py')
            or bank['registration']['sha256'] != sha(bank['registration']['path'])
            or bank['readout_sha256'] != sha(ROOT/'behavioral/research/collapsing_readout.py')):
        raise ValueError('Immutable completed actual-spike TRAIN screen required')
    protocol, old, _, _ = checked_inputs(reg['physical_banks']['path']); all_people = read_rows(protocol['dataset']['trials_path'])
    contexts = []; checked_rows = 0; comparisons = 0; maximum_error = 0.; summaries = {}
    for task in ('3class', '4class'):
        k = int(task[0]); points = {}; people = [r for r in all_people if r['task'] == task]
        for name, point in bank['tasks'][task]['points'].items():
            if sha(point['endpoint_path']) != point['endpoint_sha256']:
                raise ValueError('Saved actual-spike view changed')
            rows = read_native(point['endpoint_path']); original = {r['index']: r for r in old[task][point['physical_candidate']]['rows']}
            if len(rows) != len(original) or {r['index'] for r in rows} != set(original):
                raise ValueError('Incomplete or duplicate actual stimulus identities')
            for row in rows:
                previous = original[row['index']]
                changed = {'choice', 'tie', 'timeout', 'L_s', 'gap_hz', 'readout_rule'}
                if any(row[n] != v for n, v in previous.items() if n not in changed):
                    raise ValueError('A physical stimulus, slot, stream, weight or circuit changed')
                if row['readout_rule'] != 'linear_collapse_gated_same_winner' or row['threshold_hz'] != 20. or row['readout_floor_hz'] != 10.:
                    raise ValueError('Unregistered urgency policy')
                if row['choice'] < 0 and (row['L_s'] is not None or row['gap_hz'] is not None or not row['timeout']):
                    raise ValueError('A missing neural response was filled')
            points[name] = rows; checked_rows += len(rows)
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                record = next(c for c in bank['tasks'][task]['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                train = [r for r in people if r[field] in set(fold['train_ids'])]
                if training_signature(train) != record['train_signature'] or record['held_outcomes_used']:
                    raise ValueError('Foreign/held outcomes entered the screening record')
                source_labels = {r['source_id']: int(r['true_label_vision']) for r in train}; blocks = [set() for _ in range(5)]
                for label in range(k):
                    names = sorted([s for s in source_labels if source_labels[s] == label],
                        key=lambda s: hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
                    for j, source in enumerate(names):
                        blocks[j % 5].add(source)
                if record['inner_source_blocks'] != [sorted(b) for b in blocks]:
                    raise ValueError('Inner partition differs or uses another outer fold')
                targets = [make_target(rows, k, norms=fold['norms']) for rows in [train]+[[r for r in train if r['source_id'] in b] for b in blocks]]
                references = [metrics(t, old[task]['unchanged']['rows']) for t in targets]; eligible = []
                for saved in record['candidates']:
                    values = [metrics(t, points[saved['candidate']]) for t in targets]
                    errors = [abs(values[0][n]-saved['metrics'][n]) for n in values[0]]
                    gains = [1-m['choice_score']/r['choice_score'] if r['choice_score'] > 0 else 0. for m, r in zip(values[1:], references[1:])]
                    errors += [abs(a-b) for a, b in zip(gains, saved['inner_source_block_gains'])]
                    error = max(errors); maximum_error = max(maximum_error, error); comparisons += 1
                    if error > 1e-9:
                        raise ValueError('Independent TRAIN choice/gain arithmetic differs')
                    qualifies = sum(g >= .05 for g in gains) >= 3 and all(values[0][n] <= references[0][n]+.001 for n in ('choice_jsd', 'accuracy_mae'))
                    if qualifies != saved['eligible']:
                        raise ValueError('Independent TRAIN eligibility differs')
                    if qualifies:
                        eligible.append(saved)
                minimum = min((c['metrics']['choice_score'] for c in eligible), default=None)
                tied = [c for c in eligible if c['metrics']['choice_score'] <= minimum+1e-12]
                def simplicity(c):
                    p = bank['tasks'][task]['points'][c['candidate']]; s = p['specification']['input']
                    return (int(p['physical_candidate'] != 'unchanged'), 2-s.get('gain_fraction', 1.)-s.get('contrast_fraction', 1.), c['candidate'])
                chosen = min(tied, key=simplicity)['candidate'] if tied else None
                if chosen != record['selected']:
                    raise ValueError('Independent own-TRAIN choice/tie selection differs')
                contexts.append(dict(task=task, grouping=grouping, fold=fold['fold'], selected=chosen, held_outcomes_used=False))
        summaries[task] = {g: sum(c['selected'] is not None for c in contexts if c['task'] == task and c['grouping'] == g) for g in ('source', 'subject')}
    result = dict(schema='independent_collapsing_TRAIN_screen_review_v1', status='verified',
        bank=dict(path=str(bank_path), sha256=sha(bank_path)), contexts=contexts, native_view_rows_checked=checked_rows,
        physical_models_unchanged=True, own_TRAIN_candidate_comparisons=comparisons, maximum_absolute_replay_error=maximum_error,
        eligible_contexts_by_task_and_grouping=summaries, new_native_paths=0, new_fits=0, held_outcomes_evaluated=False,
        source_folds_passing_any_candidate={t: s['source'] for t, s in summaries.items()},
        interpretation='No primary source-TRAIN fold qualifies. Isolated same-image subject-TRAIN nomination is not evidence of improved image generalization; do not promote or spend observation fits on it.',
        human_fit_accepted=False, goal_complete=False, wall_seconds=time.monotonic()-tick, reviewer_sha256=sha(__file__))
    write(output, result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--bank', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); result = review(a.bank, a.output)
    print(json.dumps(dict(status=result['status'], eligible=result['eligible_contexts_by_task_and_grouping'], new_fits=0)))
