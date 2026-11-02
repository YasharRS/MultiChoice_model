"""Independently replay TRAIN selection, then score held human mean endpoints.

No calibration, model selection, threshold search or native sampling occurs in
this reviewer. All original groups and TRAIN human-human margins are retained.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[n] = '1'
import argparse, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.current_R10_fit import split
from behavioral.research.pooled_observation import make_target, score
from tools.fit_input_compression import checked_inputs, select_train, REFERENCE
from tools.review_shared_variability_adaptive import replay_joint, joint_score
from tools.summarize_pooled_human_fit import (METRICS, summarize_records, learn_noimage, predict_noimage,
    metrics_for_prediction, score_curves, ratios)
from tools.summarize_staged_pooled_fit import replay_case, human_intervals, complete_arm, paired_comparison
from tools.kaggle_parallel_vision import write_json


def independent_selection(cases):
    """Independent explicit guard/tie arithmetic; no call to producer selector."""
    base = cases[REFERENCE]; valid = []
    if base.get('status') != 'converged':
        return None
    for name, case in cases.items():
        m = case.get('training', {})
        if (case.get('status') == 'converged' and np.isfinite(m['total'])
                and all(np.isfinite(m[k]) and m[k] <= base['training'][k] + .001 for k in ('choice_jsd', 'accuracy_mae'))):
            valid.append((name, case))
    if not valid:
        return None
    minimum = min(c['training']['total'] for _, c in valid)
    tied = [(name, case) for name, case in valid if case['training']['total'] <= minimum + 1e-12]
    if any(name == REFERENCE for name, _ in tied):
        return REFERENCE
    return min(tied, key=lambda p: ((1-p[1]['specification']['gain_fraction']) + (1-p[1]['specification']['contrast_fraction']),
                                    -p[1]['specification']['contrast_fraction'], p[0]))[0]


def gain_control(chosen, cases):
    if chosen is None or chosen == REFERENCE:
        return chosen
    spec = cases[chosen]['specification']
    if spec['gain_fraction'] == 1.:
        return REFERENCE
    matched = [name for name, case in cases.items() if name != REFERENCE
               and case['specification']['gain_fraction'] == spec['gain_fraction']
               and case['specification']['contrast_fraction'] == 1.]
    if len(matched) != 1:
        raise ValueError('Exact gain-only same-total control required')
    return matched[0]


def figure(task, data, intervals, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source = data['source']; base = source['noimage']['oof']
    if base is None:
        return None
    noises = sorted({r['noise_level'] for r in base['curves']}); x = np.array(noises)*100
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4))
    fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.14, hspace=.47, wspace=.39)
    def values(oof, key, side):
        result = []
        for noise in noises:
            rows = [r for r in oof['curves'] if r['noise_level'] == noise]
            pairs = [(r[side+'_accuracy'] if key == 'accuracy' else r[side][key], r['validation_rows']) for r in rows]
            pairs = [(v, w) for v, w in pairs if v is not None]
            result.append(np.average([v for v, _ in pairs], weights=[w for _, w in pairs]) if pairs else np.nan)
        return np.array(result)
    labels = dict(accuracy='Choice accuracy', DT='Mean decisionTimes (s)', RT='Mean reactionTimes (s)', C='Mean confidence (0–100)')
    for ax, key in zip(axes.ravel()[:4], ('accuracy', 'DT', 'RT', 'C')):
        human = values(base, key, 'human'); ax.plot(x, human, 'ko-', label='Human (20 participants)')
        bands = np.column_stack((intervals[key]['lower'], intervals[key]['upper']))
        ax.fill_between(x, bands[:, 0], bands[:, 1], color='gray', alpha=.18, label='Human 95% interval')
        displayed = [human, bands[:, 0], bands[:, 1]]
        for arm, color, marker, label in (('selected', '#de7824', 's', 'Own-TRAIN selected compression'),
                ('reference', '#247cb0', '^', 'Unchanged reference (R1)'),
                ('gain_control', '#54865d', 'x', 'Selected gain-only control')):
            record = source[arm]['parametric']; oof = record['oof'] if complete_arm(record) else None
            if oof is not None:
                y = values(oof, key, 'model'); displayed.append(y); ax.plot(x, y, marker+'-', color=color, label=label)
        y = values(base, key, 'model'); displayed.append(y); ax.plot(x, y, ':', color='gray', label='No-image TRAIN control')
        if key == 'C' and complete_arm(source['selected']['histogram']):
            y = values(source['selected']['histogram']['oof'], key, 'model'); displayed.append(y)
            ax.plot(x, y, 'D--', color='#8e69ae', label='Selected + histogram')
        all_y = np.concatenate(displayed); all_y = all_y[np.isfinite(all_y)]
        if key == 'accuracy':
            ax.set_ylim(0, 1)
        elif len(all_y):
            lo, hi = float(all_y.min()), float(all_y.max()); pad = max((hi-lo)*.14, 2 if key == 'C' else .025)
            ax.set_ylim(max(0, lo-pad), min(100, hi+pad) if key == 'C' else hi+pad)
        ax.set(xlabel='Gray-pixel noise (%)', ylabel=labels[key], xticks=x); ax.grid(alpha=.2); ax.legend(fontsize=6.5)
    reference_oof = source['selected']['parametric']['oof'] if complete_arm(source['selected']['parametric']) else None
    for ax, side, title in ((axes[1, 1], 'human', 'Human responses'), (axes[1, 2], 'model', 'Selected input → Wang responses')):
        oof = base if side == 'human' else reference_oof
        if oof is None:
            ax.text(.5, .5, 'Incomplete valid predictions', ha='center'); continue
        matrix = np.array(oof[side+'_confusion'])*100
        im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set(yticks=range(len(data['classes'])), yticklabels=data['classes'], xticks=range(len(data['classes'])+2),
               xticklabels=data['classes']+['Tie', 'No choice'], title=title, xlabel='Response', ylabel='True class')
        ax.tick_params(axis='x', labelrotation=30)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=8, color='white' if value > 55 else '#203541')
        fig.colorbar(im, ax=ax, fraction=.035, label='Row percentage')
    fig.suptitle(task[0]+' choices | deterministic sensory-contrast control', y=.98, fontsize=15)
    fig.text(.5, .93, 'Full noisy coverage · source-grouped internal validation · one actual native trajectory per image/setting', ha='center', fontsize=9)
    fig.text(.07, .06, 'Fold-specific TRAIN selection/calibration. Human bands: 200 participant × source bootstraps; native R1 uncertainty is not estimated.', fontsize=8)
    fig.text(.07, .03, 'Neural dynamics remain full Wang. DT / RT / confidence are empirical report predictions; ties/no-choice remain in accuracy.', fontsize=8)
    path = output/(task+'_input_compression_R1.png'); fig.savefig(path, dpi=180); plt.close(fig)
    return str(path)


def review(fits, output):
    fits, output = Path(fits).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each held review; never silently rescore a changed model')
    ledger = read(fits/'outer_ledger.json'); plan = read(ledger['plan_path'])
    if ledger['status'] != 'complete' or sha(ledger['plan_path']) != ledger['plan_sha256']:
        raise ValueError('Both actual TRAIN selection workers must finish first')
    for name, digest in plan['code_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Bound fitting/selection/review code changed')
    for name in ('bank', 'budget_source'):
        if sha(plan[name]) != plan[name+'_sha256']:
            raise ValueError('Bound native bank or carried allowance changed')
    protocol, native, originals, _ = checked_inputs(plan['bank']); people = read_rows(protocol['dataset']['trials_path'])
    output.mkdir(parents=True); tasks = {}; train_proof = []; held_proof = []; selections = []
    for task in ('3class', '4class'):
        attempt = next(a for a in ledger['attempts'] if a['task'] == task)
        if attempt['returncode'] != 0 or sha(attempt['result_path']) != attempt['result_sha256'] or sha(attempt['log_path']) != attempt['log_sha256']:
            raise ValueError('Actual TRAIN result/log changed')
        fitted = read(attempt['result_path']); humans = [r for r in people if r['task'] == task]; k = int(task[0])
        data = dict(classes=protocol['tasks'][task]['classes'], human_rows=len(humans), native_repeats_per_image=1,
                    selected_settings_by_grouping={}, invalid_calibrations=[])
        for grouping in ('source', 'subject'):
            arms = {name: {kind: [] for kind in ('histogram', 'parametric')} for name in ('selected', 'reference', 'gain_control')}
            controls = []; selected = []
            for fold in protocol['tasks'][task]['folds'][grouping]:
                context = next(c for c in fitted['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                original = next(c for c in originals[task]['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                if context['train_signature'] != fold['train_signature'] or context['held_outcomes_used'] or set(context['cases']) != set(native[task]):
                    raise ValueError('Foreign cases or held outcomes entered selection')
                train, held, _, _ = split(humans, native[task][REFERENCE]['rows'], fold, grouping); cases = {}
                for name, item in context['cases'].items():
                    path = Path(item['path']).resolve()
                    if not path.is_relative_to(fits/task) or sha(path) != item['sha256']:
                        raise ValueError('TRAIN observer path/hash changed')
                    case = read(path); cases[name] = case
                    if case['train_signature'] != fold['train_signature'] or case['specification'] != native[task][name]['specification']:
                        raise ValueError('Observer uses another TRAIN group or input setting')
                    if name == REFERENCE and item['sha256'] != original['cases'][REFERENCE]['sha256']:
                        raise ValueError('Original reference was refitted or changed')
                    if case['status'] == 'converged' and case['training'] != case['calibrations']['parametric']['training']:
                        raise ValueError('Selection objective differs from its converged primary calibration')
                    if case['status'] != 'converged':
                        data['invalid_calibrations'].append(dict(grouping=grouping, fold=int(fold['fold']), candidate=name,
                            confidence=None, status=case['status'], error=case.get('error')))
                    _, _, nf, _ = split(humans, native[task][name]['rows'], fold, grouping)
                    for kind, calibration in case['calibrations'].items():
                        if calibration['status'] != 'converged':
                            data['invalid_calibrations'].append(dict(grouping=grouping, fold=int(fold['fold']), candidate=name, confidence=kind, status=calibration['status']))
                            continue
                        proof = replay_case(train, train, nf, nf, dict(calibration=calibration, confidence=kind, validation=calibration['training']), k)
                        total = replay_joint(calibration['training'], fold['norms'])
                        train_proof.append(dict(task=task, grouping=grouping, fold=int(fold['fold']), candidate=name, confidence=kind, total=total, **proof))
                replayed = select_train(cases); chosen = independent_selection(cases)
                if replayed != context['selected'] or replayed['selected'] != chosen:
                    raise ValueError('Independent TRAIN guard/tie/score selection differs')
                selections.append(dict(task=task, grouping=grouping, fold=int(fold['fold']), selected=chosen, held_outcomes_used=False)); selected.append(chosen)
                target = make_target(held, k, norms=fold['norms']); mapping = learn_noimage(train, k)
                prediction = predict_noimage(mapping, [g[0] for g in target.groups]); m = metrics_for_prediction(target, prediction)
                controls.append(dict(status='converged', fold=int(fold['fold']), validation_rows=len(held), metrics=m, ratios=ratios(m, fold),
                    curves=score_curves(target, prediction), native_response_matrix=prediction['matrix'].tolist(), human_response_matrix=target.matrix.tolist(),
                    condition_groups=[list(g) for g in target.groups], human_valid_counts=target.counts))
                points = dict(selected=chosen, reference=REFERENCE, gain_control=gain_control(chosen, cases)); evaluated = {}
                for arm, name in points.items():
                    for kind in ('histogram', 'parametric'):
                        key = name, kind
                        if key in evaluated:
                            arms[arm][kind].append(dict(evaluated[key])); continue
                        record = dict(status='no_valid_candidate', point=name, confidence=kind, fold=int(fold['fold']), validation_rows=len(held))
                        if name is not None:
                            case = cases[name]; calibration = case['calibrations'].get(kind, {})
                            if calibration.get('status') == 'converged':
                                _, _, nf, nv = split(humans, native[task][name]['rows'], fold, grouping)
                                validation = score(target, make_native(nv, k), calibration)
                                proof = replay_case(train, held, nf, nv, dict(calibration=calibration, confidence=kind, validation=validation), k)
                                held_proof.append(dict(task=task, grouping=grouping, fold=int(fold['fold']), candidate=name, confidence=kind, **proof))
                                record.update(validation, status='converged', metrics={m: validation[m] for m in METRICS}, ratios=ratios(validation, fold),
                                    missing_model_groups=max(e['missing_model_groups'] for e in validation['endpoint_errors'].values()))
                            else:
                                record.update(status=calibration.get('status', case['status']), error=calibration.get('error', case.get('error')))
                        evaluated[key] = record; arms[arm][kind].append(record)
            grouped = {name: {kind: summarize_records(records, k) for kind, records in kinds.items()} for name, kinds in arms.items()}
            grouped['noimage'] = summarize_records(controls, k); grouped['comparison'] = {}
            for kind in ('histogram', 'parametric'):
                chosen, ref, control = (grouped[name][kind] for name in ('selected', 'reference', 'gain_control'))
                comparison = paired_comparison(chosen, ref, grouped['noimage']); sm, rm = joint_score(chosen), joint_score(ref)
                comparison.update(selected_joint_score=sm, reference_joint_score=rm, relative_joint_improvement=1-sm/rm if sm is not None and rm else None,
                    no_worse_than_gain_control={m: chosen['metrics']['weighted'][m] <= control['metrics']['weighted'][m]+1e-12 for m in METRICS}
                        if complete_arm(chosen) and complete_arm(control) else None)
                grouped['comparison'][kind] = comparison
            data[grouping] = grouped; data['selected_settings_by_grouping'][grouping] = dict(Counter(str(n) for n in selected))
        data['figure'] = figure(task, data, human_intervals(humans, k), output); tasks[task] = data
    complete = len(selections) == 20 and all(complete_arm(tasks[t][g][a][c]) for t in tasks for g in ('source', 'subject')
        for a in ('selected', 'reference', 'gain_control') for c in ('histogram', 'parametric'))
    result = dict(schema='input_compression_human_R1_comparison_v1', status='complete' if complete else 'partial',
        binding=dict(ledger_path=str(fits/'outer_ledger.json'), ledger_sha256=sha(fits/'outer_ledger.json'), plan_path=ledger['plan_path'], plan_sha256=ledger['plan_sha256']),
        tasks=tasks, independent_selection_review=dict(status='verified', contexts=len(selections), proof=selections),
        independent_TRAIN_review=dict(status='verified', calibrations_replayed=len(train_proof), proof=train_proof),
        independent_arithmetic_review=dict(status='verified' if complete else 'verified_available_only', calibrations_replayed=len(held_proof),
            maximum_absolute_mean_error=max([p['max_absolute_mean_error'] for p in held_proof]+[0.]), proof=held_proof),
        retained_local_fit_seconds=ledger['retained_local_fit_seconds'], code_sha256=sha(__file__), raw_human_values_changed=False,
        source_grouped_primary=True, subject_grouped_reported_separately=True, neural_uncertainty_estimated=False,
        single_locked_model=False, human_fit_accepted=False, goal_complete=False, independent_final_test=False,
        scope='Same20people/task, full540/720presentednoisyimages, TRAIN-only deterministicinputandobserverselection. Exploratory adaptive internalR1, not finalR10.')
    write_json(output/'comparison.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--fits', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); value = review(a.fits, a.output)
    print(json.dumps(dict(status=value['status'], contexts=value['independent_selection_review']['contexts'])))
