"""Replay the registered TRAIN stability gate and score held human endpoints.

No fitting, parameter search, bootstrap or new neural simulation is performed.
The paired physical control uses the selected model's very same observer to
isolate the input contrast; it is not advertised as separately optimized.
"""
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha
from behavioral.pilot.observation import make_native
from behavioral.research.current_R10_fit import split
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target, score
from tools.fit_input_reliability import checked_inputs, REFERENCE
from tools.screen_collapsing_readout import choice_metrics
from tools.review_shared_variability_adaptive import replay_joint, joint_score
from tools.summarize_pooled_human_fit import METRICS, summarize_records, learn_noimage, predict_noimage, metrics_for_prediction, score_curves, ratios
from tools.summarize_staged_pooled_fit import replay_case, complete_arm, paired_comparison
from tools.kaggle_parallel_vision import write_json


def replay_nomination(train, native, norms, k, saved):
    labels = {r['source_id']: r['true_label_vision'] for r in train}; blocks = [set() for _ in range(5)]
    for c in range(k):
        sources = sorted((s for s, label in labels.items() if label == c),
            key=lambda s: hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
        for index, source in enumerate(sources):
            blocks[index % 5].add(source)
    if saved['inner_sources'] != [sorted(b) for b in blocks]:
        raise ValueError('TRAIN stability blocks changed or include foreign sources')
    base = choice_metrics(train, native[REFERENCE]['rows'], norms, k)
    reference_blocks = [choice_metrics([r for r in train if r['source_id'] in b], native[REFERENCE]['rows'], norms, k) for b in blocks]
    eligible = {REFERENCE: base['choice_jsd']}
    for name, entry in native.items():
        recorded = saved['points'][name]
        pooled = choice_metrics(train, entry['rows'], norms, k)
        block_scores = [choice_metrics([r for r in train if r['source_id'] in b], entry['rows'], norms, k) for b in blocks]
        gains = [1-v['choice_jsd']/r['choice_jsd'] if r['choice_jsd'] > 0 else 0. for v, r in zip(block_scores, reference_blocks)]
        allowed = name == REFERENCE or entry['readout_eligible'] and sum(x >= .05 for x in gains) >= 3 and all(pooled[m] <= base[m]+.001 for m in ('choice_jsd', 'accuracy_mae'))
        for metric in pooled:
            np.testing.assert_allclose(pooled[metric], recorded['pooled'][metric], rtol=0, atol=1e-12)
        np.testing.assert_allclose(gains, recorded['improvements'], rtol=0, atol=1e-12)
        if bool(allowed) != recorded['eligible']:
            raise ValueError('Independently replayed TRAIN gate differs')
        if allowed:
            eligible[name] = pooled['choice_jsd']
    minimum = min(eligible.values()); tied = [n for n, v in eligible.items() if v <= minimum+1e-12]
    nominated = REFERENCE if REFERENCE in tied else min(tied)
    if saved['nominee'] != nominated or saved['held_outcomes_used']:
        raise ValueError('Nomination differs from own-TRAIN evidence')
    return nominated


def independent_selection(cases, nominee):
    reference = cases[REFERENCE]
    if reference['status'] != 'converged':
        raise ValueError('Cached native reference observer is not converged')
    if nominee == REFERENCE:
        return REFERENCE
    case = cases[nominee]
    if case['status'] != 'converged':
        return REFERENCE
    improved = (np.isfinite(case['training']['total']) and case['training']['total'] < reference['training']['total']-1e-12
        and all(np.isfinite(case['training'][m]) and case['training'][m] <= reference['training'][m]+.001 for m in ('choice_jsd', 'accuracy_mae')))
    return nominee if improved else REFERENCE


def paired_control(task, selected):
    if selected == REFERENCE:
        return REFERENCE
    pairs = {'ir-cumulative': 'ir-ramp', 'ir-ramp': 'ir-cumulative', 'ir-absolute_trial': 'ir-absolute_mean', 'ir-absolute_mean': 'ir-absolute_trial'}
    return pairs[selected]


def review(fits, output):
    fits, output = Path(fits).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent numerical review')
    ledger = read(fits/'outer_ledger.json'); plan = read(ledger['plan_path'])
    if ledger['status'] != 'complete' or sha(ledger['plan_path']) != ledger['plan_sha256']:
        raise ValueError('Both bounded TRAIN workers must be complete')
    for name, digest in plan['code_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Bound fit/selection/review source changed')
    for name in ('bank', 'budget_source', 'registration_path'):
        digest_key = 'registration_sha256' if name == 'registration_path' else name+'_sha256'
        if sha(plan[name]) != plan[digest_key]:
            raise ValueError('Bound native bank, budget or registration changed')
    protocol, native, originals, _ = checked_inputs(plan['bank']); all_people = read_rows(protocol['dataset']['trials_path'])
    output.mkdir(parents=True); tasks = {}; selections = []; train_proofs = []; held_proofs = []
    for task in ('3class', '4class'):
        attempt = next(a for a in ledger['attempts'] if a['task'] == task)
        if attempt['returncode'] != 0 or sha(attempt['result_path']) != attempt['result_sha256'] or sha(attempt['log_path']) != attempt['log_sha256']:
            raise ValueError('Actual TRAIN result or log changed')
        fitted = read(attempt['result_path']); people = [r for r in all_people if r['task'] == task]; k = int(task[0])
        data = dict(classes=protocol['tasks'][task]['classes'], human_rows=len(people), native_repeats_per_image=1,
            selected_settings_by_grouping={}, invalid_calibrations=[])
        for grouping in ('source', 'subject'):
            arms = {a: {c: [] for c in ('histogram', 'parametric')} for a in ('selected', 'reference', 'same_observer_control')}
            nulls = []; chosen_names = []
            for fold in protocol['tasks'][task]['folds'][grouping]:
                context = next(c for c in fitted['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                original = next(c for c in originals[task]['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                train, held, _, _ = split(people, native[task][REFERENCE]['rows'], fold, grouping)
                if context['train_signature'] != fold['train_signature'] or context['held_outcomes_used']:
                    raise ValueError('Foreign TRAIN context or held outcomes used')
                nominee = replay_nomination(train, native[task], fold['norms'], k, context['nomination'])
                if set(context['cases']) != {REFERENCE, nominee}:
                    raise ValueError('More than the one nominated new observer was fitted')
                cases = {}
                for name, item in context['cases'].items():
                    path = Path(item['path']).resolve()
                    if not path.is_relative_to(fits/task) or sha(path) != item['sha256']:
                        raise ValueError('TRAIN observer path/hash changed')
                    case = read(path); cases[name] = case
                    if case['train_signature'] != fold['train_signature'] or case['specification'] != native[task][name]['specification']:
                        raise ValueError('Observer TRAIN/input identity differs')
                    if name == REFERENCE and item['sha256'] != original['cases'][REFERENCE]['sha256']:
                        raise ValueError('Cached reference was refitted or modified')
                    if case['status'] != 'converged':
                        data['invalid_calibrations'].append(dict(grouping=grouping, fold=fold['fold'], candidate=name, status=case['status'], error=case.get('error')))
                    _, _, nf, _ = split(people, native[task][name]['rows'], fold, grouping)
                    for kind, calibration in case['calibrations'].items():
                        if calibration['status'] != 'converged':
                            continue
                        proof = replay_case(train, train, nf, nf, dict(calibration=calibration, confidence=kind, validation=calibration['training']), k)
                        train_proofs.append(dict(task=task, grouping=grouping, fold=fold['fold'], candidate=name, confidence=kind, total=replay_joint(calibration['training'], fold['norms']), **proof))
                selected = independent_selection(cases, nominee)
                if selected != context['selected']['selected']:
                    raise ValueError('Independent post-calibration selection differs')
                selections.append(dict(task=task, grouping=grouping, fold=fold['fold'], nominated=nominee, selected=selected, held_outcomes_used=False)); chosen_names.append(selected)
                target = make_target(held, k, norms=fold['norms']); mapping = learn_noimage(train, k)
                prediction = predict_noimage(mapping, [g[0] for g in target.groups]); metrics = metrics_for_prediction(target, prediction)
                nulls.append(dict(status='converged', fold=fold['fold'], validation_rows=len(held), metrics=metrics, ratios=ratios(metrics, fold),
                    curves=score_curves(target, prediction), native_response_matrix=prediction['matrix'].tolist(), human_response_matrix=target.matrix.tolist(), condition_groups=[list(g) for g in target.groups], human_valid_counts=target.counts))
                evaluated = {}
                for arm, point, observer in (('selected', selected, selected), ('reference', REFERENCE, REFERENCE), ('same_observer_control', paired_control(task, selected), selected)):
                    for kind in ('histogram', 'parametric'):
                        key = point, observer, kind
                        if key in evaluated:
                            arms[arm][kind].append(dict(evaluated[key])); continue
                        calibration = cases[observer]['calibrations'][kind]
                        if calibration['status'] != 'converged':
                            raise ValueError('Selected/reference report calibration must converge')
                        _, _, nf, nv = split(people, native[task][point]['rows'], fold, grouping)
                        validation = score(target, make_native(nv, k), calibration)
                        if point == observer:
                            proof = replay_case(train, held, nf, nv, dict(calibration=calibration, confidence=kind, validation=validation), k)
                            held_proofs.append(dict(task=task, grouping=grouping, fold=fold['fold'], candidate=point, confidence=kind, **proof))
                        record = dict(validation, status='converged', fold=fold['fold'], validation_rows=len(held), point=point, observer_trained_on=observer,
                            confidence=kind, metrics={m: validation[m] for m in METRICS}, ratios=ratios(validation, fold),
                            missing_model_groups=max(v['missing_model_groups'] for v in validation['endpoint_errors'].values()))
                        evaluated[key] = record; arms[arm][kind].append(record)
            grouped = {a: {c: summarize_records(rows, k) for c, rows in records.items()} for a, records in arms.items()}
            grouped['noimage'] = summarize_records(nulls, k); grouped['comparison'] = {}
            for kind in ('histogram', 'parametric'):
                chosen, reference = grouped['selected'][kind], grouped['reference'][kind]
                comparison = paired_comparison(chosen, reference, grouped['noimage']); a, b = joint_score(chosen), joint_score(reference)
                comparison.update(selected_joint_score=a, reference_joint_score=b, relative_joint_improvement=1-a/b if a is not None and b else None)
                grouped['comparison'][kind] = comparison
            data[grouping] = grouped; data['selected_settings_by_grouping'][grouping] = dict(Counter(chosen_names))
        tasks[task] = data
    complete = len(selections) == 20 and all(complete_arm(tasks[t][g][a][c]) for t in tasks for g in ('source', 'subject') for a in ('selected', 'reference') for c in ('histogram', 'parametric'))
    report = dict(schema='input_reliability_human_R1_comparison_v1', status='complete' if complete else 'partial', tasks=tasks,
        binding=dict(ledger_path=str(fits/'outer_ledger.json'), ledger_sha256=sha(fits/'outer_ledger.json'), plan_path=ledger['plan_path'], plan_sha256=ledger['plan_sha256']),
        independent_selection_review=dict(status='verified', contexts=len(selections), proof=selections),
        independent_TRAIN_review=dict(status='verified', calibrations_replayed=len(train_proofs), proof=train_proofs),
        independent_arithmetic_review=dict(status='verified' if complete else 'verified_available_only', calibrations_replayed=len(held_proofs), maximum_absolute_mean_error=max([p['max_absolute_mean_error'] for p in held_proofs]+[0.]), proof=held_proofs),
        retained_local_fit_seconds=ledger['retained_local_fit_seconds'], raw_human_values_changed=False, independent_final_test=False,
        secondary_control_scope='Paired physical input control with the selected model report mapping unchanged; no control-specific report fitting.',
        source_grouped_primary=True, subject_grouped_reported_separately=True, neural_uncertainty_estimated=False, single_locked_model=False,
        human_fit_accepted=False, goal_complete=False, new_native_repetitions_created_here=0)
    write_json(output/'comparison.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--fits', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); report = review(args.fits, args.output)
    print(json.dumps(dict(status=report['status'], contexts=report['independent_selection_review']['contexts'])))
