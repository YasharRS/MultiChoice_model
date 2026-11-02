"""Own-TRAIN choice-stability nomination before any report-layer fitting.

The five class-balanced source blocks contain no outer-held sources/outcomes.
Native missing responses stay explicit. Only one nominated physical condition
can receive a new observer fit in a context; the exact cached baseline remains.
"""
import math
from tools.screen_collapsing_readout import inner_blocks, choice_metrics

REFERENCE = 'unchanged'


def nominate(train, native, norms, k):
    if REFERENCE not in native or not native[REFERENCE]['readout_eligible']:
        raise ValueError('Eligible exact native reference required')
    blocks = inner_blocks(train, k)
    subsets = [[r for r in train if r['source_id'] in block] for block in blocks]
    base = choice_metrics(train, native[REFERENCE]['rows'], norms, k)
    base_blocks = [choice_metrics(rows, native[REFERENCE]['rows'], norms, k) for rows in subsets]
    points = {REFERENCE: dict(eligible=True, pooled=base, blocks=base_blocks, improvements=[0.]*5, qualifying_blocks=0)}
    for name, entry in native.items():
        if name == REFERENCE:
            continue
        metrics = choice_metrics(train, entry['rows'], norms, k)
        scores = [choice_metrics(rows, entry['rows'], norms, k) for rows in subsets]
        improvements = [1-s['choice_jsd']/b['choice_jsd'] if b['choice_jsd'] > 0 else 0. for s, b in zip(scores, base_blocks)]
        stable = sum(v >= .05 for v in improvements)
        eligible = (entry['readout_eligible'] and stable >= 3 and all(
            math.isfinite(metrics[n]) and metrics[n] <= base[n]+.001 for n in ('choice_jsd', 'accuracy_mae')))
        points[name] = dict(eligible=bool(eligible), pooled=metrics, blocks=scores, improvements=improvements, qualifying_blocks=stable)
    eligible = [name for name, point in points.items() if point['eligible']]
    minimum = min(points[name]['pooled']['choice_jsd'] for name in eligible)
    tied = [name for name in eligible if points[name]['pooled']['choice_jsd'] <= minimum+1e-12]
    chosen = REFERENCE if REFERENCE in tied else min(tied)
    return dict(status='own_TRAIN_choice_nomination', nominee=chosen, points=points,
        inner_sources=[sorted(block) for block in blocks], held_outcomes_used=False,
        criterion='At least5%lower choiceJSD in3/5TRAINsourceblocks; no worse pooled choiceJSD/accuracyMAE within.001; minimum eligible TRAINchoiceJSD; reference wins exact ties.')


def select_after_calibration(cases, nomination):
    reference = cases[REFERENCE]
    if reference['status'] != 'converged':
        raise ValueError('An exact converged cached reference observer is required')
    chosen = nomination['nominee']
    case = cases.get(chosen, {})
    accepted = (case.get('status') == 'converged' and math.isfinite(case['training']['total'])
        and (chosen == REFERENCE or case['training']['total'] < reference['training']['total']-1e-12)
        and all(case['training'][n] <= reference['training'][n]+.001 for n in ('choice_jsd', 'accuracy_mae')))
    selected = chosen if accepted else REFERENCE
    return dict(status='selected_from_own_TRAIN', selected=selected, nominated=chosen,
        train_signature=reference['train_signature'], held_outcomes_used=False,
        new_fit_failed_or_worse=chosen != REFERENCE and not accepted,
        selection_training_score=cases[selected]['training']['total'])
