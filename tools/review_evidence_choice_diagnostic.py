"""Replay locked TRAIN diagnostic fits, then compare held choices fairly.

The analytic decoder is a localization control, not a fitted Wang circuit.
Actual fixed Wang R10 and TRAIN-only no-image predictions remain separate.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.evidence_choice_diagnostic import probabilities, targets, score, noimage_probabilities
from tools.fit_evidence_choice_diagnostic import load
from tools.kaggle_parallel_vision import write_json

METRICS = ('choice_jsd', 'accuracy_mae', 'per_image_jsd', 'one_hot_brier')


def summarize(records, expected=5):
    valid = [r for r in records if r['status'] == 'valid']; complete = len(valid) == expected
    if not complete:
        return dict(status='incomplete_invalid', valid_folds=len(valid), expected_folds=expected, metrics=None, folds=records, oof=None)
    weights = [r['held']['human_rows'] for r in valid]
    metrics = {n: float(np.average([r['held'][n] for r in valid], weights=weights)) for n in METRICS}
    groups = valid[0]['held']['condition_groups']; curves = []
    for i, group in enumerate(groups):
        records_i = [r['held']['curves'][i] for r in valid]
        if any(r['held']['condition_groups'] != groups for r in valid):
            raise ValueError('Different held condition ordering')
        w = [v['human_rows'] for v in records_i]
        h = np.average([v['human_response'] for v in records_i], axis=0, weights=w)
        m = np.average([v['model_response'] for v in records_i], axis=0, weights=w)
        curves.append(dict(noise_level=group[0], label=group[1], human_rows=sum(w),
            human_response=h.tolist(), model_response=m.tolist(), human_accuracy=float(h[group[1]]), model_accuracy=float(m[group[1]])))
    return dict(status='complete', valid_folds=expected, expected_folds=expected, metrics=metrics, folds=records,
        oof=dict(curves=curves, weighting='Endpoint-valid human counts within condition; outer-fold metrics weighted by held human rows.'),
        original_choice_margin_passes={n: sum(r['margin_passes'][n] for r in valid) for n in ('choice_jsd', 'accuracy_mae')})


def figure(task, data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source = data['source']
    if any(source[n]['status'] != 'complete' for n in ('diagnostic', 'wang_R10', 'noimage')):
        return None
    names = ('diagnostic', 'wang_R10', 'noimage'); labels = ('Analytic evidence decoder', 'Actual Wang R10', 'TRAIN no-image')
    colors = ('#d87925', '#287caf', '#888888'); k = len(data['classes'])
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8)); fig.subplots_adjust(left=.07, right=.98, bottom=.14, top=.87, wspace=.37, hspace=.42)
    curves = source['diagnostic']['oof']['curves']; noises = sorted({r['noise_level'] for r in curves}); x = np.array(noises)*100
    def points(rows, key):
        return [np.average([r[key] for r in rows if r['noise_level'] == n], weights=[r['human_rows'] for r in rows if r['noise_level'] == n]) for n in noises]
    ax = axes[0, 0]; ax.plot(x, points(curves, 'human_accuracy'), 'ko-', label='Human20participants')
    for name, label, color in zip(names, labels, colors):
        ax.plot(x, points(source[name]['oof']['curves'], 'model_accuracy'), 's-', color=color, label=label)
    ax.set(xlabel='Gray-pixel noise (%)', ylabel='Choice accuracy', ylim=(0, 1), xticks=x); ax.grid(alpha=.2); ax.legend(fontsize=7)
    for ax, metric, title in ((axes[0, 1], 'choice_jsd', 'Class × noise response mismatch'), (axes[0, 2], 'per_image_jsd', 'Per-image response mismatch')):
        values = [source[n]['metrics'][metric] for n in names]
        ax.bar(range(3), values, color=colors); ax.set(xticks=range(3), xticklabels=['Diagnostic', 'Wang R10', 'No image'], ylabel='Normalized Jensen–Shannon distance', title=title)
        ax.set_ylim(0, max(values)*1.22 if max(values) else .1); ax.grid(axis='y', alpha=.2)
        for i, value in enumerate(values):
            ax.text(i, value, f'{value:.3f}', ha='center', va='bottom')
    for ax, name, side, title in ((axes[1, 0], 'diagnostic', 'human', 'Human response distribution'),
                                  (axes[1, 1], 'wang_R10', 'model', 'Actual Wang R10 responses'),
                                  (axes[1, 2], 'diagnostic', 'model', 'Analytic probabilities; not Wang decisions')):
        rows = source[name]['oof']['curves']; matrix = np.stack([np.mean([r[side+'_response'] for r in rows if r['label'] == c], axis=0) for c in range(k)])*100
        im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=100, aspect='auto')
        ax.set(title=title, xlabel='Response', ylabel='True class', xticks=range(k+2), xticklabels=data['classes']+['Tie', 'No choice'], yticks=range(k), yticklabels=data['classes'])
        ax.tick_params(axis='x', labelrotation=30)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f'{v:.1f}', va='center', ha='center', fontsize=8, color='white' if v > 55 else '#253d49')
        fig.colorbar(im, ax=ax, fraction=.035, label='Row percentage')
    fig.suptitle(task[0]+' choices | frozen-evidence information diagnostic', y=.98, fontsize=15)
    fig.text(.5, .93, 'Original source-grouped internal validation;20participants; two shared probability weights, not a neural-model replacement', ha='center', fontsize=9)
    fig.text(.07, .06, 'No SNN/Wang parameters changed. Full-window features are retrospective. No uncertainty band or independent-population claim.', fontsize=8)
    fig.text(.07, .03, 'Times/confidence are not fitted here. Real neural ties/no-decisions remain in the Wang reference; analytic probabilities are separately labelled.', fontsize=8)
    path = output/(task+'_evidence_choice_diagnostic.png'); fig.savefig(path, dpi=180); plt.close(fig); return str(path)


def review(fits, output):
    fits, output = Path(fits).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every held diagnostic review')
    ledger = read(fits/'outer_ledger.json'); plan = read(ledger['plan_path'])
    if sha(ledger['plan_path']) != ledger['plan_sha256']:
        raise ValueError('Actual bounded fit plan changed')
    for name, digest in plan['code_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Bound diagnostic interpretation changed')
    for name in ('prepared', 'budget_source', 'registration'):
        if sha(plan[name]) != plan[name+'_sha256']:
            raise ValueError('Bound source/allowance changed')
    existing_path = ROOT.parent/'work/pooled_human_fit_20261101/current_reference_R10_comparison_01/comparison.json'
    existing = read(existing_path); output.mkdir(parents=True); tasks = {}; proofs = []; invalid = []
    for task in ('3class', '4class'):
        attempt = next(a for a in ledger['attempts'] if a['task'] == task)
        if not Path(attempt['result_path']).is_file() or sha(attempt['result_path']) != attempt['result_sha256'] or sha(attempt['log_path']) != attempt['log_sha256']:
            raise ValueError('Actual TRAIN result/log differs')
        fitted = read(attempt['result_path']); protocol, humans, samples, arrays, prepared = load(plan['prepared'], task); k = int(task[0])
        data = dict(classes=prepared['tasks'][task]['classes'], human_rows=len(humans), diagnostic_is_not_Wang=True)
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'; arms = {n: [] for n in ('diagnostic', 'wang_R10', 'noimage')}
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train = [r for r in humans if r[field] in set(fold['train_ids'])]; held = [r for r in humans if r[field] in set(fold['validation_ids'])]
                context = next((c for c in fitted['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold']), None)
                models = dict(wang_R10=arrays['reference'], noimage=noimage_probabilities(train, samples, fold['norms'], k))
                if context and context['calibration']['status'] == 'converged':
                    c = context['calibration']
                    if context['train_signature'] != training_signature(train) or context['train_signature'] != fold['train_signature'] or c['held_outcomes_used']:
                        raise ValueError('Foreign/held TRAIN responses used')
                    theta = np.array(c['weights']); logits = theta[0]*arrays['early']+theta[1]*arrays['full']
                    shifted = logits-logits.max(1, keepdims=True); exp = np.exp(shifted); p = exp/exp.sum(1, keepdims=True)
                    np.testing.assert_allclose(p, probabilities(theta, arrays['early'], arrays['full']), atol=1e-14, rtol=0)
                    ids, counts = targets(train, samples, k); logp = shifted-np.log(exp.sum(1, keepdims=True))
                    loss = float(-np.sum(counts*logp[ids])/counts.sum())
                    np.testing.assert_allclose(loss, c['loss'], atol=1e-12, rtol=0)
                    replay = score(train, samples, p, fold['norms'], k)
                    error = max(abs(replay[n]-context['training_choice_metrics'][n]) for n in METRICS)
                    if error > 1e-12:
                        raise ValueError('Independent TRAIN summary differs')
                    proofs.append(dict(task=task, grouping=grouping, fold=fold['fold'], TRAIN_only=True, loss=loss, maximum_replay_error=error))
                    models['diagnostic'] = p
                else:
                    reason = context['calibration']['status'] if context else 'missing_context'
                    invalid.append(dict(task=task, grouping=grouping, fold=fold['fold'], status=reason))
                    arms['diagnostic'].append(dict(status=reason, fold=fold['fold']))
                for name, p in models.items():
                    path = output/(task+'_'+grouping+'_'+str(fold['fold'])+'_'+name+'.npz')
                    np.savez_compressed(path, probabilities=p)
                    held_metrics = score(held, samples, p, fold['norms'], k)
                    arms[name].append(dict(status='valid', fold=fold['fold'], held=held_metrics,
                        prediction_path=str(path), prediction_sha256=sha(path),
                        margin_passes=dict(choice_jsd=held_metrics['choice_jsd'] <= fold['norms']['choice_jsd'], accuracy_mae=held_metrics['accuracy_mae'] <= fold['accuracy_margin'])))
            grouped = {n: summarize(records) for n, records in arms.items()}; data[grouping] = grouped
            for name, old in (('wang_R10', existing['tasks'][task][grouping]['parametric']), ('noimage', existing['tasks'][task][grouping]['noimage'])):
                for metric in ('choice_jsd', 'accuracy_mae'):
                    np.testing.assert_allclose(grouped[name]['metrics'][metric], old['metrics']['weighted'][metric], atol=1e-12, rtol=0)
            if grouped['diagnostic']['status'] == 'complete':
                m = grouped['diagnostic']['metrics']
                grouped['comparison'] = {name: {n: float(1-m[n]/grouped[name]['metrics'][n]) for n in METRICS} for name in ('wang_R10', 'noimage')}
        data['figure'] = figure(task, data, output); tasks[task] = data
    result = dict(schema='frozen_evidence_human_choice_localization_v1', status='complete' if not invalid and len(proofs) == 20 else 'partial_invalid',
        binding=dict(ledger_path=str(fits/'outer_ledger.json'), ledger_sha256=sha(fits/'outer_ledger.json'), plan_path=ledger['plan_path'], plan_sha256=ledger['plan_sha256']),
        tasks=tasks, independently_replayed_TRAIN_contexts=proofs, invalid_fits=invalid,
        original_Wang_R10_and_noimage_choice_scores_reproduced=True, retained_local_fit_seconds=ledger['retained_local_fit_seconds'],
        actual_Wang_fitted=False, diagnostic_probabilities_not_neural_choices=True, temporal_caveat='Full-window diagnostic evidence is not an input available at an earlier neural decision.',
        SNN_or_connector_retrained=False, human_times_or_confidence_fitted=False, raw_human_values_changed=False,
        new_native_paths=0, new_GPU_jobs=0, independent_final_test=False, human_fit_accepted=False, goal_complete=False,
        interpretation='Conditional information/calibration diagnostic only. A better analytic decoder does not establish a better connected neural model; a poor small decoder does not prove absence of SNN information.',
        existing_R10_comparison=dict(path=str(existing_path), sha256=sha(existing_path)), reviewer_sha256=sha(__file__))
    write_json(output/'comparison.json', result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--fits', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); value = review(a.fits, a.output); print(json.dumps(dict(status=value['status'], new_Wang_fit=False, invalid=len(value['invalid_fits']))))
