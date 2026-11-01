# Separate paired-learning adapter; preserved parent tools/fit_frozen_case_connectors.py SHA256 a1b7ac2459b7ad891a011142ed4149bd8dcae0d40f09e1a6d93794641d731401.
# Separate adapter; immutable parent tools/fit_kernel_connectors.py SHA256
# d62c6eeea00bc3bdbb249b1f8657a90a49cc340957581807c18491ad0216e2ad.
# Kernel equations and nested-fold selection are unchanged.
"""Nested source-grouped visual TRAIN study of causal anchored kernel evidence.

Only visual TRAIN rows enter fitting and selection. This study nominates
a connector for a subsequent full-Wang comparison; it cannot establish a human
fit. Historical linear CV remains a conditional development control.
"""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, write, sha, fingerprint
from bridge.paired_learning_data import load_case
from bridge.cumulative_kernel import (PREFIXES, LAMBDAS, BANDWIDTH_FACTORS, FREQUENCIES,
    training_scale, frequencies, project_prefixes, anchored_features, ridge_grid,
    CumulativeKernelEvidenceModel)
from bridge.evidence import evidence_metrics
from tools.fit_augmented_connectors import source_folds, LEVELS
from tools.cpu_fit_slots import reserve


def group_folds(rows, indices, count, seed=0):
    ids = np.asarray(indices, dtype=int)
    groups = {}
    for i in ids:
        row = rows[i]
        if row['split'] != 'train_augmented':
            raise ValueError('Visual TRAIN only')
        groups.setdefault(row['source_id'], row['label'])
        if groups[row['source_id']] != row['label']:
            raise ValueError('Source labels changed')
    assignment = {}
    rng = np.random.default_rng(seed)
    for c in sorted(set(groups.values())):
        sources = sorted(s for s, label in groups.items() if label == c)
        if len(sources) < count:
            raise ValueError('Too few independent sources for grouped CV')
        for number, index in enumerate(rng.permutation(len(sources))):
            assignment[sources[index]] = number % count
    return np.array([assignment[rows[i]['source_id']] for i in ids]), assignment


def score_prefixes(scores, rows, k):
    scores = np.asarray(scores)
    if scores.shape != (len(rows), len(PREFIXES), k) or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Finite nonnegative aligned prefix scores required')
    labels = np.array([r['label'] for r in rows])
    noise = np.array([r['noise_level'] for r in rows])
    by_noise = {}
    for level in LEVELS:
        mask = noise == level
        by_noise[str(level)] = {}
        for position, prefix in enumerate(PREFIXES):
            record = evidence_metrics(scores[mask, position, None, :], labels[mask], k, 1)
            record.pop('choices')
            by_noise[str(level)][str(prefix)] = record
    return dict(by_noise=by_noise,
        noisy_balanced_accuracy=float(np.mean([by_noise[str(n)]['30']['balanced_accuracy'] for n in LEVELS[1:]])),
        noisy_recall=np.mean([by_noise[str(n)]['30']['recall'] for n in LEVELS[1:]], axis=0).tolist(),
        clean_balanced_accuracy=by_noise['0.0']['30']['balanced_accuracy'])


def choose(candidates):
    """Prefer weakest-class information within one point of the best accuracy."""
    valid = [c for c in candidates if c.get('status') == 'converged']
    if not valid:
        raise ValueError('No converged candidate')
    best = max(c['noisy_balanced_accuracy'] for c in valid)
    close = [c for c in valid if c['noisy_balanced_accuracy'] >= best - .01 - 1e-12]
    return min(close, key=lambda c: (-min(c['noisy_recall']), -c['noisy_balanced_accuracy'],
        c['representation'] != 'global_sum', -c['lambda_value'], c['bandwidth_factor'], c['id']))


def grid():
    return [dict(id=f'g{factor:g}-l{value:g}', bandwidth_factor=factor, lambda_value=value)
        for factor in BANDWIDTH_FACTORS for value in LAMBDAS]


def fit_context(data, train, valid, output, check, protocol_sha):
    """A complete fold keeps sufficient models and predictions for replay."""
    output = Path(output)
    output.mkdir(parents=True)
    train, valid = np.asarray(train, dtype=int), np.asarray(valid, dtype=int)
    rows, k = data['rows'], len(data['classes'])
    train_sources = sorted({rows[i]['source_id'] for i in train})
    valid_sources = sorted({rows[i]['source_id'] for i in valid})
    if set(train_sources) & set(valid_sources):
        raise ValueError('Source leakage across inner or outer TRAIN validation')
    check(detail='training_RMS_and_bandwidth')
    inverse, median = training_scale(data, train)
    omega = frequencies(len(inverse), FREQUENCIES)
    train_projection = project_prefixes(data['matrices']['times'], train, inverse, omega, PREFIXES, check)
    valid_projection = project_prefixes(data['matrices']['times'], valid, inverse, omega, range(1, 31), check) if len(valid) else None
    labels = np.array([rows[i]['label'] for i in train])
    records, weights, predictions = [], [], []
    for factor in BANDWIDTH_FACTORS:
        gamma = factor / median
        check(detail='kernel_Ridge', bandwidth_factor=factor)
        fits = ridge_grid(train_projection, labels, k, gamma, LAMBDAS)
        valid_phi = anchored_features(valid_projection, gamma) if len(valid) else None
        for result in fits:
            value = result['lambda_value']
            record = dict(id=f'g{factor:g}-l{value:g}', status='converged', representation=data['provenance']['representation'],
                bandwidth_factor=factor, lambda_value=value, gamma=gamma,
                relative_residual=result['relative_residual'])
            weights.append(result['weights'])
            if len(valid):
                evidence = np.maximum(valid_phi @ result['weights'], 0.)
                scores = np.cumsum(evidence, axis=1)[:, np.array(PREFIXES) - 1]
                record.update(score_prefixes(scores, [rows[i] for i in valid], k))
                predictions.append(scores)
            records.append(record)
    path = output / 'context.npz'
    np.savez_compressed(path, inverse_rms=inverse, weights=np.stack(weights),
        training_indices=train, validation_indices=valid,
        prefix_scores=np.stack(predictions) if predictions else np.empty((0, 0, 6, k)))
    metadata = dict(schema='anchored_kernel_train_context_v1', status='complete', protocol_sha256=protocol_sha,
        data_provenance=data['provenance'], median_squared_training_distance=median,
        training_rows=len(train), validation_rows=len(valid), training_sources_sha256=fingerprint(train_sources),
        validation_sources_sha256=fingerprint(valid_sources), train_source_count=len(train_sources),
        validation_source_count=len(valid_sources), candidates=records,
        arrays_sha256=sha(path), training_prefixes=PREFIXES, output_bins=30,
        seed=0, frequency_count=FREQUENCIES)
    write(output / 'context.json', metadata)
    return metadata, np.stack(predictions) if predictions else None


def aggregate(contexts):
    records = []
    for position, spec in enumerate(grid()):
        rows = [c['candidates'][position] for c in contexts]
        if any(r['id'] != spec['id'] or r['status'] != 'converged' for r in rows):
            raise ValueError('Incomplete or changed inner grid')
        records.append(dict(spec, status='converged', representation=rows[0]['representation'],
            noisy_balanced_accuracy=float(np.mean([r['noisy_balanced_accuracy'] for r in rows])),
            noisy_recall=np.mean([r['noisy_recall'] for r in rows], axis=0).tolist(),
            clean_balanced_accuracy=float(np.mean([r['clean_balanced_accuracy'] for r in rows]))))
    return records


def run(proof, case, output, seconds=2700):
    audit = read(proof)
    if audit.get('schema') != 'verified_paired_learning_SNN_cases_v1' or audit.get('status') != 'verified' or case not in audit['cases']:
        raise ValueError('Independently verified matched SNN case required')
    task = audit['task']
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve every kernel connector experiment independently')
    if not 0 < seconds <= 2700:
        raise ValueError('Local study cannot exceed45 minutes')
    output.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + seconds
    last_progress = [0.]
    phase = {}

    def check(**detail):
        now = time.monotonic()
        if now >= deadline - 20:
            raise TimeoutError('Kernel TRAIN study budget reached; completed folds preserved')
        if now - last_progress[0] >= 1 or 'detail' in detail:
            value = dict(status='running', phase='nested_visual_train_kernel', task=task,
                elapsed_seconds=now-started, remaining_seconds=deadline-now, **phase, **detail)
            write(output / 'progress.json', value)
            if 'detail' in detail:
                print('KERNEL_TRAIN ' + json.dumps(value), flush=True)
            last_progress[0] = now

    proof_paths = dict(global_sum=Path(proof), regional_sum=Path(proof))
    protocol = dict(schema='nested_causal_kernel_paired_learning_case_v1', registered_at=datetime.now(timezone.utc).isoformat(),
        task=task, case=case, case_identity=audit['cases'][case],
        matched_learning_arms=['original','physical_initial','sg','class_stdp'], learning_rules_biologically_equivalent=False,
        fixed_SNN_conditioned_CV=True, prior_checkpoint_nomination_uses_visual_TRAIN=True,
        generalization_scope='Grouped readout CV conditional on the frozen SNN; not a nested re-estimate of SNN checkpoint learning',
        proofs={name: dict(path=str(path.resolve()), sha256=sha(path)) for name, path in proof_paths.items()},
        source_code=dict(runner=sha(__file__), model=sha(ROOT / 'bridge/cumulative_kernel.py'), loader=sha(ROOT / 'bridge/paired_learning_data.py')),
        seed=0, frequency_count=FREQUENCIES, bandwidth_factors=BANDWIDTH_FACTORS, lambdas=LAMBDAS,
        training_prefixes=PREFIXES, output_bins=30, outer_folds=5, inner_folds=3,
        training_scope='clean_and_noisy_visual_TRAIN_only; all6 derivatives of each source grouped',
        snn_training=False, human_data_used=False, test_features_or_labels_used=False,
        features='cos(sqrt(2gamma)*Omega*x)-1 and sin(sqrt(2gamma)*Omega*x); cumulative first events; TRAIN total RMS; inactive features masked',
        temporal_policy='At bin t use only events1..t; shared nonlinear weights; no intercept; rectify signed scores; preserve30bins',
        objective='Mean squared signed-class-target loss at six TRAIN prefixes plus lambda L2; equal source/noise/prefix weights',
        selection='Max worst-class noisy recall within1percentage point of best noisy balanced accuracy; then BA, global representation, stronger lambda, lower bandwidth factor',
        validation_scope='Nested five-source-fold estimate for this new kernel family; prior activation/profile choices conditional on earlier visual TRAIN development',
        full_refit_nomination='Five-outer-fold grid scores select the final visual-TRAIN mapping; that nomination score is development CV, not an unbiased postselection estimate',
        human_fit_acceptance=False, wang_simulated=False, prior_linear_comparisons='Historical TRAIN estimates are conditional controls, not newly nested refits',
        literature=dict(url='https://proceedings.neurips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf',
            role='Random Fourier feature approximation; zero anchoring and cumulative-spike evidence are our connector hypotheses, not a claimed replication'),
        budget_seconds=seconds, disk_policy='Reuse hash-verified sparse inputs; retain compact models/prefix predictions, no dense feature cache')
    write(output / 'protocol.json', protocol)
    protocol_sha = sha(output / 'protocol.json')
    report = dict(schema=protocol['schema'], status='running', task=task, protocol_sha256=protocol_sha,
        outer_folds=[], snn_training=False, human_fit_acceptance=False, wang_simulated=False)
    try:
        datasets = {}
        for representation, proof in proof_paths.items():
            datasets[representation] = load_case(proof, case, 'train_augmented', representation)
            if datasets[representation]['provenance']['case'] != case:
                raise ValueError('Sensory intervention identity crossed datasets')
        data = datasets['global_sum']
        rows, classes = data['rows'], data['classes']
        k, n = len(classes), len(rows)
        other = datasets['regional_sum']
        for key in ('checkpoint_sha256', 'parameter_sha256', 'threshold', 'profile', 'activation_settings', 'channel_threshold_sha256', 'case', 'input_audit_sha256'):
            if data['provenance'][key] != other['provenance'][key]:
                raise ValueError('Regional/global frozen SNN settings differ')
        keys = lambda r: (r['source_id'], r['label'], r['noise_level'], r['split'])
        if [keys(r) for r in rows] != [keys(r) for r in other['rows']] or other['classes'] != classes:
            raise ValueError('Regional/global sample order or class identity differs')
        # Check all30 bins rather than only image totals before comparing pooling.
        region = other['matrices']['times'].tocoo()
        from scipy.sparse import csr_matrix
        summed = csr_matrix((region.data.astype(np.int64), (region.row, region.col // 9)), shape=data['matrices']['times'].shape)
        if (summed != data['matrices']['times']).nnz:
            raise ValueError('Nine regions no longer sum exactly to global first events')
        del region, summed
        folds, assignment = source_folds(rows, k)
        write(output / 'source_folds.json', dict(source_assignment=assignment, seed=0,
            classes=classes, rows_sha256=fingerprint([keys(r) for r in rows]), noise_derivatives_grouped=True))
        report.update(row_count=n, source_count=len(assignment), classes=classes,
            checkpoint_sha256=data['provenance']['checkpoint_sha256'], parameter_sha256=data['provenance']['parameter_sha256'],
            exact_regional_sum_identity=True)
        oof = {name: np.zeros((n, 6, k)) for name in ('global_sum', 'regional_sum', 'selected')}
        outer_contexts = {name: [] for name in datasets}
        for number in range(5):
            train = np.flatnonzero(folds != number)
            valid = np.flatnonzero(folds == number)
            inner, inner_assignment = group_folds(rows, train, 3)
            write(output / f'outer{number}' / 'inner_sources.json', dict(source_assignment=inner_assignment, seed=0))
            inner_results = {name: [] for name in datasets}
            for name, dataset in datasets.items():
                for part in range(3):
                    phase.update(outer=number, inner=part, representation=name)
                    check(detail='inner_fold_start')
                    context, _ = fit_context(dataset, train[inner != part], train[inner == part],
                        output / f'outer{number}' / f'inner{part}' / name, check, protocol_sha)
                    inner_results[name].append(context)
            all_inner = []
            selected_by_representation = {}
            for name in datasets:
                candidates = aggregate(inner_results[name])
                all_inner.extend(candidates)
                selected_by_representation[name] = choose(candidates)
            selected = choose(all_inner)
            fold_record = dict(fold=number, selected=selected, inner_candidates=all_inner,
                by_representation={}, training_source_count=len(inner_assignment), validation_source_count=len({rows[i]['source_id'] for i in valid}))
            for name, dataset in datasets.items():
                phase.clear()
                phase.update(outer=number, representation=name)
                check(detail='outer_training_refit')
                context, predictions = fit_context(dataset, train, valid, output / f'outer{number}' / 'refit' / name, check, protocol_sha)
                outer_contexts[name].append(context)
                candidate = selected_by_representation[name]
                index = next(i for i, c in enumerate(context['candidates']) if c['id'] == candidate['id'])
                oof[name][valid] = predictions[index]
                fold_record['by_representation'][name] = dict(selected=candidate, metrics=context['candidates'][index])
                if selected['representation'] == name:
                    index = next(i for i, c in enumerate(context['candidates']) if c['id'] == selected['id'])
                    oof['selected'][valid] = predictions[index]
                    fold_record['selected_outer_metrics'] = context['candidates'][index]
            report['outer_folds'].append(fold_record)
            write(output / 'comparison.json', report)
        np.savez_compressed(output / 'outer_predictions.npz', **oof, row_indices=np.arange(n), folds=folds)
        report['nested_metrics'] = {name: score_prefixes(scores, rows, k) for name, scores in oof.items()}
        full_grid = [candidate for contexts in outer_contexts.values() for candidate in aggregate(contexts)]
        nominee = choose(full_grid)
        phase.clear()
        phase.update(representation=nominee['representation'])
        check(detail='full_visual_TRAIN_refit')
        dataset = datasets[nominee['representation']]
        final, _ = fit_context(dataset, np.arange(n), np.array([], dtype=int), output / 'full_refit', check, protocol_sha)
        index = next(i for i, c in enumerate(final['candidates']) if c['id'] == nominee['id'])
        with np.load(output / 'full_refit' / 'context.npz', allow_pickle=False) as a:
            model = CumulativeKernelEvidenceModel(tuple(classes), nominee['representation'], a['inverse_rms'].copy(), a['weights'][index].copy(),
                final['candidates'][index]['gamma'], 1., dict(protocol_sha256=protocol_sha,
                    training_sources_sha256=fingerprint(sorted(assignment)), training_rows=n,
                    provenance=dataset['provenance'], lambda_value=nominee['lambda_value'],
                    bandwidth_factor=nominee['bandwidth_factor'], drive='rectified_causal_cumulative_kernel_scores',
                    human_fit_acceptance=False, test_used_for_selection=False))
        clean = np.array([i for i, r in enumerate(rows) if r['noise_level'] == 0])
        evidence = model.sparse_transform(dataset, clean)
        if not np.isfinite(evidence).all() or any(not np.any(evidence[:, :, c] > 0) for c in range(k)):
            raise ValueError('Missing positive clean TRAIN evidence for a class')
        model.positive_scale95 = float(np.quantile(evidence[evidence > 0], .95))
        path = output / 'model.npz'
        model.save(path)
        reloaded = CumulativeKernelEvidenceModel.load(path)
        np.testing.assert_allclose(reloaded.sparse_transform(dataset, clean[:10]), evidence[:10], rtol=0, atol=0)
        report.update(status='complete', full_grid_development_nomination=nominee, full_grid_development_scores=full_grid,
            model_path=str(path.resolve()), model_sha256=sha(path), metadata_sha256=sha(path.with_suffix('.json')),
            predictions_sha256=sha(output / 'outer_predictions.npz'), positive_clean_TRAIN_scale95=model.positive_scale95,
            eligible_for_next_Wang_comparison=nominee['noisy_balanced_accuracy'] > 1 / k and min(nominee['noisy_recall']) > 0,
            promoted=False, goal_complete=False)
    except TimeoutError as exc:
        report.update(status='partial_budget', error=str(exc))
    except Exception as exc:
        report.update(status='failed_or_incomplete', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - started
        write(output / 'comparison.json', report)
        write(output / 'progress.json', dict(status=report['status'], phase='nested_visual_train_kernel', task=task,
            outer_folds_complete=len(report['outer_folds']), wall_seconds=report['wall_seconds']))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('proof', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--case', choices=('original', 'physical_initial', 'sg', 'class_stdp'), required=True)
    p.add_argument('--seconds', type=float, default=2700)
    a = p.parse_args()
    with reserve(ROOT.parent / 'work/cpu_fit_slots', timeout=2700):
        result = run(a.proof, a.case, a.output, a.seconds)
    print(json.dumps(dict(status=result['status'], task=result['task'], case=a.case, nested_metrics=result.get('nested_metrics', {}))), flush=True)
