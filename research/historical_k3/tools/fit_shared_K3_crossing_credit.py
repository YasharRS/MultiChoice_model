"""One bounded shared weight direction from measured native choice residuals.

This proposes input weights, never a replacement probabilistic choice decoder.
The local grouped association is conditional on the already developed model.
Only a subsequent actual full-circuit comparison can establish improvement.
"""
import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(receipt):
    actual = pin(receipt['path'])
    require(all(actual[key] == value for key, value in receipt.items()), 'Registered input changed')
    return read(receipt['path'])


def save(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def build_residual(samples, target, native_rows, human_rows):
    """Image-matched Horse-minus-Cow residual; undefined outcomes stay zero."""
    import numpy as np
    count = len(samples)
    require(target['images'] == count, 'All target images required')
    lookup = {(row['source_id'], float(row['noise_level'])): i for i, row in enumerate(samples)}
    require(len(lookup) == count, 'Duplicate feature image')
    require(all(target['image_metadata'][str(i)] == [row['source_id'], row['noise_level'], row['label']]
                for i, row in enumerate(samples)), 'Feature/target source-class-noise alignment differs')
    human, support, native = np.zeros(count), np.zeros(count, dtype=int), np.zeros(count)
    seen_human, seen_native, people = set(), set(), set()
    for row in human_rows:
        require(row['task'] == '3class' and row['valid_choice'].lower() == row['valid_DT'].lower() == 'true',
                'Invalid DT3 choice row')
        key = row['source_id'], float(row['noise_level'])
        require(key in lookup, 'Foreign human image')
        i = lookup[key]
        pair = i, row['subject_id']
        choice = int(row['choice_vision'])
        require(pair not in seen_human and choice in (0, 1, 2)
                and int(row['true_label_vision']) == samples[i]['label'], 'Duplicate person/image or wrong class')
        if 'vision_sample_index' in row:
            require(int(row['vision_sample_index']) == i, 'Human original index mismatch')
        seen_human.add(pair)
        people.add(row['subject_id'])
        support[i] += 1
        human[i] += int(choice == 2) - int(choice == 0)
    require(len(seen_human) == target['observations'] and (support > 0).all(), 'Incomplete human support')
    for row in native_rows:
        i = row['index']
        require(i in range(count) and i not in seen_native and row['repeat'] == 0,
                'Only unique actual repeat0 native rows are allowed')
        require([row['source_id'], row['noise_level'], row['label']] == target['image_metadata'][str(i)],
                'Native original image alignment differs')
        choice = row['choice']
        require((choice in (0, 1, 2) and not row['tie'] and not row['timeout'])
                or (choice == -1 and row['tie'] != row['timeout']), 'Invalid native decision state')
        native[i] = int(choice == 2) - int(choice == 0)
        seen_native.add(i)
    require(len(seen_native) == count, 'Missing native images')
    return human / support - native, dict(images=count, human_rows=len(seen_human), people=len(people),
        minimum_rows_per_image=int(support.min()), maximum_rows_per_image=int(support.max()),
        native_paths=len(seen_native), C1_mask_applied_to_choice=False,
        ties_and_timeouts_kept_as_zero_signed_contrast=True)


def run(registration):
    reg = read(registration)
    require(pin(__file__) == reg['source'], 'Fitting source changed after registration')
    require(reg['method']['fixed_class_contrast'] == [-1.0, 0.0, 1.0]
            and reg['method']['training_summary'] == 'actual_reference_crossing_exposure'
            and reg['method']['action_fraction'] == .05, 'One fixed method required')
    for receipt in reg['pins']:
        actual = pin(receipt['path'])
        require(actual['sha256'] == receipt['sha256'], 'Input or helper pin changed')
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    start_cpu, start_wall = time.process_time(), time.monotonic()
    with numerical_slot(state_lock, Path(reg['coordination_root'])):
        import numpy as np
        helper_path = reg['numerical_helper']['path']
        spec = importlib.util.spec_from_file_location('_pinned_original_direction_math', helper_path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        native_review = checked(reg['native_review'])
        require(native_review['status'] == 'passed' and native_review['repeats'] == [0], 'Reviewed actual R1 required')
        bank = checked(native_review['verified_bank'])
        require(bank['schema'] == 'fixed_half_K3_globalgain_verified_native_bank_v1', 'Foreign model bank')
        require(bank['source_identity']['input_identity_sha256'] == reg['base_input_identity'], 'Wrong shared input identity')
        target = checked(bank['target'])
        require(target['classes'] == ['cow', 'dog', 'horse'] and target['observations'] == 10785,
                'Current filtered full-cohort target required')
        records = {record['role']: record for record in bank['records']}
        rows = checked(records['reference']['endpoints'])
        manifest = checked(reg['base_input_manifest'])
        replay = checked(manifest['pins']['replay'])['tasks'][0]
        phi = np.load(replay['feature_array']['path'], allow_pickle=False)
        weights = np.load(manifest['payloads']['candidate_shared_head']['path'], allow_pickle=False)
        frozen = np.load(manifest['payloads']['candidate_DATA_evidence']['path'], allow_pickle=False)
        require(phi.shape == (540, 30, 256) and weights.shape == (256, 3) and frozen.shape == (540, 30, 3),
                'Full float64 feature/head/evidence support required')
        require(all(array.dtype == np.float64 and np.isfinite(array).all() for array in (phi, weights, frozen)),
                'Frozen float64 finite inputs required')
        contrast = manifest['identity']['contrast']

        def evidence(activation):
            positive = np.maximum(activation, 0.)
            return contrast * positive + (1. - contrast) * positive.mean(-1, keepdims=True)

        original = phi @ weights
        require(np.array_equal(evidence(original), frozen), 'Current half-head evidence must replay byte-exactly')
        samples = checked(manifest['pins']['feature_plan'])['features']['samples']
        with Path(target['input_pins']['dataset']['path']).open(encoding='utf-8-sig', newline='') as stream:
            y, coverage = build_residual(samples, target, rows, csv.DictReader(stream))
        require(coverage['people'] == 20 and coverage['images'] == 540, 'Complete cohort required')
        sources = [sample['source_id'] for sample in samples]
        require(len(set(sources)) == 108 and set(collections.Counter(sources).values()) == {5},
                'All five noisy siblings per original source required')
        folds, fold_kind = helper.source_folds(sources, checked(reg['protocol']))
        from tools.shared_K3_crossing_credit_features import crossing_credit_features
        x, q, credit = crossing_credit_features(phi, weights, rows)
        prediction, intercept = np.full(540, np.nan), np.full(540, np.nan)
        coefficients, fold_records = [], []
        for fold in sorted(set(folds)):
            require(time.monotonic() - start_wall < reg['worker_watchdog_seconds'] - 10, 'Fit watchdog reached')
            train, held = folds != fold, folds == fold
            coef, strength = helper.ridge_direction(x[train], y[train])
            normal_residual = (x[train].T @ x[train] + strength * np.eye(256)) @ coef - x[train].T @ y[train]
            require(np.max(np.abs(normal_residual)) <= 1e-8 * max(1., np.max(np.abs(x[train].T @ y[train]))),
                    'Ridge normal equations not satisfied')
            prediction[held] = x[held] @ coef
            intercept[held] = y[train].mean()
            coefficients.append(coef)
            fold_records.append(dict(fold=int(fold), train_images=int(train.sum()), held_images=int(held.sum()),
                train_sources=len(set(np.array(sources)[train])), held_sources=len(set(np.array(sources)[held])),
                ridge_strength=strength, normal_residual_inf=float(np.max(np.abs(normal_residual))),
                held=helper.metrics(y[held], prediction[held]), null=helper.metrics(y[held], np.zeros(held.sum())),
                intercept_only=helper.metrics(y[held], intercept[held])))
        require(np.isfinite(prediction).all() and np.isfinite(intercept).all(), 'Every image needs one grouped prediction')
        metrics = dict(direction=helper.metrics(y, prediction), null=helper.metrics(y, np.zeros(540)),
                       intercept_only=helper.metrics(y, intercept))
        qualified_folds = sum(f['held']['MSE'] + 1e-12 < min(f['null']['MSE'],f['intercept_only']['MSE']) for f in fold_records)
        qualified = (metrics['direction']['MSE'] + 1e-12 < min(metrics['null']['MSE'], metrics['intercept_only']['MSE'])
            and metrics['direction']['MAE'] <= min(metrics['null']['MAE'],metrics['intercept_only']['MAE']) + 1e-12
            and qualified_folds >= reg['method']['minimum_source_folds'])
        out = Path(reg['output'])
        out.mkdir(exist_ok=False)
        np.savez(out / 'private_fit_replay.npz', residual=y, prediction=prediction, intercept=intercept,
                 folds=folds, coefficients=np.asarray(coefficients))
        candidate, fits = None, 5
        if qualified:
            coef, strength = helper.ridge_direction(x, y)
            unprojected_coef = coef.copy()
            coef -= q @ (q.T @ coef)
            b = np.array(reg['method']['fixed_class_contrast'], dtype=np.float64)
            raw_action = (phi @ coef)[:, :, None] * b
            limits = [.05 * float(np.max(np.abs(original[:, :6]))), .05 * float(np.max(np.abs(original)))]
            maxima = [float(np.max(np.abs(raw_action[:, :6]))), float(np.max(np.abs(raw_action)))]
            require(min(*limits, *maxima) > 0, 'No nonzero bounded direction')
            scale = min(1., *(limit / maximum for limit, maximum in zip(limits, maxima)))
            a = scale * coef
            new_weights = weights + a[:, None] * b
            action = phi @ new_weights - original
            actual_maxima = [float(np.max(np.abs(action[:, :6]))), float(np.max(np.abs(action)))]
            require(all(value <= limit * (1. + 1e-10) for value, limit in zip(actual_maxima, limits)), 'Action bound failed')
            require(np.array_equal(new_weights[:, 1], weights[:, 1]), 'Dog pre-rectification head column changed')
            orthogonality = float(np.linalg.norm(weights.T @ a))
            require(orthogonality <= 1e-10 * max(1., np.linalg.norm(weights) * np.linalg.norm(a)), 'Static column-span component')
            new_evidence = evidence(phi @ new_weights)
            require(np.isfinite(new_evidence).all() and (new_evidence >= 0).all(), 'New evidence domain invalid')
            require(np.array_equal(evidence(np.zeros((1, 256)) @ new_weights), np.zeros((1, 3))), 'Nonzero empty-input response')
            future = phi[:1].copy()
            future[:, 10:] = 0.
            require(np.array_equal(evidence(future @ new_weights)[:, :10], new_evidence[:1, :10]), 'Future bins altered prefix output')
            np.save(out / 'candidate_shared_head.npy', new_weights, allow_pickle=False)
            np.save(out / 'candidate_DATA_evidence.npy', new_evidence, allow_pickle=False)
            np.savez(out / 'private_final_fit_replay.npz', unprojected_coef=unprojected_coef, a=a, b=b)
            candidate = dict(head=pin(out / 'candidate_shared_head.npy'), evidence=pin(out / 'candidate_DATA_evidence.npy'),
                final_ridge_strength=strength, scale=scale, action_limits=limits, action_maxima=actual_maxima,
                column_span_orthogonality_norm=orthogonality, zero_input_exact=True, prefix_causality_checked=True,
                nominal_pre_dose_max_Hz=float(np.max(new_evidence * np.exp([0., .05, -.05]))) * manifest['identity']['gain_hz'],
                actual_native_dose_schedule_and_CPU_CUDA_not_yet_verified=True)
            fits += 1
        result = dict(schema='one_K3_shared_crossing_credit_native_residual_direction_fit_v1', status='completed',
            recorded_at=datetime.now(timezone.utc).isoformat(), source=pin(__file__), registration=pin(registration),
            native_review=reg['native_review'], base_input_manifest=reg['base_input_manifest'], coverage=coverage,
            original_half_head_evidence_byte_exact=True, fixed_b=reg['method']['fixed_class_contrast'],
            action_bound_early_bins=6, training_feature_summary=credit, qualified_source_folds=qualified_folds, source_grouped_folds=fold_kind, folds=fold_records,
            conditional_grouped_association=metrics, grouped_proxy_qualified=bool(qualified), candidate=candidate,
            new_fits=fits, private_fit_replay=pin(out / 'private_fit_replay.npz'),
            private_final_fit_replay=pin(out / 'private_final_fit_replay.npz') if qualified else None,
            process_CPU_seconds=time.process_time() - start_cpu, wall_seconds=time.monotonic() - start_wall,
            training_scope='Human choice residuals from same already-developed DT3 cohort, conditional grouped diagnostic; not independent population validation.',
            caveats=['Not a native Jacobian or a predicted native cost improvement.',
                     'Dog weight column stays exact; ReLU and mean-preserving contrast can still alter all three input rates.',
                     'The native tau24 half-head remains exploratory and unqualified.',
                     'One new bounded shared direction; no per-image weights, runtime target access, normalized probabilities or SNN retraining.'],
            next_step='Independent fit replay then exact native packet preflight; only actual full-circuit results can select weights.' if qualified else 'Preserve failed association; no GPU promotion or unchanged repetition.',
            all_prior_costs=reg['prior_costs'], no_API=True, new_native_runs=0, accepted=False, final_identity_locked=False)
        save(out / 'report.json', result)
    print(json.dumps(dict(report=pin(out / 'report.json'), grouped_proxy_qualified=bool(qualified), new_fits=fits)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    run(parser.parse_args().registration)
