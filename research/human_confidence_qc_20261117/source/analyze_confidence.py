"""Audit confidence validity and compare two frozen DT-exclusion policies.

Reads private rows locally; emits aggregate results only. Does not fit a model,
change any endpoint, choose an exclusion threshold, or launch a simulation.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

BASE = Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making')
sys.path.insert(0, str(BASE / 'Multichoice_goal38_restart'))
from behavioral.research import pooled_protocol as pp


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    path = Path(path)
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path.resolve()), sha256=sha, bytes=path.stat().st_size)


def checked(record):
    result = pin(record['path'])
    if result['sha256'] != record['sha256']:
        raise ValueError('Input hash differs: ' + record['path'])
    return Path(record['path'])


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True,
                        help='Parent of the two sealed preprocessing folders')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'report.json').exists():
        raise FileExistsError('Use a fresh directory; existing evidence is immutable')
    wall, cpu = time.perf_counter(), time.process_time()
    whole_folder = args.input_root / 'human_whole_trial_20261117_01'
    dt_folder = args.input_root / 'human_preprocessing_20261117_01'
    whole_path = whole_folder / 'report.json'
    whole = read(whole_path)
    prior = read(checked(whole['prior_comparison']))
    review_path = whole_folder / 'independent_review.json'
    review = read(review_path)
    if review['status'] != 'passed' or review['report_sha256'] != pin(whole_path)['sha256']:
        raise ValueError('Whole-trial report has no matching independent verification')
    raw_path = checked(whole['source'])
    if pin(raw_path)['sha256'] != '590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45':
        raise ValueError('Expected the verified original behavioral source')
    whole_csv = checked(whole['retained_dataset'])
    dt_csv = dt_folder / 'trials_with_qc_masks.csv'
    if pin(dt_csv)['sha256'] != '46d0f4418550ba3d695216bef01d20040e35b2a40c39b2bd621d48d57b6f616b':
        raise ValueError('DT-only dataset changed')
    rows = {name: pp.read_rows(path) for name, path in
            [('raw', raw_path), ('DT_only', dt_csv), ('whole_trial', whole_csv)]}
    if len(rows['raw']) != 25200 or len(rows['whole_trial']) != 25109:
        raise ValueError('Unexpected support')
    raw = rows['raw']
    if len({r['trial_id'] for r in raw}) != len(raw):
        raise ValueError('Duplicate trial identities')
    if len(rows['DT_only']) != len(raw):
        raise ValueError('DT-only policy removed rows')
    fields = ('trial_id', 'confidence_0_100', 'valid_C', 'subject_id',
              'source_id', 'true_label_vision', 'noise_level', 'choice_vision')
    if any(any(a[f] != b[f] for f in fields) for a, b in zip(raw, rows['DT_only'])):
        raise ValueError('DT-only policy changed confidence, choice, or alignment')
    qc = dict(nonfinite=0, outside_0_100=0, invalid_C_flag=0,
              invalid_source_context=0, unmatched_visual_identity=0)
    for r in raw:
        c = r['confidence_0_100']
        qc['nonfinite'] += int(not np.isfinite(c))
        qc['outside_0_100'] += int(np.isfinite(c) and not 0 <= c <= 100)
        qc['invalid_C_flag'] += int(not r['valid_C'])
        qc['invalid_source_context'] += int(r['source_context_valid'] != 'True')
        qc['unmatched_visual_identity'] += int(r['vision_match_status'] != 'matched')
    # Current source has no invalid C. Refuse silent exclusion or imputation.
    if any(qc.values()):
        raise ValueError('New confidence validity issue requires an explicit reviewed branch')
    mapping_path = BASE / 'work/final_wang_full_corpus_20261116/additive_DT_C_registration_02.json'
    if pin(mapping_path)['sha256'] != '42a05859658ef5b5d9dc13048e08b05ca2aab703ea0904f6364730986f1a15da':
        raise ValueError('Confidence registration changed')
    registration = read(mapping_path)
    previous_registration = read(checked(registration['fixed_registration']))
    tasks = {}
    for task, info in whole['tasks'].items():
        k = len(info['classes'])
        native_path = checked(info['native_condition_source'])
        measured = read(native_path)['measured_reports']
        matches = [r for r in measured if r.get('parameters') == info['model']['parameters']
                   and r.get('repeat_ids') == [0, 1, 2] and r.get('actual_native_objective')
                   and r.get('complete_coverage') and r.get('native_controls_eligible')]
        if len(matches) != 1:
            raise ValueError('Expected exactly one matching eligible native R3 report')
        native = matches[0]
        calibration = registration['tasks'][task]['confidence_calibration']
        if calibration != previous_registration['tasks'][task]['calibration']['C']:
            raise ValueError('Locked reference confidence map differs')
        if calibration['kind'] != 'bounded_sigmoid_gap_parametric':
            raise ValueError('Unexpected confidence observation model')
        model_C = {}
        for arm in ('candidate', 'reference'):
            conditions = {(r['label'], r['noise_level']): r for r in native['arms'][arm]['conditions']}
            model_C[arm] = np.asarray([[conditions[c, n]['model']['C'] for n in pp.NOISES]
                                       for c in range(k)])
        variants = {}
        for variant, dataset in rows.items():
            part = [r for r in dataset if r['task'] == task]
            grid = pp.make_grid(part, k)
            summary = pp.grid_summary(grid)
            human_C = summary['C'].reshape(5, k).T
            margin = info['variants'][variant]['margins']['C']
            if variant == 'whole_trial':
                np.testing.assert_allclose(human_C, info['variants'][variant]['human_confidence'], atol=1e-12, rtol=0)
            metrics = {}
            for arm, values in model_C.items():
                error = float(np.mean(np.abs(values - human_C)))
                if variant == 'whole_trial':
                    np.testing.assert_allclose(error, info['variants'][variant]['metrics'][arm]['C_mean_mae'], atol=1e-12, rtol=0)
                if variant == 'raw':
                    old = native['arms'][arm]['conditions']
                    legacy = {(r['label'], r['noise_level']): r['human']['C'] for r in old}
                    np.testing.assert_allclose(human_C, [[legacy[c, n] for n in pp.NOISES] for c in range(k)], atol=2e-12, rtol=0)
                metrics[arm] = dict(C_mean_MAE_0_100=error, error_over_C_margin=error/margin,
                                    mean_confidence_within_margin=error <= margin)
            values = np.asarray([r['confidence_0_100'] for r in part])
            variants[variant] = dict(observations=len(part), subjects=len(grid['subjects']),
                images=len({r['vision_sample_index'] for r in part}), human_C=human_C.tolist(),
                human_C_pooled=human_C.mean(0).tolist(), C_human_human_margin=margin,
                metrics=metrics, confidence_distribution=dict(min=float(values.min()),
                    max=float(values.max()), mean=float(values.mean()),
                    exact_zero_count=int(np.count_nonzero(values == 0)),
                    exact_100_count=int(np.count_nonzero(values == 100))))
        np.testing.assert_array_equal(variants['raw']['human_C'], variants['DT_only']['human_C'])
        assert variants['raw']['metrics'] == variants['DT_only']['metrics']
        shift = np.asarray(variants['whole_trial']['human_C']) - np.asarray(variants['raw']['human_C'])
        tasks[task] = dict(name=info['name'], classes=info['classes'], native_model=info['model'],
            native_report=pin(native_path), actual_repeat_ids=[0, 1, 2],
            selection_scope='Previously frozen native candidate chosen on accuracy with DT feasibility; not selected on this confidence comparison',
            confidence_map=dict(kind=calibration['kind'], theta=calibration['theta'],
                quadrature_points=calibration['observation_quadrature_points'], unchanged=True),
            model_C={arm: values.tolist() for arm, values in model_C.items()}, variants=variants,
            whole_trial_human_C_mean_absolute_shift=float(np.mean(np.abs(shift))),
            whole_trial_human_C_max_absolute_shift=float(np.max(np.abs(shift))))
    report = dict(schema='confidence_endpoint_QC_and_fixed_native_comparison_v1',
        code=pin(__file__), source=pin(raw_path), DT_only_dataset=pin(dt_csv),
        whole_trial_dataset=pin(whole_csv), prior_DT_report=pin(checked(whole['prior_comparison'])),
        prior_whole_trial_report=pin(whole_path), prior_whole_trial_review=pin(review_path),
        confidence_registration=pin(mapping_path), pooled_protocol_code=pin(Path(pp.__file__)),
        source_observations=len(raw), QC=qc, newly_excluded_confidence_observations=0,
        raw_and_DT_only_confidence_exactly_equal=True, new_native_runs=0,
        new_model_fits=0, new_confidence_mapping_fits=0, tasks=tasks,
        policy=dict(primary='Preserve valid confidence with endpoint-specific masks',
            invalid_only=['missing/nonfinite', 'outside documented legal instrument range',
                          'independently documented acquisition or identity error'],
            preserve=['legal extreme ratings', 'incorrect choices', 'between-person disagreement',
                      'confidence from a DT-flagged trial unless the whole trial is independently invalid'],
            prohibited_automatic_actions=['model-residual-based rejection', 'imputation',
                'winsorization', 'per-person normalization to improve fit', 'discarding high-variance images as primary QC'],
            numeric_confidence_primary=True, optional_coarse_bins='Secondary only, shared and fixed before comparison',
            histogram_matching='Model observation calibration, not human-data cleaning'),
        interpretation=['Whole-trial deletion is a sensitivity branch, not an adopted primary confidence exclusion.',
            'Passing a class-by-noise mean confidence margin does not establish full model acceptance, image-level concordance or metacognitive sensitivity.',
            'Results use three actual native repeats and the same frozen confidence map; no choice decoder was fitted.'],
        process_seconds=time.process_time()-cpu, elapsed_seconds=time.perf_counter()-wall)
    save(out / 'report.json', report)
    print(json.dumps(dict(status='complete', observations=len(raw), QC=qc,
        candidate_C_MAE={t: {v: z['metrics']['candidate']['C_mean_MAE_0_100']
            for v, z in x['variants'].items()} for t, x in tasks.items()})), flush=True)


if __name__ == '__main__':
    main()
