"""Compare requested human-data sensitivity policies against frozen native paths.

Human-only masks are saved before native predictions are opened. No model,
observer, optimization history or original behavioral record is modified.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from scipy.special import expit

BASE = Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making')
sys.path.insert(0, str(BASE / 'Multichoice_goal38_restart'))
from behavioral.research import pooled_protocol as pp
from behavioral.pilot.observation import quadrature

BRANCHES = ('raw', 'invalid_C_only', 'roshan_variance_C_only', 'any_endpoint_whole_trial')
SEEDS = {'3class': 3003475188, '4class': 3791137992}
FIELDS = ('decision_time_s', 'reaction_time_s', 'confidence_0_100')


def read(path):
    return json.loads(Path(path).read_bytes())


def pin(path):
    path = Path(path)
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path.resolve()), sha256=value, bytes=path.stat().st_size)


def checked(record):
    if pin(record['path'])['sha256'] != record['sha256']:
        raise ValueError('Source changed: ' + record['path'])
    return Path(record['path'])


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def valid_C(row):
    c = row['confidence_0_100']
    return (row['valid_C'] and np.isfinite(c) and 0 <= c <= 100
            and row['source_context_valid'] == 'True' and row['vision_match_status'] == 'matched')


def time_flags(rows, field, flag):
    groups = defaultdict(list)
    for row in rows:
        value = row[field]
        if row[flag] and np.isfinite(value) and value > 0:
            groups[row['subject_id']].append(row)
    excluded, thresholds = set(), {}
    for subject, part in sorted(groups.items()):
        values = np.log([r[field] for r in part])
        q1, q3 = np.quantile(values, [.25, .75], method='linear')
        iqr = q3 - q1
        upper = q3 + 3 * iqr
        thresholds[subject] = dict(log_Q1=float(q1), log_Q3=float(q3), log_IQR=float(iqr),
                                   upper_seconds=float(np.exp(upper)), observations=len(part))
        if iqr > 0:
            excluded.update(r['trial_id'] for r, value in zip(part, values) if value > upper)
    return excluded, thresholds


def human_masks(rows, policy):
    """This function has no access to model predictions or their residuals."""
    tasks, private = {}, {}
    variants = {name: [] for name in BRANCHES}
    for task, expected in policy['tasks'].items():
        part = [r for r in rows if r['task'] == task]
        k = 3 if task == '3class' else 4
        if len(part) != expected['observations']:
            raise ValueError('Unexpected task support')
        dt, dthreshold = time_flags(part, FIELDS[0], 'valid_DT')
        rt, rthreshold = time_flags(part, FIELDS[1], 'valid_RT')
        images = defaultdict(list)
        reasons, invalid = defaultdict(set), set()
        for row in part:
            tid = row['trial_id']
            if not valid_C(row):
                reasons['invalid_C'].add(tid)
            if not row['valid_choice'] or not 0 <= row['choice_vision'] < k:
                reasons['invalid_choice'].add(tid)
            for field, flag, name in [(FIELDS[0], 'valid_DT', 'invalid_DT'),
                                      (FIELDS[1], 'valid_RT', 'invalid_RT')]:
                if not row[flag] or not np.isfinite(row[field]) or row[field] <= 0:
                    reasons[name].add(tid)
            if row['reaction_time_s'] < row['decision_time_s'] or row['valid_time_pair'] != 'True':
                reasons['invalid_time_pair'].add(tid)
            if row['source_context_valid'] != 'True' or row['vision_match_status'] != 'matched':
                reasons['invalid_identity_context'].add(tid)
            if valid_C(row):
                images[int(row['vision_sample_index'])].append(row)
        for values in reasons.values():
            invalid.update(values)
        reasons['DT_extreme_slow'] = dt
        reasons['RT_extreme_slow'] = rt
        remove = invalid | dt | rt
        if len(images) != expected['images'] or any(len(p) != 20 for p in images.values()):
            raise ValueError('Roshan ranking expects all20 valid original confidence observations/image')
        ranked = sorted(images, key=lambda index: (-float(np.var(
            [r[FIELDS[2]] for r in images[index]], ddof=1)), index))
        nremove = int(np.floor(len(ranked) * policy['branches']['roshan_variance_C_only']['fraction'] + .5))
        if nremove != policy['branches']['roshan_variance_C_only']['excluded_images'][task]:
            raise ValueError('Unregistered Roshan quota')
        selected = set(ranked[:nremove])
        for row in part:
            variants['raw'].append(row)
            c_only = dict(row, valid_C=valid_C(row))
            variants['invalid_C_only'].append(c_only)
            variants['roshan_variance_C_only'].append(dict(c_only,
                valid_C=c_only['valid_C'] and int(row['vision_sample_index']) not in selected))
            if row['trial_id'] not in remove:
                variants['any_endpoint_whole_trial'].append(row)
        counts = []
        for c in range(k):
            for noise in pp.NOISES:
                cell = [r for r in part if r['true_label_vision'] == c and r['noise_level'] == noise]
                counts.append(dict(label=c, noise_level=noise, original_trials=len(cell),
                    Roshan_images_removed=len({int(r['vision_sample_index']) for r in cell} & selected),
                    whole_trials_removed=sum(r['trial_id'] in remove for r in cell),
                    DT_flags=sum(r['trial_id'] in dt for r in cell),
                    RT_flags=sum(r['trial_id'] in rt for r in cell)))
        tasks[task] = dict(original_trials=len(part), invalid_C_count=len(reasons['invalid_C']),
            statistical_DT_flags=len(dt), statistical_RT_flags=len(rt),
            DT_RT_flag_overlap=len(dt & rt), whole_trials_removed=len(remove),
            invalid_any_endpoint_count=len(invalid), removal_reasons={s: len(v) for s, v in reasons.items()},
            roshan_removed_images=len(selected), roshan_retained_images=len(images)-len(selected),
            roshan_confidence_observations_masked=20*len(selected), counts_by_class_noise=counts,
            DT_outlier_correct_count=sum(r['choice_vision']==r['true_label_vision'] for r in part if r['trial_id'] in dt),
            whole_removed_correct_count=sum(r['choice_vision']==r['true_label_vision'] for r in part if r['trial_id'] in remove))
        private[task] = dict(DT_thresholds=dthreshold, RT_thresholds=rthreshold,
            reasons={s: sorted(v) for s, v in reasons.items()},
            whole_trial_removed_ids=sorted(remove), roshan_excluded_image_indices=sorted(selected),
            roshan_image_variance=[dict(index=index, variance=float(np.var(
                [r[FIELDS[2]] for r in images[index]], ddof=1))) for index in ranked])
    return variants, tasks, private


def mean(a, axis=None):
    n = np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a, axis=axis), n, out=np.full(np.shape(n), np.nan), where=n > 0)


def confidence_intervals(grid, draws=2000):
    rng = np.random.default_rng(20261116)
    people = rng.integers(20, size=(draws, 20))
    sample = []
    for cube in grid['arrays']:
        sources = rng.integers(cube.shape[1], size=(draws, cube.shape[1]))
        values = cube[..., 3]
        chunks = []
        for start in range(0, draws, 32):
            stop = min(start+32, draws)
            selected = values[people[start:stop, :, None], sources[start:stop, None, :]]
            chunks.append(mean(mean(selected, axis=2), axis=1))
        sample.append(np.concatenate(chunks))
    sample = np.stack(sample, axis=1)
    if not np.isfinite(sample).all():
        raise ValueError('Bootstrap lacks confidence support; report rather than impute')
    return dict(lower95=np.quantile(sample, .025, axis=0).tolist(),
                upper95=np.quantile(sample, .975, axis=0).tolist())


def margins(grid, seed):
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(200):
        source_draw = [rng.integers(len(s), size=36) for s in grid['sources']]
        a = pp.grid_summary(grid, rng.integers(20, size=20), source_draw)
        b = pp.grid_summary(grid, rng.integers(20, size=20), source_draw)
        for key, value in pp.discrepancies(a, b).items():
            samples[key].append(value)
    return ({key: max(pp.FLOORS[key], float(np.quantile(value, .95)))
             for key, value in samples.items()}, dict(samples))


def native_arrays(endpoints, grid, calibration, offset):
    k, n = grid['k'], len(grid['sources'][0])
    values = np.full((3, k, n, 5, 3), np.nan)
    choices = np.full((3, k, n, 5), -1, dtype=np.int8)
    image_ids = np.full((k, n, 5), -1, dtype=np.int32)
    source_index = [{source: j for j, source in enumerate(group)} for group in grid['sources']]
    z = quadrature(0)[:, 2]
    theta = np.asarray(calibration['theta'])
    for (index, repeat), row in endpoints.items():
        c = row['label']
        loc = repeat, c, source_index[c][row['source_id']], pp.NOISES.index(row['noise_level'])
        if choices[loc] != -1:
            raise ValueError('Duplicate native source-repeat-noise')
        choice = row['choice']
        state = choice if choice >= 0 else k if row['tie'] else k+1
        choices[loc] = state
        iloc = loc[1:]
        if image_ids[iloc] not in (-1, index):
            raise ValueError('Native image index changed between repeats')
        image_ids[iloc] = index
        values[loc + (0,)] = float(choice == c)
        if choice >= 0:
            values[loc + (1,)] = row['L_s'] + offset
            values[loc + (2,)] = 100*expit(theta[0]+theta[1]*np.log1p(row['gap_hz'])+theta[2]*z).mean()
    if np.any(choices < 0) or np.any(image_ids < 0):
        raise ValueError('Incomplete native source/repeat coverage')
    return values, choices, image_ids


def native_summary(values, choices, image_ids, masked_images=()):
    # Choices/DT retain their full stimulus corpus. Only C uses Roshan image mask.
    keep = ~np.isin(image_ids, list(masked_images))
    c = np.where(keep[None, ...], values[..., 2], np.nan)
    point = dict(accuracy=values[..., 0].mean(axis=(0, 2)), DT=mean(values[..., 1], axis=(0, 2)),
                 C=mean(c, axis=(0, 2)))
    matrix = np.stack([(choices == choice).mean(axis=(0, 2)) for choice in range(values.shape[1]+2)], axis=-1)
    point['matrix'] = matrix
    from itertools import product
    draws = np.asarray([mean(c[list(ids)], axis=(0, 2)) for ids in product(range(3), repeat=3)])
    return point, dict(lower95=np.quantile(draws,.025,axis=0).tolist(), upper95=np.quantile(draws,.975,axis=0).tolist())


def correlation(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def image_association(grid, native, image_ids, mask):
    humans = np.stack([mean(cube[..., 3], axis=0) for cube in grid['arrays']])
    models = mean(native[..., 2], axis=0)
    labels = np.broadcast_to(np.arange(grid['k'])[:,None,None], image_ids.shape)
    noises = np.broadcast_to(np.arange(5)[None,None,:], image_ids.shape)
    valid = np.isfinite(humans) & np.isfinite(models) & ~np.isin(image_ids, list(mask))
    residual_h, residual_m = [], []
    for c in range(grid['k']):
        for j in range(5):
            cell = valid & (labels == c) & (noises == j)
            if not np.any(cell):
                raise ValueError('No paired confidence images in a class/noise condition')
            residual_h.extend((humans[cell] - humans[cell].mean()).tolist())
            residual_m.extend((models[cell] - models[cell].mean()).tolist())
    return dict(paired_images=int(valid.sum()), human_images_with_C=int(np.isfinite(humans).sum()),
        images_without_native_C=int(np.count_nonzero(np.isfinite(humans) & ~np.isfinite(models))),
        Pearson_r=correlation(humans[valid], models[valid]),
        class_noise_demeaned_r=correlation(np.array(residual_h), np.array(residual_m)))


def errors(human, model):
    k = model['accuracy'].shape[0]
    def flat(array):
        return array.T.reshape(-1)
    m = dict(matrix=model['matrix'].transpose(1,0,2).reshape(-1,k+2),
             accuracy=flat(model['accuracy']), DT=flat(model['DT']), C=flat(model['C']), RT=human['RT'])
    result = pp.discrepancies(human, m)
    result['RT'] = None
    return dict(choice_JSD=result['choice_jsd'], accuracy_MAE_pp=100*result['accuracy'],
        DT_MAE_ms=1000*result['DT'], C_MAE_0_100=result['C'], RT_MAE_ms=None,
        RT_error_unavailable_reason='No frozen RT prediction in the archived additive-DT native model; RT screened and human changes reported only')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input-root', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    out, root = args.output, args.input_root
    if (out/'report.json').exists() or (out/'human_masks_private.json').exists():
        raise FileExistsError('Use fresh immutable output folder')
    out.mkdir(parents=True, exist_ok=True)
    wall, cpu = time.perf_counter(), time.process_time()
    protocol_path = out/'protocol.json'
    policy = read(protocol_path)
    prior_path = root/'human_confidence_qc_20261117_01/report.json'
    previous = read(prior_path)
    prior_review = read(root/'human_confidence_qc_20261117_01/independent_review.json')
    if prior_review['status'] != 'passed' or prior_review['report_sha256'] != pin(prior_path)['sha256']:
        raise ValueError('Previous confidence analysis is not sealed')
    source = checked(previous['source'])
    if pin(source)['sha256'] != policy['source_sha256']:
        raise ValueError('Unexpected canonical behavioral input')
    rows = pp.read_rows(source)
    if len(rows) !=25200 or len({r['trial_id'] for r in rows}) !=25200:
        raise ValueError('Wrong or duplicated human support')
    variants, counts, private = human_masks(rows, policy)
    previous_thresholds = read(root/'human_preprocessing_20261117_01/thresholds.json')
    dt_flags = set().union(*(set(v['reasons']['DT_extreme_slow']) for v in private.values()))
    if dt_flags != set(previous_thresholds['primary_excluded_trial_ids']):
        raise ValueError('DT rule did not reproduce the previous fixed91flags')
    save(out/'human_masks_private.json', dict(protocol=pin(protocol_path),source=pin(source),tasks=private))
    save(out/'mask_freeze_receipt.json', dict(protocol=pin(protocol_path), source=pin(source),
        private_masks=pin(out/'human_masks_private.json'), counts=counts,
        native_predictions_opened_to_choose_masks=False, frozen_before_scoring=True))
    print(json.dumps(dict(stage='human_only_masks_frozen',counts=counts)),flush=True)
    # Predictions are first opened after all three human-only policies are frozen.
    from native_loader import load
    registration = read(checked(previous['confidence_registration']))
    old_whole = read(checked(previous['prior_whole_trial_report']))
    all_sources, tasks, resamples = [], {}, {}
    for task, old in previous['tasks'].items():
        k = len(old['classes'])
        original_grid = pp.make_grid([r for r in rows if r['task']==task],k)
        arms, native_sources = load(task, old)
        all_sources.extend(native_sources)
        model = {arm: native_arrays(endpoints, original_grid,
                 registration['tasks'][task]['confidence_calibration'], old['native_model']['DT_offset_s'])
                 for arm,endpoints in arms.items()}
        selected = set(private[task]['roshan_excluded_image_indices'])
        results, resamples[task] = {}, {}
        for branch in BRANCHES:
            part = [r for r in variants[branch] if r['task']==task]
            grid = pp.make_grid(part,k)
            human = pp.grid_summary(grid)
            changed = branch in ('roshan_variance_C_only','any_endpoint_whole_trial')
            if changed:
                limit, samples = margins(grid,SEEDS[task])
                resamples[task][branch] = samples
            else:
                limit = old_whole['tasks'][task]['variants']['raw']['margins']
            cinterval = confidence_intervals(grid)
            metrics, curves, associations = {}, {}, {}
            mask = selected if branch == 'roshan_variance_C_only' else set()
            for arm,(values,choice,image_ids) in model.items():
                projected, interval = native_summary(values,choice,image_ids,mask)
                if branch=='raw':
                    np.testing.assert_allclose(projected['C'],old['model_C'][arm],atol=1e-10,rtol=0)
                    expected=old_whole['tasks'][task]['native_curves'][arm]['mean']
                    np.testing.assert_allclose(projected['accuracy']*100,np.asarray(expected)[...,0],atol=1e-10,rtol=0)
                    np.testing.assert_allclose(projected['DT']*1000,np.asarray(expected)[...,1],atol=1e-9,rtol=0)
                metrics[arm]=errors(human,projected)
                metrics[arm]['within_HH']=dict(accuracy=metrics[arm]['accuracy_MAE_pp']<=100*limit['accuracy'],
                    DT=metrics[arm]['DT_MAE_ms']<=1000*limit['DT'],C=metrics[arm]['C_MAE_0_100']<=limit['C'],
                    choice_JSD=metrics[arm]['choice_JSD']<=limit['choice_jsd'])
                curves[arm]=dict(C=projected['C'].tolist(),C_interval=interval,
                    accuracy_percent=(projected['accuracy']*100).tolist(),DT_ms=(projected['DT']*1000).tolist())
                associations[arm]=image_association(grid,values,image_ids,mask)
            summary={key:human[key].reshape(5,k).T.tolist() for key in ('accuracy','DT','RT','C')}
            valid_image = {field:len({r['vision_sample_index'] for r in part if r[flag]})
                           for field,flag in [('choice','valid_choice'),('DT','valid_DT'),('RT','valid_RT'),('C','valid_C')]}
            valid_counts={flag:sum(r[flag] for r in part) for flag in ('valid_choice','valid_DT','valid_RT','valid_C')}
            results[branch]=dict(retained_rows=len(part),subjects=len(grid['subjects']),
                endpoint_valid_counts=valid_counts,images_by_endpoint=valid_image,
                human=summary,human_C_interval=cinterval,model=curves,metrics=metrics,
                margins=limit,confidence_association=associations,
                uncertainty_conditioned_on_fixed_mask=True)
            print(json.dumps(dict(stage='branch_scored',task=task,branch=branch,counts=valid_counts,
                  candidate=metrics['candidate'])),flush=True)
        # Validity-only must be identical when no invalid C exists.
        for field in ('accuracy','DT','RT','C'):
            np.testing.assert_array_equal(results['raw']['human'][field],results['invalid_C_only']['human'][field])
        assert results['raw']['metrics']==results['invalid_C_only']['metrics']
        tasks[task]=dict(name=old['name'],classes=old['classes'],native_model=old['native_model'],
            repeat_ids=[0,1,2],confidence_map=old['confidence_map'],counts=counts[task],branches=results)
    save(out/'human_human_resamples.json',dict(iterations=200,seeds=SEEDS,samples=resamples,
        masks_held_fixed=True,protocol=pin(protocol_path)))
    save(out/'report.json',dict(schema='threeway_human_preprocessing_frozen_native_comparison_v1',
        source=pin(source),protocol=pin(protocol_path),code=pin(__file__),loader=pin(out/'native_loader.py'),
        prior_confidence_report=pin(prior_path),prior_confidence_review=pin(root/'human_confidence_qc_20261117_01/independent_review.json'),
        prior_whole_trial_report=previous['prior_whole_trial_report'],confidence_registration=previous['confidence_registration'],
        mask_freeze_receipt=pin(out/'mask_freeze_receipt.json'),native_sources=all_sources,
        human_human_resamples=pin(out/'human_human_resamples.json'),source_values_modified=0,
        new_native_paths=0,new_model_fits=0,new_observer_fits=0,primary_dataset_replaced=False,tasks=tasks,
        process_seconds=time.process_time()-cpu,elapsed_seconds=time.perf_counter()-wall,
        limitations=['Same-cohort retrospective comparison; fixed-mask uncertainty excludes uncertainty in mask selection.',
            'Roshan variance removal changes image composition and is not evidence observations were invalid.',
            'Statistical timing trimming may remove valid slow behavior. No method is adopted because it minimizes model residuals.',
            'Frozen native model has no RT report. RT screening affects all endpoints in whole-trial branch, but no RT fit score is invented.',
            'Confidence follows a previously locked calibrated observation map; choices are actual native winners. Neither model is accepted by this preprocessing study.']))
    print(str(out/'report.json'),flush=True)


if __name__=='__main__':
    main()
