"""Registered additive DT/Wang objective using only pooled human summaries.

Kaggle uses NumPy/SciPy and a JSON capsule. Private trial access is isolated to
the local export function. Native trajectory provenance remains the simulator's
responsibility; this scorer validates the complete numeric stimulus grid.
"""

from argparse import ArgumentParser
from collections.abc import Mapping
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, rel_entr


SCHEMA = 'final_wang_kaggle_aggregate_objective_v1'
SCOPE = 'same_cohort_all_original_presented_noisy_stimuli'
TASKS = {'3class': (3, 540, 10800), '4class': (4, 720, 14400)}
ERROR_KEYS = {'choice_jsd': 'choice_jsd', 'accuracy_mae': 'accuracy',
              'DT_mean_mae_s': 'DT', 'C_mean_mae': 'C'}
CHOICE_GUARDS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
TOLERANCE = 1e-12
TIERS = (1, 3, 10)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_target(target):
    require(target.get('schema') == SCHEMA and target.get('task') in TASKS
            and target.get('scope') == SCOPE and target.get('tolerance') == TOLERANCE
            and target.get('choice_guards') == list(CHOICE_GUARDS)
            and target.get('error_keys') == ERROR_KEYS
            and target.get('contains_individual_or_image_level_human_outcomes') is False,
            'Use the registered class-by-noise aggregate objective')
    k, images, observations = TASKS[target['task']]
    cells = target['cells']
    order = [(cell['noise_level'], cell['label']) for cell in cells]
    require(len(order) == 5*k and target['images'] == images and target['observations'] == observations
            and order == [(noise,label) for noise in target['noise_levels'] for label in range(k)]
            and len(target['noise_levels']) == 5 and all(0 < noise <= 1 for noise in target['noise_levels'])
            and target['noise_levels'] == sorted(set(target['noise_levels']))
            and all(set(cell) == {'noise_level','label','choice','DT','C','valid_observations'} for cell in cells),
            'Exactly one aggregate for every original class and noise is required')
    response = np.asarray([cell['choice'] for cell in cells], dtype=float)
    dt = np.asarray([cell['DT'] for cell in cells], dtype=float)
    comfort = np.asarray([cell['C'] for cell in cells], dtype=float)
    require(response.shape == (5*k,k+2) and np.isfinite(response).all() and np.all(response >= 0)
            and np.allclose(response.sum(axis=1), 1., rtol=0, atol=TOLERANCE)
            and np.isfinite(dt).all() and np.all(dt > 0) and np.isfinite(comfort).all()
            and np.all((0 <= comfort) & (comfort <= 100))
            and set(target['margins']) == set(ERROR_KEYS.values())
            and all(math.isfinite(v) and v > 0 for v in target['margins'].values()),
            'Missing or invalid aggregate targets or registered human margins')
    theta = np.asarray(target['confidence_theta'], dtype=float)
    z = np.asarray(target['confidence_normal_draws'], dtype=float)
    require(theta.shape == (3,) and np.isfinite(theta).all() and z.shape == (64,) and np.isfinite(z).all()
            and math.isfinite(target['DT_offset_s']), 'Missing fixed additive time or gap confidence observer')
    return order, response, {'DT':dt, 'C':comfort}


def _objective(metrics, margins):
    if any(metrics[name] is None or not math.isfinite(metrics[name]) for name in ERROR_KEYS):
        return None
    scaled = {key: metrics[key]/margins[norm] for key, norm in ERROR_KEYS.items()}
    choice = .5*(scaled['choice_jsd'] + scaled['accuracy_mae'])
    return dict(J=float((choice + scaled['DT_mean_mae_s'] + scaled['C_mean_mae'])/3),
                choice=choice, DT=scaled['DT_mean_mae_s'], confidence=scaled['C_mean_mae'], normalized=scaled)


def _evaluate(target, order, human_matrix, human_means, native_matrix, native_means, coverage=None):
    k = TASKS[target['task']][0]
    indices = np.arange(len(order))
    labels = np.array([label for _, label in order])
    middle = (human_matrix+native_matrix)/2.
    metrics = dict(
        choice_jsd=float(np.mean(np.sum(.5*(rel_entr(human_matrix,middle)+rel_entr(native_matrix,middle)),axis=1))/np.log(2)),
        accuracy_mae=float(np.mean(np.abs(human_matrix[indices,labels]-native_matrix[indices,labels]))),
        max_response_bias=float(np.max(np.abs((human_matrix-native_matrix).mean(axis=0)[:k]))),
        tie_fraction=float(native_matrix[:,k].mean()), timeout_fraction=float(native_matrix[:,k+1].mean()),
    )
    for name, key in (('DT','DT_mean_mae_s'), ('C','C_mean_mae')):
        model = native_means[name]
        metrics[key] = float(np.mean(np.abs(human_means[name]-model))) if np.isfinite(model).all() else None
    conditions = []
    for i,(noise,label) in enumerate(order):
        model = native_matrix[i]
        row = dict(noise_level=noise, label=label, human_response=human_matrix[i].tolist(),
                   model_response=model.tolist(), human_accuracy=float(human_matrix[i,label]),
                   model_accuracy=float(model[label]), tie_fraction=float(model[k]), timeout_fraction=float(model[k+1]),
                   human={n:float(v[i]) for n,v in human_means.items()},
                   model={n:float(v[i]) if np.isfinite(v[i]) else None for n,v in native_means.items()},
                   human_valid_observations=target['cells'][i]['valid_observations'])
        if coverage is not None:
            row['native_paths'], row['native_unique_decisions'] = (int(count[i]) for count in coverage)
        conditions.append(row)
    return dict(metrics=metrics, objective=_objective(metrics,target['margins']), conditions=conditions)


def _native_arrays(target, rows, repeat_ids):
    k, images, _ = TASKS[target['task']]
    noise_levels = target['noise_levels']
    images_per_class = images//(5*k)
    repeat_pos = {value:i for i,value in enumerate(repeat_ids)}
    noise_pos = {value:i for i,value in enumerate(noise_levels)}
    groups = [dict() for _ in range(k)]
    source_class = {}
    seen = set()
    image_ids = {}
    states = np.full((len(repeat_ids),k,images_per_class,5), -1, dtype=int)
    values = np.full((*states.shape,3), np.nan)
    theta, z = (np.asarray(target[key], float) for key in ('confidence_theta','confidence_normal_draws'))
    invalid_dt = 0
    for row in rows.values() if isinstance(rows, Mapping) else rows:
        index, repeat, label, noise = (row[key] for key in ('index','repeat','label','noise_level'))
        source = row['source_id']
        require(type(index) is int and index in range(images) and type(repeat) is int and repeat in repeat_pos
                and type(label) is int and label in range(k) and noise in noise_pos
                and isinstance(source,str) and bool(source) and (index,repeat) not in seen
                and source_class.setdefault(source,label) == label
                and image_ids.setdefault(index,(source,label,noise)) == (source,label,noise),
                'Duplicate or foreign native image, class, noise or repeat')
        seen.add((index,repeat))
        source_index = groups[label].setdefault(source,len(groups[label]))
        require(source_index < images_per_class, 'Too many independent image sources for one class')
        cell = repeat_pos[repeat], label, source_index, noise_pos[noise]
        require(states[cell] == -1, 'Image source, noise and repeat must be unique')
        choice, tie, timeout = (row[key] for key in ('choice','tie','timeout'))
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((choice in range(k) and not (tie or timeout)) or (choice == -1 and tie != timeout)),
                'Native choices, ties and timeouts require their registered categories')
        states[cell] = choice if choice >= 0 else k+int(timeout)
        values[cell+(0,)] = 100.*(choice == label)
        if choice >= 0:
            latency, rate_gap = row['L_s'], row['gap_hz']
            require(math.isfinite(latency) and latency >= 0 and math.isfinite(rate_gap) and rate_gap >= 0,
                    'Unique native decisions require finite nonnegative latency and gap')
            dt = latency+target['DT_offset_s']
            if math.isfinite(dt) and dt > 0:
                values[cell+(1,)] = dt
            else:
                invalid_dt += 1
            values[cell+(2,)] = (100.*expit(theta[0]+theta[1]*np.log1p(rate_gap)+theta[2]*z)).mean()
    require(len(seen) == images*len(repeat_ids) and np.all(states >= 0),
            'Every original image must have one genuine native decision record per requested repeat')
    return values, states, invalid_dt


def _available_mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values,axis=axis),count,out=np.full(count.shape,np.nan),where=count>0)


def native_arm(target, rows, repeat_ids=None):
    """Evaluate a complete noise and image grid using only frozen aggregates."""
    order, matrix, means = checked_target(target)
    k, images, _ = TASKS[target['task']]
    rows = list(rows.values() if isinstance(rows, Mapping) else rows)
    seen_repeats = sorted({r['repeat'] for r in rows}) if repeat_ids is None else list(repeat_ids)
    require(bool(seen_repeats) and seen_repeats == sorted(set(seen_repeats))
            and all(type(rep) is int and rep in range(10) for rep in seen_repeats), 'Invalid native repeat IDs')
    values, states, invalid = _native_arrays(target, rows, seen_repeats)
    native_matrix = np.eye(k+2)[states].mean(axis=(0,2)).transpose(1,0,2).reshape(5*k,k+2)
    prediction = _available_mean(values, (0,2)).transpose(1,0,2).reshape(5*k,3)
    unique = (states < k).sum(axis=(0,2)).T.ravel()
    coverage = np.full(len(unique), images*len(seen_repeats)//(5*k)), unique
    native_means = {'DT':np.full(5*k,np.nan) if invalid else prediction[:,1], 'C':prediction[:,2]}
    report = _evaluate(target,order,matrix,means,native_matrix,native_means,coverage)
    return dict(report,native_paths=len(rows),native_unique_decisions=int(unique.sum()),invalid_additive_DT_paths=invalid)


def no_image_arm(target):
    """The frozen class-balanced, noise-only descriptive control."""
    order, matrix, means = checked_target(target)
    k = TASKS[target['task']][0]
    by_noise = np.repeat(matrix.reshape(5,k,k+2).mean(axis=1),k,axis=0)
    projected = {name:np.repeat(v.reshape(5,k).mean(axis=1),k) for name,v in means.items()}
    return _evaluate(target,order,matrix,means,by_noise,projected)


def score(target, rows, repeats):
    """Score a complete, control-eligible native candidate against the known reference tier."""
    require(repeats in TIERS and str(repeats) in target['reference_arms'], 'Verified matched native reference tier missing')
    candidate = native_arm(target, rows, range(repeats))
    reference = target['reference_arms'][str(repeats)]
    controls = dict(candidate=candidate,reference=reference,no_image=no_image_arm(target))
    actual = candidate['objective'] is not None and reference['objective'] is not None
    delta = {key:candidate['metrics'][key]-reference['metrics'][key] for key in CHOICE_GUARDS}
    safeguards = {key:value <= TOLERANCE for key,value in delta.items()}
    limits = {key:candidate['metrics'][key] is not None and candidate['metrics'][key] <= target['margins'][norm]+TOLERANCE
              for key,norm in ERROR_KEYS.items()}
    joint = candidate['objective']['J'] if actual else None
    gains = {key:bool(actual and arm['objective'] is not None and joint < arm['objective']['J']-TOLERANCE)
             for key,arm in controls.items() if key != 'candidate'}
    eligible = actual and all(safeguards.values()) and all(gains.values())
    return dict(task=target['task'], repeats=repeats, status='scored' if actual else 'invalid_additive_DT_or_missing_endpoint',
                registration_sha256=target['registration_sha256'], scope=target['scope'], J=joint, arms=controls,
                margins=target['margins'], complete_coverage=True, actual_native_objective=actual,
                guard_deltas=delta, matched_reference_choice_guards=safeguards,
                endpoints_within_pooled_human_margins=limits, joint_better_than=gains,
                original_observations=target['observations'], eligible_for_promotion=eligible,
                pooled_fit_accepted=bool(repeats == 10 and eligible and all(limits.values())),
                confidence_map_unchanged=True, observer_refits=0, RT_scored=False)


def score_reference(target, repeats):
    checked_target(target)
    require(repeats in TIERS and str(repeats) in target['reference_arms'], 'Verified reference tier missing')
    reference = target['reference_arms'][str(repeats)]
    control = no_image_arm(target)
    limits = {key:reference['metrics'][key] is not None and reference['metrics'][key] <= target['margins'][norm]+TOLERANCE
              for key,norm in ERROR_KEYS.items()}
    joint = reference['objective']['J']
    beats = joint < control['objective']['J']-TOLERANCE
    return dict(task=target['task'], repeats=repeats, status='scored_reference', scope=target['scope'], J=joint,
                registration_sha256=target['registration_sha256'], arms=dict(reference=reference,no_image=control),
                margins=target['margins'], original_observations=target['observations'],
                endpoints_within_pooled_human_margins=limits, joint_better_than=dict(no_image=beats),
                reference_acceptance_thresholds_met=bool(repeats == 10 and beats and all(limits.values())),
                confidence_map_unchanged=True, observer_refits=0, RT_scored=False)


def paired_R3(target, rows):
    """Apply the registered repeatability test to the genuine matched R3 grid."""
    rows = list(rows.values() if isinstance(rows, Mapping) else rows)
    pooled = score(target,rows,3)
    paired = []
    for repeat in range(3):
        native = native_arm(target,[r for r in rows if r['repeat'] == repeat],[repeat])
        reference = target['reference_repeats'][str(repeat)]
        a, b = native['objective'], reference['objective']
        delta = None if a is None or b is None else a['J']-b['J']
        guards = {name:native['metrics'][name]-reference['metrics'][name] for name in CHOICE_GUARDS}
        paired.append(dict(repeat=repeat,paired_J_delta=delta,paired_guard_deltas=guards))
    wins = sum(row['paired_J_delta'] is not None and row['paired_J_delta'] < -TOLERANCE for row in paired)
    return dict(status='R3_reviewed_paired_full_corpus', pooled_score=pooled, per_repeat_comparisons=paired,
                improved_pairs=wins, eligible_to_lock=pooled['eligible_for_promotion'] and wins >= 2)


def _intervals(point, bootstrap):
    if bootstrap is None:
        return dict(mean=point.tolist(),lower95=None,upper95=None)
    require(np.isfinite(bootstrap).any(axis=0).all(), 'Every condition needs an estimable interval')
    low, high = np.nanquantile(bootstrap,(.025,.975),axis=0)
    return dict(mean=point.tolist(),lower95=low.tolist(),upper95=high.tolist())


def neural_intervals(target, rows, repeats, *, draws=2000, seed=20261117):
    """Resample real all-image neural repeats with fixed common draw indices."""
    checked_target(target)
    require(repeats in TIERS and type(draws) is int and draws > 0, 'Use a registered neural repeat tier')
    values, states, invalid = _native_arrays(target,rows,range(repeats))
    require(invalid == 0, 'Invalid native DT cannot produce error bars')
    k = TASKS[target['task']][0]
    point = _available_mean(values,(0,2))
    omit = (100.*np.stack((states==k,states==k+1),axis=-1)).mean(axis=(1,2))
    boot, omit_boot = None,None
    if repeats > 1:
        sums = np.nansum(values,axis=2)
        counts = np.isfinite(values).sum(axis=2)
        sample = np.random.default_rng(seed).integers(repeats,size=(draws,repeats))
        support = counts[sample].sum(axis=1)
        boot = np.divide(sums[sample].sum(axis=1),support,out=np.full(support.shape,np.nan),where=support>0)
        omit_boot = omit[sample].mean(axis=1)
    return dict(by_class=_intervals(point,boot),pooled=_intervals(point.mean(axis=0),boot.mean(axis=1) if boot is not None else None),
                omissions=_intervals(omit.mean(axis=0),omit_boot), repeats=repeats,draws=draws,seed=seed)


def export_target(registration, task, *, t11_reference=None):
    """Run locally. Export class/noise targets, reference aggregates and observer constants."""
    from tools import score_final_wang_additive_dt as locked
    from tools.control_final_wang_feedback import read_t11_certificate
    from tools import plot_final_wang_error_bars as plots

    reference, lock, previous, pooled = locked.open_lock(Path(registration))
    require(task in TASKS and (t11_reference is not None) == (task == '3class'),
            'Provide only the independently verified exact t11 R10 certificate for three classes')
    human = locked.fixed.old.trials(pooled['trials'])
    spec, identities, target, margins = locked.fixed.pooled_spec(pooled,task,human)
    endpoint_reference = None
    if t11_reference is not None:
        _, certificate = read_t11_certificate(Path(t11_reference))
        require(certificate['repeats_per_image'] == 10, 'The full exact t11 R10 reference is required')
        endpoint_reference = certificate['endpoints']
    native = locked.fixed.old.reference_rows(spec,identities,task,10,endpoint_reference)
    offset = lock['tasks'][task]['DT']['offset_s']
    calibration = previous['tasks'][task]['calibration']
    k, images, observations = TASKS[task]
    cells = [dict(noise_level=noise,label=label,choice=target.matrix[i].tolist(),DT=float(target.means['DT'][i]),
                  C=float(target.means['C'][i]),valid_observations={key:int(v[i]) for key,v in target.counts.items()})
             for i,(noise,label) in enumerate(target.groups)]
    references = {str(tier):locked.native_arm(target,{key:r for key,r in native.items() if key[1]<tier},calibration,offset,margins)
                  for tier in TIERS}
    single_repeats = {str(rep):locked.native_arm(target,{key:r for key,r in native.items() if key[1]==rep},calibration,offset,margins)
                     for rep in range(10)}
    deltas = [dict(J=arm['objective']['J'],**{key:arm['metrics'][key] for key in CHOICE_GUARDS})
              for arm in single_repeats.values()]
    guide = {key:float(np.quantile([abs(a[key]-b[key]) for a,b in combinations(deltas,2)],.90)) for key in deltas[0]}
    grid = plots.make_grid(human[task],k)
    point, sample = plots.human_curves(grid,plots.DRAWS,plots.SEED)
    human_intervals = dict(by_class=plots.intervals(point,sample), pooled=plots.intervals(point.mean(axis=0),sample.mean(axis=1)),
                           draws=plots.DRAWS,seed=plots.SEED)
    target_capsule = dict(schema=SCHEMA, scope=SCOPE, task=task, classes=spec['classes'],images=images,observations=observations,
                          noise_levels=list(plots.NOISES), cells=cells, margins=margins, tolerance=TOLERANCE,
                          choice_guards=list(CHOICE_GUARDS),error_keys=ERROR_KEYS,DT_offset_s=offset,
                          confidence_theta=calibration['C']['theta'],confidence_normal_draws=plots.quadrature(0)[:,2].tolist(),
                          reference_arms=references, reference_repeats=single_repeats,
                          repeat_variability_guide=guide, human_intervals=human_intervals,
                          registration_sha256=reference['sha256'],
                          contains_individual_or_image_level_human_outcomes=False)
    checked_target(target_capsule)
    target_capsule['reference_neural_intervals_R10'] = neural_intervals(target_capsule,native,10)
    return target_capsule


def export_measurements(history, target):
    """Export only measured R1 costs and parameters from a matching local history."""
    from tools.propose_final_wang_fit import SCHEMA as SEARCH_SCHEMA, checked, measurement_circuit, read

    history = read(history)
    task = target['task']
    objective = history['objective_registration']
    require(history['schema'] == SEARCH_SCHEMA and objective['sha256'] == target['registration_sha256'],
            'Warm-start history must use the same frozen aggregate objective')
    checked(objective)
    measurements = []
    seen = set()
    for row in history['tasks'][task]['measurements']:
        receipt = row['score']
        score_record = checked(receipt)
        parameters = row['parameters']
        key = json.dumps(parameters,sort_keys=True)
        require(key not in seen and parameters == measurement_circuit(score_record)
                and score_record['task'] == task and score_record['repeats'] == 1 and row['repeat_ids'] == [0]
                and score_record['registration'] == objective and score_record['complete_coverage'] is True
                and score_record['actual_native_objective'] is True and math.isfinite(score_record['J'])
                and set(score_record['guard_deltas']) == set(CHOICE_GUARDS)
                and all(math.isfinite(x) for x in score_record['guard_deltas'].values()),
                'Warm-start points require distinct, measured, full-corpus R1 results')
        seen.add(key)
        measurements.append(dict(parameters=parameters,J=score_record['J'],guard_deltas=score_record['guard_deltas'],
                                 score_sha256=receipt['sha256']))
    return measurements


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--registration',type=Path,required=True)
    parser.add_argument('--task',choices=tuple(TASKS),required=True)
    parser.add_argument('--t11-reference',type=Path)
    parser.add_argument('--history',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    capsule = export_target(args.registration,args.task,t11_reference=args.t11_reference)
    if args.history is not None:
        capsule['measured_R1_history'] = export_measurements(args.history,capsule)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(capsule,stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')


if __name__ == '__main__':
    main()
