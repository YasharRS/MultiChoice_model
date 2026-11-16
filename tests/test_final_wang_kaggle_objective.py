from copy import deepcopy

import numpy as np
import pytest

from behavioral.pilot.observation import quadrature
from behavioral.research.pooled_observation import PooledTarget
from tools import final_wang_kaggle_objective as portable
from tools.score_final_wang_additive_dt import native_arm as registered_arm


def capsule(task):
    k, images, observations = portable.TASKS[task]
    levels = [.68, .74, .8, .86, .92]
    cells = []
    for noise in levels:
        for label in range(k):
            choice = [.3/(k-1)]*k+[0., 0.]
            choice[label] = .7
            cells.append(dict(noise_level=noise, label=label, choice=choice, DT=.61, C=60.,
                              valid_observations=dict(choice=720, DT=720, C=720)))
    return dict(schema=portable.SCHEMA, task=task, images=images, observations=observations, noise_levels=levels,
                cells=cells, margins=dict(choice_jsd=.08, accuracy=.15, DT=.15, C=20.),
                tolerance=portable.TOLERANCE, choice_guards=list(portable.CHOICE_GUARDS),
                error_keys=portable.ERROR_KEYS, confidence_theta=[.1, .7, 1.1],
                confidence_normal_draws=quadrature(0)[:,2].tolist(), DT_offset_s=.34,
                scope=portable.SCOPE, registration_sha256='locked',
                contains_individual_or_image_level_human_outcomes=False)


def stimulus_rows(target, repeats):
    k = portable.TASKS[target['task']][0]
    rows = []
    for repeat in range(repeats):
        for n, noise in enumerate(target['noise_levels']):
            for label in range(k):
                for source in range(36):
                    error = (source+repeat+n) % 9
                    choice = -1 if error < 2 else label if error > 3 else (label+1) % k
                    rows.append(dict(index=(n*k+label)*36+source, repeat=repeat, label=label, noise_level=noise,
                                     source_id=f'class{label}/object{source}', choice=choice,
                                     tie=error == 0, timeout=error == 1,
                                     L_s=.2+source*.005, gap_hz=1.+source/3.))
    return rows


@pytest.mark.parametrize('task', portable.TASKS)
def test_aggregate_objective_reproduces_registered_balanced_arm(task):
    target = capsule(task)
    rows = stimulus_rows(target, 3)
    groups, choices, means = portable.checked_target(target)
    counts = {key:[cell['valid_observations'][key] for cell in target['cells']] for key in ('choice','DT','C')}
    original = PooledTarget([], portable.TASKS[task][0], groups, choices, means, counts, target['margins'])
    expected = registered_arm(original, {(r['index'],r['repeat']):r for r in rows},
                              dict(DT={'scale':1.}, C={'theta':target['confidence_theta']}),
                              target['DT_offset_s'], target['margins'])
    actual = portable.native_arm(target, rows)
    for name,value in expected['metrics'].items():
        assert actual['metrics'][name] == pytest.approx(value,abs=1e-12)
    assert actual['objective']['J'] == pytest.approx(expected['objective']['J'],abs=1e-12)
    assert actual['native_unique_decisions'] == expected['native_unique_decisions']
    assert len(actual['conditions']) == len(groups)


def test_duplicate_and_incomplete_endpoint_grid_rejected():
    target = capsule('3class')
    rows = stimulus_rows(target,1)
    with pytest.raises(ValueError,match='Every original image'):
        portable.native_arm(target,rows[:-1])
    with pytest.raises(ValueError,match='Duplicate or foreign'):
        portable.native_arm(target,[*rows[:-1],rows[0]])
    with pytest.raises(ValueError,match='class and noise'):
        foreign = deepcopy(target)
        foreign['cells'][0]['subject_id'] = 'forbidden'
        portable.native_arm(foreign,rows)


def test_same_reference_has_no_repeatable_gain_and_no_duplicate_neural_bars():
    target = capsule('3class')
    rows = stimulus_rows(target,3)
    target['reference_arms'] = {'3':portable.native_arm(target,rows)}
    target['reference_repeats'] = {str(i):portable.native_arm(target,[r for r in rows if r['repeat'] == i])
                                   for i in range(3)}
    assessment = portable.paired_R3(target,rows)
    assert assessment['improved_pairs'] == 0
    assert not assessment['eligible_to_lock']
    assert all(row['paired_J_delta'] == 0. for row in assessment['per_repeat_comparisons'])
    intervals = portable.neural_intervals(target,[r for r in rows if r['repeat'] == 0],1,draws=10)
    assert intervals['by_class']['upper95'] is None
    assert np.asarray(intervals['by_class']['mean']).shape == (3,5,3)
