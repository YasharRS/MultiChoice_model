"""Artificial schedules/people only; no real data, native run or fitted model."""
from copy import deepcopy
import numpy as np
import pytest
from scipy.special import expit

from behavioral.pilot.observation import make_native, quadrature
from behavioral.research import mean_confidence_transfer as m1
from behavioral.research import incumbent_strength_observer as control


NORMS = dict(choice_jsd=1., DT=1., RT=1., C=10.)


def program(rate=2.):
    clock = np.arange(12000) * .1
    values = np.zeros((len(clock), 3)); values[500:10500] = rate
    return values, clock


def synthetic(omit_first=True):
    human = []; native = []
    for label in range(3):
        for image in range(2):
            source = f'c{label}-image{image}'
            for subject in ('person0', 'person1'):
                human.append(dict(source_id=source, subject_id=subject, trial_id=source+'-'+subject, noise_level=.68,
                    true_label_vision=label, choice_vision=label, decision_time_s=.5,
                    reaction_time_s=1.2, confidence_0_100=80. if image == 0 else 20.,
                    valid_C=True, valid_DT=True, valid_RT=True, valid_choice=True))
            native.append(dict(source_id=source, noise_level=.68, label=label,
                choice=-1 if omit_first and label == 0 and image == 0 else label,
                tie=False, repeat=0, slot=len(native), index=len(native),
                L_s=.02 + .001 * len(native), gap_hz=float(2 + len(native))))
    def provider(row):
        rates, clock = program(1. + row['label'] + row['index'])
        return dict(identity=control.native_key(row), sensory_hz=rates, time_ms=clock,
                    crossing_time_ms=50. + row['L_s'] * 1000.)
    features = control.build_features(native, provider)
    return human, native, features, provider


def test_actual_Hz_integration_excludes_decision_tick_and_all_future_ticks():
    rates, clock = program(1.)
    rates[600:700] = 3.
    assert control.causal_log_strength(rates, clock, 60.) == pytest.approx(np.log1p(3.))
    assert control.causal_log_strength(rates, clock, 70.) == pytest.approx(np.log1p(6.))
    changed = rates.copy(); changed[700:10500] = 500.
    assert control.causal_log_strength(changed, clock, 70.) == control.causal_log_strength(rates, clock, 70.)
    assert control.causal_log_strength(rates, clock, 50.) == 0.
    assert control.causal_log_strength(np.zeros_like(rates), clock, 1100.) == 0.
    # Ended evidence is averaged over its actual exposure, not diluted with
    # arbitrarily long post-input simulation zeros.
    uniform, _ = program(2.)
    assert control.causal_log_strength(uniform, clock, 1100.) == pytest.approx(np.log1p(6.))


@pytest.mark.parametrize('mutation',[
    lambda rates, clock: (rates.__setitem__((550, 0), -1.), clock),
    lambda rates, clock: (rates.__setitem__((550, 0), np.nan), clock),
    lambda rates, clock: (rates.__setitem__((550, 0), 10001.), clock),
    lambda rates, clock: (rates.__setitem__((0, 0), 1.), clock),
    lambda rates, clock: (rates.__setitem__((11000, 0), 1.), clock),
    lambda rates, clock: (None, clock.__setitem__(1, .2)),
])
def test_nonphysical_or_wrong_clock_input_is_rejected_without_clipping(mutation):
    rates, clock = program(); mutation(rates, clock)
    with pytest.raises(ValueError): control.causal_log_strength(rates, clock, 70.)


def test_off_grid_decision_is_not_backdated_or_interpolated():
    rates, clock = program()
    with pytest.raises(ValueError): control.causal_log_strength(rates, clock, 70.05)


def test_schedule_metadata_and_latency_are_bound_to_actual_native_path():
    _, native, _, provider = synthetic()
    def foreign(row):
        out = provider(row); out['identity'] = 'different-image-noise-or-slot'; return out
    with pytest.raises(ValueError): control.build_features(native, foreign)
    def wrong_origin(row):
        out = provider(row); out['crossing_time_ms'] -= 50.; return out
    with pytest.raises(ValueError): control.build_features(native, wrong_origin)
    with pytest.raises(ValueError): control.build_features(native + [native[-1]], provider)


def test_omitted_image_keeps_all_humans_and_no_fabricated_native_confidence():
    human, rows, features, _ = synthetic()
    target, native, report = control.prepare(human, rows, features, k=3, norms=NORMS)
    assert len(target.rows) == len(human) == 12
    assert report['omissions'] == 1 and report['unique_native_decisions'] == 5
    assert report['human_rows_removed'] == report['images_removed'] == report['synthetic_native_reports'] == 0
    assert np.isnan(features.values[0])
    np.testing.assert_allclose(target.means['C'], [50., 50., 50.], atol=1e-12, rtol=0)
    assert not report['per_image_confidence_completeness_claimed']
    assert not features.values.flags.writeable
    # If humans had been incorrectly filtered to model-valid images, this
    # class's human mean would become20, instead of the correct retained50.
    assert target.means['C'][0] != 20.


def test_entire_native_condition_missing_has_no_valid_score():
    human, rows, _, provider = synthetic()
    rows[1]['choice'] = -1
    features = control.build_features(rows, provider)
    with pytest.raises(ValueError, match='entirely missing'):
        control.prepare(human, rows, features, k=3, norms=NORMS)


def test_feature_reordering_or_silent_human_removal_is_rejected():
    human, rows, features, _ = synthetic()
    with pytest.raises(ValueError): control.prepare(human, rows[::-1], features, k=3, norms=NORMS)
    wrong_clock = deepcopy(rows); wrong_clock[1]['L_s'] += .001
    with pytest.raises(ValueError, match='decision clock'):
        control.prepare(human, wrong_clock, features, k=3, norms=NORMS)
    changed = deepcopy(human); changed[0]['source_context_valid'] = False
    with pytest.raises(ValueError, match='remove human'):
        control.prepare(changed, rows, features, k=3, norms=NORMS)
    with pytest.raises(ValueError): control.prepare(human, rows, features, k=4, norms=NORMS)


def test_28_sources_per_class_are_balanced_grouped_and_outcome_independent():
    rows = [dict(source_id=f'class{label}-source{source}', true_label_vision=label,
        noise_level=noise, confidence_0_100=source) for label in range(3)
        for source in range(28) for noise in (.68, .74, .80, .86, .92)]
    folds = control.source_folds(rows)
    assert len(folds) == 84 and set(folds.values()) == set(range(5))
    for label in range(3):
        size = [sum(folds[f'class{label}-source{s}'] == f for s in range(28)) for f in range(5)]
        assert sorted(size) == [5, 5, 6, 6, 6]
    changed = deepcopy(rows)
    for row in changed: row['confidence_0_100'] = 100. - row['confidence_0_100']
    assert control.source_folds(changed[::-1]) == folds


def test_M1_is_exactly_nested_and_M2_means_use_conditional_balanced_native_mass():
    human, rows, features, _ = synthetic()
    target, native, _ = control.prepare(human, rows, features, k=3, norms=NORMS)
    scale = control.scales(native, features); base_scale = m1.scales(native)
    theta = np.array([.2, .7, -.4, .3])
    support = control.Support(native, features, scale)
    np.testing.assert_allclose(support.predict(control.nested_theta(theta)),
        m1.Support(native, base_scale).predict(theta, 'M1'), atol=1e-12, rtol=0)
    m2 = np.array([.2, .7, -.4, 1.2, .3])
    x = (np.column_stack((native.log_gap, native.log_latency,
                          features.values[native.valid_indices])) - scale['mean']) / scale['rms']
    points = (100 * expit((m2[0] + x @ m2[1:4])[:, None] + m2[4] * quadrature(0)[None, :, 2])).mean(axis=1)
    # Five valid paths: class0 has one actual decision, other classes have two.
    expected = [points[0], points[1:3].mean(), points[3:5].mean()]
    np.testing.assert_allclose(support.predict(m2), expected, atol=1e-12, rtol=0)
    assert np.all((support.predict(m2) >= 0) & (support.predict(m2) <= 100))


def test_nonconverged_synthetic_attempts_do_not_receive_valid_scores_or_fallback_weights():
    human, rows, features, _ = synthetic()
    target, native, _ = control.prepare(human, rows, features, k=3, norms=NORMS)
    base = dict(status='converged', family='M1', theta=[0., 0., 0., 0.],
                scales=m1.scales(native), objective=0.)
    result = control.fit(target, native, features, m1_model=base, max_nfev=1)
    assert result['status'] == 'no_valid_converged_fit'
    assert result['theta'] is None and result['objective'] is None
    assert len(result['attempts']) == 3 and not any(r['solver_success'] for r in result['attempts'])
    assert all(r['actual_process_seconds'] >= 0 for r in result['attempts'])
    assert not result['held_evaluation_performed'] and not result['native_choices_or_DT_RT_changed']
    bad = deepcopy(base); bad['scales']['mean'][0] += .01
    with pytest.raises(ValueError): control.fit(target, native, features, m1_model=bad, max_nfev=1)
    bad = deepcopy(base); bad['objective'] = 1.
    with pytest.raises(ValueError): control.fit(target, native, features, m1_model=bad, max_nfev=1)
