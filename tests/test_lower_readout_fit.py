import copy
import pytest
from tools.fit_lower_readout import choice_screen, select_train
from tools.review_lower_readout import independent_screen, independent_selection


def case(total=1., jsd=.1, accuracy=.2, specification=None):
    return dict(status='converged', train_signature='train',
        specification=specification or dict(gain_fraction=.5, contrast_fraction=.25),
        training=dict(total=total, choice_jsd=jsd, accuracy_mae=accuracy))


def test_lower_bound_cannot_win_by_damaging_choices_and_failed_fits_are_invalid():
    cases = dict(unchanged=case(), low=case(total=.2, jsd=.102, specification=dict(input={}, readout={})))
    assert select_train(cases)['selected'] == independent_selection(cases) == 'unchanged'
    cases['low'] = dict(cases['low'], status='confidence_fit_failed')
    assert select_train(cases)['selected'] == independent_selection(cases) == 'unchanged'


def test_equal_joint_score_preserves_reference_then_simpler_old_input():
    cases = dict(unchanged=case(), low=case(specification=dict(input={}, readout={})))
    assert select_train(cases)['selected'] == independent_selection(cases) == 'unchanged'
    cases.update(old=case(total=.9), low=case(total=.9, specification=dict(input={}, readout={})))
    assert select_train(cases)['selected'] == independent_selection(cases) == 'old'


def inputs():
    humans = [dict(trial_id=str(i), subject_id='s', source_id=str(i), noise_level=.8, true_label_vision=i,
        choice_vision=i, decision_time_s=.5, reaction_time_s=1., confidence_0_100=70.,
        valid_choice=True, valid_DT=True, valid_RT=True, valid_C=True) for i in range(3)]
    rows = [dict(source_id=str(i), noise_level=.8, label=i, choice=i, tie=False, timeout=False,
                 L_s=.4, gap_hz=5.) for i in range(3)]
    good = dict(rows=rows, physical_candidate='physical', readout_eligible=True,
                specification=dict(input=dict(gain_fraction=.5, contrast_fraction=.25), readout={}))
    bad = copy.deepcopy(good)
    for r in bad['rows']:
        r.update(choice=-1, timeout=True, L_s=None, gap_hz=None)
    return humans, dict(good=good, omitted=bad), dict(choice_jsd=.1, DT=.1, RT=.2, C=5.)


def test_screen_uses_only_train_sources_and_retains_omissions_as_choice_errors():
    humans, native, norms = inputs(); ref = case()
    screen = choice_screen(humans, native, norms, 3, ref)
    assert screen['chosen'] == independent_screen(screen['records'], native, norms, ref, humans, 3) == 'good'
    omitted = next(r for r in screen['records'] if r['candidate'] == 'omitted')
    assert omitted['choice_jsd'] == 1. and omitted['accuracy_mae'] == 1. and not omitted['eligible']
    native['good']['rows'].append(dict(native['good']['rows'][0], source_id='HELD', choice=2))
    assert choice_screen(humans, native, norms, 3, ref) == screen
    corrupt = copy.deepcopy(screen['records']); corrupt[0]['choice_jsd'] = .02
    with pytest.raises(ValueError, match='arithmetic'):
        independent_screen(corrupt, native, norms, ref, humans, 3)
