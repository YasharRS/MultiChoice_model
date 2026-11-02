from copy import deepcopy
from behavioral.research.input_reliability_fit import nominate, select_after_calibration
from tools.review_input_reliability import replay_nomination, independent_selection


def example():
    humans = []; wrong = []; correct = []
    for label in range(3):
        for source in range(6):
            name = f'{label}/source{source}'
            for noise in (.68, .74, .8, .86, .92):
                for subject in ('s0', 's1'):
                    humans.append(dict(source_id=name, subject_id=subject, true_label_vision=label,
                        choice_vision=label, noise_level=noise, decision_time_s=.5, reaction_time_s=1., confidence_0_100=80.,
                        valid_choice=True, valid_DT=True, valid_RT=True, valid_C=True))
                row = dict(source_id=name, label=label, noise_level=noise, tie=False, timeout=False, L_s=.2, gap_hz=8.)
                wrong.append(dict(row, choice=(label+1) % 3)); correct.append(dict(row, choice=label))
    native = dict(unchanged=dict(rows=wrong, readout_eligible=True), new=dict(rows=correct, readout_eligible=True))
    return humans, native, dict(choice_jsd=.02, DT=.1, RT=.1, C=10.)


def test_choice_nomination_requires_stability_and_ignores_time_confidence():
    people, native, norms = example(); result = nominate(people, native, norms, 3)
    assert result['nominee'] == 'new' and result['points']['new']['qualifying_blocks'] == 5
    assert replay_nomination(people, native, norms, 3, result) == 'new'
    changed = [dict(r, decision_time_s=.8, reaction_time_s=3., confidence_0_100=5.) for r in people]
    assert nominate(changed, native, norms, 3) == result
    native['new']['readout_eligible'] = False
    assert nominate(people, native, norms, 3)['nominee'] == 'unchanged'


def test_timeouts_are_not_replaced_with_synthetic_correct_choices():
    people, native, norms = example()
    native['new']['rows'] = [dict(r, choice=-1, timeout=True, L_s=None, gap_hz=None) for r in native['new']['rows']]
    result = nominate(people, native, norms, 3)
    assert result['nominee'] == 'unchanged'
    assert result['points']['new']['pooled']['accuracy_mae'] == 1.


def test_pooled_gain_in_only_one_source_block_cannot_nominate_a_model():
    people, native, norms = example()
    block = set(nominate(people, native, norms, 3)['inner_sources'][0])
    native['new']['rows'] = [good if good['source_id'] in block else bad for good, bad in zip(native['new']['rows'], native['unchanged']['rows'])]
    result = nominate(people, native, norms, 3)
    assert result['points']['new']['pooled']['choice_jsd'] < result['points']['unchanged']['pooled']['choice_jsd']
    assert result['points']['new']['qualifying_blocks'] == 1
    assert result['nominee'] == 'unchanged'


def test_failed_worse_or_tied_observer_retains_reference():
    reference = dict(status='converged', train_signature='sameTRAIN', training=dict(total=1., choice_jsd=.1, accuracy_mae=.2))
    cases = dict(unchanged=reference, new=deepcopy(reference)); nomination = dict(nominee='new')
    for status, total in [('failed_calibration', .8), ('converged', 1.), ('converged', 1.1)]:
        cases['new'].update(status=status, training=dict(total=total, choice_jsd=.08, accuracy_mae=.19))
        assert select_after_calibration(cases, nomination)['selected'] == independent_selection(cases, 'new') == 'unchanged'
    cases['new']['training']['total'] = .9
    assert select_after_calibration(cases, nomination)['selected'] == independent_selection(cases, 'new') == 'new'
    cases['new']['training'].update(total=.1, accuracy_mae=.3)
    assert select_after_calibration(cases, nomination)['selected'] == independent_selection(cases, 'new') == 'unchanged'
