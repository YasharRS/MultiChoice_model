from dataclasses import replace

import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import final_wang_kaggle_loop as loop


TASK = '3class'
CENTER = SynapticCircuit().to_dict()
P1 = replace(SynapticCircuit(), w_plus=1.73).to_dict()
P2 = replace(SynapticCircuit(), w_plus=1.76).to_dict()
P3 = replace(SynapticCircuit(), w_plus=1.8, gaba_decay_ms=5.25).to_dict()


def report(parameters, ids, *, J=.5, gains=True, per_repeat=(-.1, -.1, .1), margin=True):
    ref_J = 1.0
    guard_deltas = dict.fromkeys(loop.CHOICE_GUARDS, 0.)
    return dict(task=TASK, repeat_ids=list(ids), repeats=len(ids), parameters=parameters,
                native_paths=540*len(ids), complete_coverage=True, actual_native_objective=True,
                native_controls_eligible=True, J=J, reference_J=ref_J, no_image_J=2.,
                guard_deltas=guard_deltas, matched_reference_choice_guards=dict.fromkeys(guard_deltas, True),
                joint_better_than={'reference': J<ref_J, 'no_image': True},
                endpoints_within_pooled_human_margins=dict.fromkeys(loop.ENDPOINTS, margin),
                per_repeat_J_delta=list(per_repeat))


def typical(work, evaluate, **opts):
    return loop.run(task=TASK, incarnation='fixture', initial_center=CENTER,
                    initial_measurements=[dict(parameters=CENTER, score=report(CENTER, loop.R1, J=1.))],
                    evaluate=evaluate, work=work,
                    baseline_R10=report(CENTER, loop.R10, J=1., margin=False),
                    max_R1=2, initial_waves=2, wave_size=1, **opts)


def fixed_proposals(monkeypatch):
    def suggest(initial, state, center, **kwargs):
        point = [P1, P2, P3][len(state['waves'])]
        return [point], 'verified_test_stub', []

    monkeypatch.setattr(loop, '_propose', suggest)


def test_r10_uses_only_locked_r3_identity_and_does_not_rerun(tmp_path, monkeypatch):
    fixed_proposals(monkeypatch)
    calls = []

    def evaluate(parameters, repeats):
        calls.append((parameters, repeats))
        return report(parameters, repeats, J=.5 if parameters==P1 else .75)

    result = typical(tmp_path, evaluate)
    assert result['selection']['parameters'] == P1
    assert result['recommended'] == 'locked_candidate' and result['accepted'] is True
    assert calls[-1] == (P1, loop.R10)
    assert all(parameters != P2 or ids != loop.R10 for parameters,ids in calls)
    previous_calls = calls.copy()
    assert typical(tmp_path, evaluate) == result
    assert calls == previous_calls


def test_interrupted_candidate_resumes_without_reproposing_or_remeasuring(tmp_path, monkeypatch):
    fixed_proposals(monkeypatch)
    calls = []

    def evaluate(parameters, repeats):
        with (tmp_path/'checkpoint.json').open(encoding='utf-8') as stream:
            assert stream.read()
        calls.append((parameters, repeats))
        if parameters == P2 and repeats == loop.R1 and calls.count((P2, loop.R1)) == 1:
            raise InterruptedError('Host deadline')
        return report(parameters, repeats, J=.65)

    with pytest.raises(InterruptedError):
        typical(tmp_path, evaluate)
    frozen_wave = loop.read(tmp_path/'checkpoint.json')['waves'][1]
    assert frozen_wave['proposals'] == [P2] and frozen_wave['records'] == []
    typical(tmp_path, evaluate)
    assert calls.count((P1, loop.R1)) == 1
    assert calls.count((P2, loop.R1)) == 2


def test_r3_residual_opens_one_expansion(tmp_path, monkeypatch):
    fixed_proposals(monkeypatch)
    calls = []

    def evaluate(parameters, repeats):
        calls.append((parameters, repeats))
        return report(parameters, repeats, J=.25 if parameters == P3 else .5,
                      margin=parameters == P3)

    result = typical(tmp_path, evaluate)
    assert [wave['expanded'] for wave in result['R1_waves']] == [False, False, True]
    assert result['selection']['parameters'] == P3
    assert calls[-1] == (P3, loop.R10)


def test_no_repeatable_gain_uses_reference_with_measured_limits(tmp_path, monkeypatch):
    fixed_proposals(monkeypatch)

    def evaluate(parameters, repeats):
        assert repeats != loop.R10
        return report(parameters, repeats, per_repeat=(-.1,.1,.1))

    result = typical(tmp_path, evaluate)
    assert len(result['R1_waves']) == 2
    assert result['selection']['parameters'] == CENTER
    assert result['recommended'] == 'frozen_reference' and result['accepted'] is False
    assert result['locked_R10_report'] == result['reference_R10_report']


def test_report_from_other_repeat_tier_or_bad_comparisons_is_rejected():
    with pytest.raises(ValueError, match='different circuit'):
        loop._normalize(report(P1, loop.R1), P1, loop.R3, TASK)
    raw = report(P1, loop.R3)
    raw['joint_better_than']['reference'] = False
    with pytest.raises(ValueError, match='comparisons'):
        loop._normalize(raw, P1, loop.R3, TASK)


def test_native_control_failure_does_not_enter_confirmation(tmp_path, monkeypatch):
    fixed_proposals(monkeypatch)
    calls = []

    def evaluate(parameters, repeats):
        calls.append((parameters, repeats))
        if parameters == P1:
            return dict(task=TASK, repeat_ids=list(repeats), parameters=P1, complete_coverage=False,
                        actual_native_objective=False, native_controls_eligible=False, J=None)
        return report(parameters,repeats)

    result = typical(tmp_path, evaluate)
    assert (P1, loop.R1) in calls and (P1, loop.R3) not in calls
    assert result['selection']['parameters'] == P2
