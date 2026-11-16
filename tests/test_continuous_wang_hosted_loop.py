"""Regression tests for durable one-notebook Wang search."""

from dataclasses import replace

import numpy as np
import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import continuous_wang_hosted_loop as loop


CIRCUIT = SynapticCircuit()
TASK = '3class'
CENTER = CIRCUIT.to_dict()
P1 = replace(CIRCUIT, w_plus=1.73).to_dict()
P2 = replace(CIRCUIT, w_plus=1.76).to_dict()


def report(parameters, repeats, *, cost=.6, margins=True):
    guards = dict.fromkeys(loop.prior.CHOICE_GUARDS, 0.)
    metrics = dict.fromkeys(loop.prior.ENDPOINTS, .8)
    return dict(parameters=parameters, task=TASK, repeat_ids=list(repeats), repeats=len(repeats),
                native_paths=540 * len(repeats), native_controls_eligible=True,
                complete_coverage=True, actual_native_objective=True, J=cost, reference_J=1., no_image_J=2.,
                guard_deltas=guards, matched_reference_choice_guards=dict.fromkeys(guards, True),
                joint_better_than=dict(reference=cost < 1., no_image=True),
                endpoints_within_pooled_human_margins=dict.fromkeys(loop.prior.ENDPOINTS, margins),
                per_repeat_J_delta=[-.1, -.1, .05],
                margins=dict.fromkeys(('choice_jsd', 'accuracy', 'DT', 'C'), 1.),
                arms=dict(reference=dict(metrics=metrics, objective=dict(J=1.)),
                          candidate=dict(metrics=metrics, objective=dict(J=cost)),
                          no_image=dict(objective=dict(J=2.))))


def run(work, evaluate):
    return loop.run(task=TASK, incarnation='test', initial_center=CENTER,
                    initial_measurements=[dict(parameters=CENTER, score=report(CENTER, loop.R1, cost=1.))],
                    evaluate=evaluate, work=work, baseline_R10=report(CENTER, loop.R10, cost=1., margins=False))


def test_rejected_r10_continues_and_interrupted_second_identity_resumes(tmp_path, monkeypatch):
    def propose(initial, state, *_):
        return (P1, P2)[len(state['waves'])], 'stub', []

    monkeypatch.setattr(loop, 'propose', propose)
    calls = []

    def evaluate(parameters, tier):
        calls.append((parameters, tier))
        if parameters == P2 and tier == loop.R10 and calls.count((P2, loop.R10)) == 1:
            raise TimeoutError('GPU session')
        return report(parameters, tier, margins=(parameters != P1 or tier != loop.R10))

    with pytest.raises(TimeoutError, match='GPU session'):
        run(tmp_path, evaluate)
    saved = loop.prior.read(tmp_path/'checkpoint.json')
    assert saved['R10_attempts'][0]['accepted'] is False
    assert saved['pending']['parameters'] == P2
    accepted = run(tmp_path, evaluate)
    assert accepted['selection']['parameters'] == P2
    assert accepted['accepted']
    assert [attempt['accepted'] for attempt in accepted['R10_attempts']] == [False, True]
    assert calls.count((P1, loop.R1)) == calls.count((P1, loop.R10)) == 1
    prior_calls = calls.copy()
    assert run(tmp_path, evaluate) == accepted
    assert prior_calls == calls


def test_archived_measured_score_does_not_impute_nominal_control(monkeypatch):
    seen = []

    def nominal(coords, passes, pool):
        seen.extend(passes)
        return np.ones(len(pool))

    monkeypatch.setattr(loop, 'nominal_probabilities', nominal)
    archive = [dict(parameters=CENTER, score=report(CENTER, loop.R1, cost=1.))]
    loop.propose(archive, {'waves': []}, CENTER, [dict(parameters=P1, passed=False)], [], 1234)
    assert seen == [False]
