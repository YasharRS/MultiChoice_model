from decision.synaptic_precision import SynapticCircuit
from tools.control_final_wang_feedback import CHOICE_GUARDS, OUTCOMES, native_repeat_scale, rank_for_R3


def measurement(name, delta, **guards):
    score = dict(J=1 + delta, arms=dict(candidate={'objective': {'J': 1 + delta}},
                                       reference={'objective': {'J': 1.}}),
                 guard_deltas={**dict.fromkeys(CHOICE_GUARDS, 0.), **guards},
                 candidate_setting={'circuit': SynapticCircuit().to_dict()})
    return {'sha256': name}, score


def test_R3_preserves_marginal_R1_and_rejects_material_deterioration():
    scores = [measurement('improved', -.1), measurement('near', .01, max_response_bias=.01),
              measurement('worse', -.03, max_response_bias=.06)]
    picked = {item['score']['sha256']: item for item in rank_for_R3(scores,dict.fromkeys(OUTCOMES,.02))}
    assert picked['improved']['promote_to_R3']
    assert picked['near']['promote_to_R3']
    assert picked['near']['additional_repeat_ids'] == [1,2]
    assert not picked['worse']['promote_to_R3']


def test_reference_with_no_ties_does_not_define_tie_variance_for_other_circuits():
    guide = native_repeat_scale([dict(J=j, **dict.fromkeys(CHOICE_GUARDS,0.)) for j in (1.,1.01,1.02)])
    [out] = rank_for_R3([measurement('one_tie',-.01,tie_fraction=1/720)],guide)
    assert guide['tie_fraction'] == 0.
    assert out['promote_to_R3'] and out['status'] == 'unresolved_near_R1_boundary'


def test_missing_own_reference_variance_keeps_a_bounded_unresolved_shortlist():
    rows = rank_for_R3([measurement('a', -.02, accuracy_mae=.01),
                       measurement('b', -.01, accuracy_mae=.01), measurement('c', .03)],None)
    assert [r['promote_to_R3'] for r in rows] == [True, True, False]
    assert [r['status'] for r in rows] == ['unresolved_no_task_specific_repeat_guide',
                                          'unresolved_no_task_specific_repeat_guide',
                                          'no_R1_improvement_to_confirm']
