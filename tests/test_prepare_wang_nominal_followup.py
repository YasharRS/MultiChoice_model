from dataclasses import replace

from decision.synaptic_precision import SynapticCircuit
from tools import prepare_wang_nominal_followup as followup
from tools.propose_final_wang_fit import CHOICE_GUARDS, save


def test_anchor_uses_repeat_qualified_margin_improvement_before_joint_cost(tmp_path):
    objective = save(tmp_path/'objective.json', {})
    center = SynapticCircuit()
    lower_cost = replace(center, w_plus=1.71).to_dict()
    closer_margin = replace(center, w_plus=1.73).to_dict()
    failed_control = replace(center, w_plus=1.75).to_dict()

    def observed(physical, cost, jsd, passed=True):
        return dict(task='3class', parameters=physical, repeat_ids=[0, 1, 2], repeats=3, complete_coverage=True,
                    native_controls_eligible=passed, actual_native_objective=passed, J=cost,
                    arms=dict(candidate=dict(metrics=dict(choice_jsd=jsd, accuracy_mae=.02,
                        DT_mean_mae_s=.06, C_mean_mae=8.)), reference=dict(objective=dict(J=1.2)),
                        no_image=dict(objective=dict(J=5.))),
                    margins=dict(choice_jsd=.02, accuracy=.1, DT=.2, C=10.),
                    guard_deltas=dict.fromkeys(CHOICE_GUARDS, 0.),
                    matched_reference_choice_guards=dict.fromkeys(CHOICE_GUARDS, True),
                    endpoints_within_pooled_human_margins=dict(choice_jsd=False, accuracy_mae=True,
                        DT_mean_mae_s=True, C_mean_mae=True), per_repeat_J_delta=[-.2, -.1, .05])

    near = observed(closer_margin, 1.1, .04)
    payload = dict(schema=followup.hosted.SCHEMA, task='3class', local_objective_registration=objective,
                   whole_version_preserved=True)
    first = save(tmp_path/'older.json', dict(payload, measured_reports=[near]))
    latest = save(tmp_path/'newer.json', dict(payload, measured_reports=[near,
        observed(lower_cost, .95, .06), observed(failed_control, .8, .021, False)]))
    state = dict(incumbent_parameters=center.to_dict(), nominal_observations=[
        dict(parameters=p, passed=p != failed_control) for p in (lower_cost, closer_margin, failed_control)],
        hosted_snapshot_feedback=[{'review': first}, {'review': latest}])
    ranked = followup.anchor_candidates(state, objective, '3class')
    assert [row['parameters'] for row in ranked] == [closer_margin, lower_cost]
    assert ranked[0]['paired_wins'] == 2
