from dataclasses import replace

from decision.synaptic_precision import SynapticCircuit
from tools import merge_continuous_wang_hosted_feedback as feedback
from tools.propose_final_wang_fit import CHOICE_GUARDS, checked, save


def test_merge_keeps_only_real_r1_costs_in_the_optimizer_training_set(tmp_path, monkeypatch):
    objective = save(tmp_path/'objective.json', {})
    payload = save(tmp_path/'capsule.json', {})
    handoff = save(tmp_path/'handoff.json', dict(objective=objective))
    monkeypatch.setattr(feedback, 'validate_handoff', lambda _: (handoff, {'3class': {'input_capsule': payload}}))
    ref = 'yasharrs/private-wang'
    inventory = save(tmp_path/'inventory.json', dict(ref=ref, version_number=2,
                     backup_complete=True, listing_stale=False))
    center = SynapticCircuit()
    valid, excluded, waiting = [replace(center, w_plus=x).to_dict() for x in (1.71, 1.74, 1.77)]
    original = save(tmp_path/'history.json', dict(schema=feedback.SCHEMA, objective_registration=objective,
                    tasks={'3class': dict(measurements=[], nominal_observations=[], pending=[])}))

    def observation(physical, tier, passed):
        score = dict(task='3class', parameters=physical, repeat_ids=list(tier),
                     native_controls_eligible=passed, actual_native_objective=passed)
        if not passed:
            return dict(score, status='native_control_ineligible', J=None)
        return dict(score, registration_sha256=objective['sha256'], status='scored',
                    complete_coverage=True, repeats=len(tier), native_paths=540*len(tier),
                    original_observations=10800, observer_refits=0, RT_scored=False, J=1.,
                    margins=dict(choice_jsd=.02, accuracy=.1, DT=.1, C=10.),
                    guard_deltas=dict.fromkeys(CHOICE_GUARDS, 0.),
                    arms=dict(candidate=dict(metrics=dict(choice_jsd=.02, accuracy_mae=.1,
                                                          DT_mean_mae_s=.1, C_mean_mae=10.)),
                              no_image=dict(objective=dict(J=3.))))

    proof = save(tmp_path/'review.json', dict(schema=feedback.review.SCHEMA, task='3class', objective=objective['sha256'],
                 local_objective_registration=objective, input_capsule=payload, package_sha256=payload['sha256'],
                 whole_version_preserved=True, inventory=inventory, kaggle_ref=ref, kaggle_version=2,
                 measured_reports=[observation(valid, (0,), True), observation(valid, (0, 1, 2), False),
                                   observation(excluded, (0,), False)],
                 pending=dict(parameters=waiting, repeat_ids=[0]), independently_verified_pending_repeats=[]))
    result = checked(feedback.merge(original['path'], handoff['path'], [proof['path']], tmp_path/'merged'))
    task = checked(result['updated_history'])['tasks']['3class']
    assert [checked(row['score'])['J'] for row in task['measurements']] == [1.]
    assert [row['passed'] for row in task['nominal_observations']] == [True, False]
    assert task['pending'] == []
    assert task['hosted_snapshot_feedback'][0]['pending_snapshot']['parameters'] == waiting
    assert task['hosted_snapshot_feedback'][0]['paired_results'][0]['native_controls_eligible'] is False
    assert checked(original)['tasks']['3class']['measurements'] == []
