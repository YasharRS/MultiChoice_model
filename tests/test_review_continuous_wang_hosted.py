"""Independent audit guards for the continuous hosted checkpoint."""

from dataclasses import replace
from hashlib import sha256
import json

import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import review_continuous_wang_hosted as review


CENTER = SynapticCircuit()
FIRST = replace(CENTER, w_plus=1.71).to_dict()
SECOND = replace(CENTER, w_plus=1.74).to_dict()
PROTOCOL = dict(nominal_observations=[], archived_R3_resolved=[], reservations=[],
                initial_measurements=[dict(parameters=CENTER.to_dict())])


def report(parameters, tier, *, pass_margins=True):
    guards = dict.fromkeys(review.search.prior.CHOICE_GUARDS, 0.)
    endpoints = dict.fromkeys(review.search.prior.ENDPOINTS, pass_margins)
    return dict(parameters=parameters, repeat_ids=list(tier), J=.5, reference_J=1., no_image_J=2.,
                pooled_fit_accepted=len(tier) == 10 and pass_margins,
                actual_native_objective=True, complete_coverage=True, native_controls_eligible=True,
                endpoints_within_pooled_human_margins=endpoints, guard_deltas=guards,
                matched_reference_choice_guards=dict.fromkeys(guards, True),
                joint_better_than=dict(no_image=True, reference=True),
                per_repeat_J_delta=[-.2, -.2, .1] if tier == review.R3 else [])


def wave(index, physical):
    return dict(number=index, expanded=False, proposals=[physical],
                records=[dict(parameters=physical, score=report(physical, review.R1))])


def test_interrupted_r3_is_pending_and_cannot_gain_a_cost():
    state = dict(waves=[wave(1, FIRST)], R3=[], R10_attempts=[], final=None,
                 pending=dict(parameters=FIRST, repeat_ids=list(review.R3)))
    measured, pending, accepted = review.verify_order(
        state, CENTER.to_dict(), PROTOCOL, None, {}, lambda row, _: row['score'])
    assert len(measured) == 1 and pending == state['pending']
    assert accepted is None


def test_next_r1_cannot_skip_required_previous_r3():
    state = dict(waves=[wave(1, FIRST), wave(2, SECOND)], R3=[], R10_attempts=[], final=None,
                 pending=dict(parameters=SECOND, repeat_ids=list(review.R3)))
    with pytest.raises(ValueError, match='R3 is missing or out of sequence'):
        review.verify_order(state, CENTER.to_dict(), PROTOCOL, None, {}, lambda row, _: row['score'])


def test_rejected_r10_can_precede_the_next_circuit_but_cannot_be_labeled_accepted():
    r3 = dict(parameters=FIRST, score=report(FIRST, review.R3), improved_pairs=2, eligible_to_lock=True)
    r10 = dict(parameters=FIRST, score=report(FIRST, review.R10, pass_margins=False), accepted=False)
    state = dict(waves=[wave(1, FIRST), wave(2, SECOND)], R3=[r3], R10_attempts=[r10], final=None,
                 pending=dict(parameters=SECOND, repeat_ids=list(review.R3)))
    scores, _, decision = review.verify_order(
        state, CENTER.to_dict(), PROTOCOL, None, {}, lambda row, _: row['score'])
    assert len(scores) == 4 and decision is None
    r10['accepted'] = True
    with pytest.raises(ValueError, match='R10 margin'):
        review.verify_order(state, CENTER.to_dict(), PROTOCOL, None, {}, lambda row, _: row['score'])


def test_local_target_comparison_does_not_treat_bool_as_a_number():
    assert review.compare_values({'observations': [10. + 1e-13]}, {'observations': [10.]})
    assert not review.compare_values({'verified': [True]}, {'verified': [1]})


def test_checkpoint_digest_can_reconcile_only_equivalent_worker_no_image_arm():
    def arm(jsd):
        return dict(metrics=dict(choice_jsd=jsd), objective=dict(J=2.))

    local = dict(baseline_R10=dict(arms=dict(no_image=arm(.29753993326119366)), no_image_J=2.))
    worker_arm = arm(.2975399332611936)
    worker = dict(baseline_R10=dict(arms=dict(no_image=worker_arm), no_image_J=2.))
    score = dict(actual_native_objective=True, arms=dict(no_image=worker_arm), no_image_J=2.)
    state = dict(waves=[dict(records=[dict(score=score)])], R3=[], R10_attempts=[],
                 specification=review.search.prior.digest(worker))
    assert review.verify_specification(state, local) == 'exact_worker_digest_with_equivalent_no_image_arm'
    assert review.verify_specification(state, worker) == 'exact_local_recomputation'
    altered = dict(score, arms=dict(no_image=arm(.30)))
    state['R3'] = [dict(score=altered)]
    with pytest.raises(ValueError, match='Checkpoint search inputs changed'):
        review.verify_specification(state, local)


def test_audit_accepts_exact_resumed_version_with_same_artifact_hash_guards(tmp_path, monkeypatch):
    ref = 'hmohammadi03/wang-resumable'
    job = 'hosted-4class'
    directory = tmp_path / 'artifact_backups' / job / sha256(ref.encode()).hexdigest()[:12] / 'v2'
    local = directory / 'source_identity.json'
    local.parent.mkdir(parents=True)
    local.write_bytes(b'{}')
    inventory = tmp_path / 'artifact_inventory' / (job + '.json')
    inventory.parent.mkdir()
    inventory.write_text(json.dumps(dict(
        schema='vision_artifact_inventory_v1', job=job, account='hmohammadi03', ref=ref,
        version_number=2, backup_complete=True, local_directory=str(directory),
        files=[dict(name='wang_fit/source_identity.json', backup_status='verified', local_path=str(local),
                    downloaded_bytes=2, sha256=sha256(b'{}').hexdigest())])), encoding='utf-8')

    def read_preserved_result(_package, _hash, root, **_kwargs):
        return dict(artifact=(root / 'source_identity.json').read_text())

    monkeypatch.setattr(review, 'audit', read_preserved_result)
    result = review.audit_inventory(None, None, inventory, ref, 2, registration=None)
    assert result['artifact'] == '{}' and result['whole_version_preserved'] and result['kaggle_version'] == 2
    with pytest.raises(ValueError, match='Inventory identity mismatch: version_number'):
        review.audit_inventory(None, None, inventory, ref, 1, registration=None)
