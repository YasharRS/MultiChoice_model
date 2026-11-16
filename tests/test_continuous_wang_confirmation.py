"""Regression tests for transitions from measured R1 to native confirmation."""

from pathlib import Path

import pytest

from tools import continuous_wang_confirmation as confirm
from tools.protected_kinetic_api import bind
from tools.kaggle_parallel_vision import write_json


def seal(folder, name, payload):
    path = folder/name
    write_json(path, payload)
    return bind(path)


def test_archive_deduplicates_physical_identity_before_nomination(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm.feedback, 'measurement_circuit', lambda score: score['candidate_setting'])
    objective = seal(tmp_path, 'objective.json', {})
    physical = {'nmda_scale': .94, 'w_plus': 1.63}
    archive = seal(tmp_path, 'R3_review.json', dict(status='R3_reviewed_paired_full_corpus',
                   contributed_to_R1_BO=False, pooled_score=dict(task='4class', registration=objective,
                   repeats=3, candidate_setting=physical), eligible_to_lock=False))
    r1 = seal(tmp_path, 'R1_score.json', dict(status='scored', actual_native_objective=True,
              candidate_setting=physical))
    resolved = confirm.known_R3([archive], '4class', objective)
    assert confirm.nominate([r1], resolved, None, '4class', objective) is None


def test_verified_r3_requires_each_human_margin_before_r10(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm.feedback, 'measurement_circuit', lambda score: score['candidate_setting'])
    physical = {'nmda_scale': .94}
    limits = dict.fromkeys(confirm.FINAL_ENDPOINTS, True)
    limits['accuracy_mae'] = False
    score = dict(task='4class', registration='registration', repeats=3, candidate_setting=physical,
                 endpoints_within_pooled_human_margins=limits)
    review = seal(tmp_path, 'R3_review.json', dict(bank='paired', eligible_to_lock=True, pooled_score=score))
    report = dict(status='R3_paired_scored', score=review, bank='paired', eligible_to_lock=True,
                  task='4class', objective='registration')
    verdict = confirm.review_evidence('confirmation', report, 3, physical)
    assert verdict['status'] == 'R3_outside_human_margins'
    del limits['accuracy_mae']
    with pytest.raises(ValueError, match='all four'):
        confirm.all_endpoints_within_margins(score)


def test_technical_failure_does_not_become_scientific_rejection():
    report = dict(status='incomplete_paired_repeats', task='3class',
                  shards=[dict(eligible=False, status='verified_terminal_technical_failure')])
    assert confirm.review_evidence('confirmation', report, 10, {'nmda_scale': 1.}) is None
    report['shards'][0]['status'] = 'verified'
    assert confirm.review_evidence('confirmation', report, 10, {'nmda_scale': 1.})['status'] == \
        'R10_native_controls_failed'


def test_r10_acceptance_cannot_hide_a_failed_native_choice_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm.feedback, 'measurement_circuit', lambda score: score['candidate_setting'])
    physical = {'nmda_scale': .94}
    guards = dict.fromkeys(confirm.feedback.CHOICE_GUARDS, True)
    guards['timeout_fraction'] = False
    score = seal(tmp_path, 'score.json', dict(
        task='4class', registration='locked', repeats=10, candidate_setting=physical,
        pooled_fit_accepted=True, actual_native_objective=True,
        endpoints_within_pooled_human_margins=dict.fromkeys(confirm.FINAL_ENDPOINTS, True),
        matched_reference_choice_guards=guards, joint_better_than=dict(reference=True, no_image=True)))
    report = dict(status='R10_paired_scored', score=score, pooled_fit_accepted=True, task='4class', objective='locked')
    with pytest.raises(ValueError, match='choice safeguards'):
        confirm.review_evidence('confirmation', report, 10, physical)


def test_no_pending_r3_preserves_capacity_for_r1(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm.paired.r3.repeats, 'WORK', tmp_path)
    objective = seal(tmp_path, 'objective.json', {})
    response = confirm.advance(task='4class', objective=objective, state_root=tmp_path/'track',
                                score_receipts=[], archived_r3=[], variability=None, accounts=['available'],
                                api_python=None, numerical=None)
    assert response['status'] == 'awaiting_new_R1_evidence'
    assert response['busy_accounts'] == response['new_evidence'] == []
    assert (tmp_path/Path('track/status.json')).is_file()
