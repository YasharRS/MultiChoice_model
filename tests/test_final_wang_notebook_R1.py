from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import final_wang_notebook_R1 as stage
from tools.propose_final_wang_fit import SCHEMA, save


def config(tmp_path, *, complete=False):
    task = '3class'
    objective = save(tmp_path/'objective.json', {'frozen': True})
    history = save(tmp_path/'history.json', dict(schema=SCHEMA, objective_registration=objective,
        tasks={task: dict(measurements=[], pending=[], reservations=[],
                          screened_R1_scores=[{'proof': 'present'}] if complete else [])}))
    variability = save(tmp_path/'variability.json', dict(registration=objective))
    return dict(task=task, history=history, variability=variability, accounts=['yshahir'],
                active_r1=[], initial_followup_already_started=complete)


def test_read_only_preflight_creates_no_run_directory(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('Read-only preflight must not start a child')

    monkeypatch.setattr(stage.subprocess, 'Popen', fail)
    result = stage.step(config(tmp_path), tmp_path/'stage', api_python=None, numerical=None, launch=False)
    assert result['status'] == 'preflight_passed'
    assert not (tmp_path/'stage').exists()


def test_reject_unsubmitted_external_preparation(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg['active_r1'] = [{'preparation': {'path': 'notebook', 'sha256': 'placeholder'}}]
    monkeypatch.setattr(stage, '_attempt', lambda *args: (
        {'parameters': {}}, SimpleNamespace(saved=lambda: {'version_number': None})))
    with pytest.raises(ValueError, match='already have an exact audited version'):
        stage.inspect_config(cfg)


def test_completed_bounded_r1_resumes_without_dispatch(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('Completed bounded R1 must not start a duplicate wave')

    monkeypatch.setattr(stage, '_start', fail)
    cfg = config(tmp_path, complete=True)
    path = tmp_path/'stage'
    for _ in range(2):
        status = stage.step(cfg, path, api_python=None, numerical=None, launch=True)
        assert status['status'] == 'ready_for_confirmation'
        assert status['history'] == cfg['history']
        assert status['local_events'] == []


def test_inflight_submission_intent_is_not_a_new_request(tmp_path, monkeypatch):
    control = tmp_path/'controller.json'
    preparation = {'path': 'prepared', 'sha256': 'placeholder'}
    save(control, dict(preparation=preparation, status='submitting_exact_v1', submission_intent=True))
    shard = SimpleNamespace(preparation=preparation, receipt=control, work=tmp_path/'job',
                            saved=lambda: {'version_number': None})
    attempt = tmp_path/'job-run'
    monkeypatch.setattr(stage, 'CHILDREN', {attempt: SimpleNamespace(poll=lambda: None)})
    monkeypatch.setattr(stage, '_start', lambda *args: False)
    assert stage._result({'owned_by_notebook': True}, shard, tmp_path, Path('python'), Path('api')) == (
        'awaiting_exact_submission', None)
    stage.CHILDREN[attempt] = SimpleNamespace(poll=lambda: 2)
    assert stage._result({'owned_by_notebook': True}, shard, tmp_path, Path('python'), Path('api'))[0] == (
        'needs_local_review')


def test_expansion_requires_residual_error_and_paired_proof(tmp_path):
    task = '4class'
    objective = save(tmp_path/'frozen.json', {'frozen': True})
    bank = save(tmp_path/'bank.json', dict(task=task, status='verified', repeat_ids=[0, 1, 2],
                                          native_controls_eligible=True, physical_parameters={'w_plus': 1.55}))
    pooled = dict(registration=objective, task=task, repeats=3, complete_coverage=True, eligible_for_promotion=True,
                  candidate_setting=dict(circuit={'w_plus': 1.55}),
                  endpoints_within_pooled_human_margins={'choice_jsd': True})
    review = dict(status='R3_reviewed_paired_full_corpus', bank=bank, eligible_to_lock=True, improved_pairs=2,
                  pooled_score=pooled)
    refused = save(tmp_path/'r3_already_accurate.json', review)
    with pytest.raises(ValueError, match='residual behavioral error'):
        stage._expansion_allowed(refused, objective, task)
    pooled['endpoints_within_pooled_human_margins']['choice_jsd'] = False
    accepted = save(tmp_path/'r3_unresolved_margin.json', review)
    assert stage._expansion_allowed(accepted, objective, task) == review


def test_external_failure_without_bank_is_exposed_as_review(tmp_path):
    status = tmp_path/'old_exact_watcher'/'status.json'
    status.parent.mkdir()
    save(status, {'status': 'needs_local_review', 'error': 'verify the local report'})
    assert stage._external_collection_state({'external_status': str(status)}) == (
        'needs_local_review', 'verify the local report')


def test_orphaned_external_wait_is_not_reported_as_live(tmp_path):
    status = tmp_path/'old_exact_watcher'/'status.json'
    status.parent.mkdir()
    save(status, {'status': 'awaiting_exact_terminal_preservation'})
    assert stage._external_collection_state({'external_status': str(status)})[0] == 'needs_local_review'


def test_repeat_reservation_keeps_account_busy_until_own_shard_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, 'RUNS', tmp_path)
    prepared = tmp_path/'final-wang-repeat'
    prepared.mkdir()
    save(prepared/'deployment.json', {'jobs': {'one': dict(account='yshahir', version_number=None)}})
    save(prepared/'notebook_repeat_reservation.json', {'owner': 'same study'})
    accounts = ['yshahir', 'yasharrs']
    assert stage.available_accounts(accounts) == ['yasharrs']
    assert stage.available_accounts(accounts, exclude_run=prepared) == accounts
