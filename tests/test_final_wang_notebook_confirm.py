"""Offline notebook confirmation tests using synthetic control receipts."""

from pathlib import Path
from types import SimpleNamespace

from tools import final_wang_notebook_confirm as stage
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind, read


def file(root, name, value):
    path = root/name
    write_json(path, value)
    return bind(path)


def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(stage.r3.repeats, 'WORK', tmp_path)
    return dict(task='4class', objective=file(tmp_path, 'objective.json', {}), accounts=['private_gpu'],
                reference_score=file(tmp_path, 'reference.json', {}))


def feedback(tmp_path, config, shortlist=()):
    return file(tmp_path, 'feedback.json', dict(task=config['task'], objective=config['objective'],
                status='R1_feedback_reviewed', archive_replay=False, R3_shortlist=list(shortlist)))


def test_no_r1_does_not_select_reference(tmp_path, monkeypatch):
    config = settings(tmp_path, monkeypatch)
    result = stage.step(config, tmp_path/'output', r1_feedback=None, api_python=None,
                        numerical=None, r1_complete=False)
    assert result['status'] == 'waiting_for_R1_evidence'
    assert not (tmp_path/'output'/'identity').exists()


def test_reference_receipt_reused_only_after_reconciled_search(tmp_path, monkeypatch):
    config = settings(tmp_path, monkeypatch)
    called = []

    def lock(path, task, output, **fields):
        called.append(fields)
        return file(output, stage.r10.LOCK_NAME, dict(task=task, objective=config['objective'],
                    status='locked', identity_kind='frozen_reference', selection=config['reference_score'],
                    selection_reason=fields['reference_reason'], R10_reference_acceptance_thresholds_met=False))

    monkeypatch.setattr(stage.r10, 'lock_identity', lock)
    arguments = dict(r1_feedback=feedback(tmp_path, config), api_python=None, numerical=None)
    result = stage.step(config, tmp_path/'output', **arguments)
    assert result['status'] == 'confirmation_complete'
    assert result['selection_kind'] == 'frozen_reference'
    assert result['scientific_acceptance'] is False
    assert result['bank'] is None
    assert stage.step(config, tmp_path/'output', **arguments) == result
    assert len(called) == 1


def test_inherited_preparation_is_never_dispatched(tmp_path, monkeypatch):
    preparation = file(tmp_path, 'prep.json', {})
    job = SimpleNamespace(preparation=preparation, receipt=tmp_path/'unknown_receipt.json',
                          job=dict(kernel_slug='private_gpu/test', account='private_gpu'), repeats=(1, 2),
                          saved=lambda: dict(version_number=None, status='PREPARED_NOT_SUBMITTED'))
    index = Path(file(tmp_path, 'index.json', dict(preparations=[dict(preparation=preparation)]))['path'])
    monkeypatch.setattr(stage.repeat, 'prepared_shards', lambda paths: (None, None, None, None, [job], None))
    monkeypatch.setattr(stage, 'start_worker', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('submit')))
    rows = stage.shard_progress([index], tmp_path/'output', None, True, [index])
    assert rows == [dict(ref='private_gpu/test', account='private_gpu', repeat_ids=[1, 2],
                         controller_phase='awaiting_exact_controller', exact_status='PREPARED_NOT_SUBMITTED', ready=False)]


def test_dry_run_cannot_dispatch_locally_prepared_wave(tmp_path, monkeypatch):
    preparation = file(tmp_path, 'prep.json', {})
    job = SimpleNamespace(preparation=preparation, receipt=tmp_path/'absent.json',
                          job=dict(kernel_slug='private_gpu/test', account='private_gpu'), repeats=(1, 2),
                          saved=lambda: dict(version_number=None, status='PREPARED_NOT_SUBMITTED'))
    monkeypatch.setattr(stage.repeat, 'prepared_shards', lambda paths: (None, None, None, None, [job], None))
    monkeypatch.setattr(stage, 'start_worker', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('submit')))
    rows = stage.shard_progress([], tmp_path/'output', None, False, [])
    assert rows[0]['controller_phase'] == 'awaiting_exact_controller'
    assert 'action' not in rows[0]


def test_residual_error_requests_expansion_after_repeatable_gain(tmp_path, monkeypatch):
    config = settings(tmp_path, monkeypatch)
    bank = file(tmp_path, 'bank.json', {})
    reviewed = file(tmp_path, 'R3_review.json', dict(status='R3_reviewed_paired_full_corpus', bank=bank,
                    eligible_to_lock=True, pooled_score=dict(J=.7,
                    endpoints_within_pooled_human_margins={'relative': False})))
    previous = file(tmp_path, 'confirmation.json', {})
    index = file(tmp_path, 'index.json', dict(task=config['task'], candidate=dict(objective=config['objective'],
                 score={'sha256': 'this-candidate'})))
    config['existing_r3_indices'] = [index]
    monkeypatch.setattr(stage, 'shard_progress', lambda *args: [dict(ready=True, controller_phase='native_artifacts_preserved')])
    report = dict(status='R3_paired_scored', score=reviewed, bank=bank, eligible_to_lock=True)
    monkeypatch.setattr(stage, 'collect_ready', lambda *args: (previous, report))
    result = stage.step(config, tmp_path/'output', r1_feedback=feedback(tmp_path, config), api_python=None, numerical=None)
    assert result['status'] == 'expanded_R1_requested'
    assert result['expanded_review'] == reviewed
    assert read(tmp_path/'output'/'status.json') == result
    assert not (tmp_path/'output'/'identity').exists()
