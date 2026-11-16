from contextlib import nullcontext
from datetime import datetime, timezone
import json

import pytest

from tools import watch_continuous_wang_hosted as watch


def test_session_link_is_distinct_from_exact_version_and_owner():
    selection = watch.parse_ref('https://www.kaggle.com/code/yasharrs/my-run?scriptVersionId=6543', 'yasharrs', 1)
    assert selection == dict(ref='yasharrs/my-run', version=1, session_link_id='6543')
    with pytest.raises(ValueError, match='assigned owner'):
        watch.parse_ref('other/my-run', 'yasharrs', 1)


def test_discovery_is_recent_and_only_hashes_one_unique_match(tmp_path, monkeypatch):
    notebook = tmp_path / 'kernels.ipynb'
    notebook.write_text('{"cells":[]}', encoding='utf-8')
    item = dict(notebook=watch.bind(notebook))
    checked = []
    payloads = []

    def inspect(_client, task, selection, _fingerprint):
        checked.append((task, selection['ref']))
        return dict(ref=selection['ref'], version=1) if selection['ref'].endswith('/match') else None

    def verify(_client, candidate, _item):
        payloads.append(candidate['ref'])
        return dict(verified=True)

    monkeypatch.setattr(watch, 'read_recent_runs', lambda *_: dict(status='available', runs=[
        dict(ref='yasharrs/old', last_run_at='2026-11-15T00:00:00Z'),
        dict(ref='yasharrs/other', last_run_at='2026-11-16T18:01:00Z'),
        dict(ref='yasharrs/match', last_run_at='2026-11-16T18:02:00Z')]))
    monkeypatch.setattr(watch, 'account_client', lambda *_a, **_k: nullcontext())
    monkeypatch.setattr(watch, 'exact_source', inspect)
    monkeypatch.setattr(watch, 'verify_payload', verify)
    proof, status = watch.find_saved('3class', item, None, datetime(2026, 11, 16, 18, tzinfo=timezone.utc))

    assert status == 'exact_private_saved_source_verified'
    assert checked == [('3class', 'yasharrs/other'), ('3class', 'yasharrs/match')]
    assert payloads == ['yasharrs/match']
    assert proof == dict(ref='yasharrs/match', version=1, input_readback=dict(verified=True))


def test_only_exact_log_releases_gpu_and_provisional_cost(tmp_path):
    backup = tmp_path / 'live-log.json'
    measurements = dict(task='3class', repeat_ids=[0], parameters=dict(w_plus=1.7), J=.8, status='scored')
    events = [
        {'data': 'GPU progress: 0, Tesla T4, 91, 492 | 1, Tesla T4, 83, 484', 'time': 30.21},
        {'data': json.dumps(measurements)},
        {'data': json.dumps(dict(measurements, task='4class'))},
        {'data': json.dumps(dict(measurements, J=float('nan')))},
    ]
    document = dict(schema='vision_live_log_backup_v1', source='kaggle_exact_version_log_stream',
                    ref='yasharrs/example', version_number=1, events=events)
    watch.write_json(backup, document)
    inventory = dict(live_log_backup=dict(manifest_path=str(backup), events=len(events)))
    samples, scores = watch.read_log_signals(inventory, tmp_path, '3class', 'yasharrs/example', 1)

    assert scores == [{k: v for k, v in measurements.items() if k != 'task'}]
    assert samples[0]['measured_at'] is None
    assert [device['utilization_percent'] for device in samples[0]['devices']] == [91, 83]
    assert watch.read_log_signals(inventory, tmp_path, '3class', 'yasharrs/other', 1) == ([], [])
    assert watch.read_log_signals(inventory, tmp_path, '3class', 'yasharrs/example', 2) == ([], [])


def test_resume_pins_identity_and_preserves_queued_snapshot(tmp_path, monkeypatch):
    calls = []

    def find(*_):
        calls.append('discover')
        return dict(ref='yasharrs/example', version=1), 'exact_private_saved_source_verified'

    def backup(job, saved, _root):
        calls.append((job['kernel_slug'], saved['version_number']))
        return dict(ref=saved['ref'], version_number=1, status='awaiting_publication', session_status='QUEUED',
                    checked_at='2026-11-16T18:00:00Z', available_files=0, downloaded_files=0)

    bundle = tmp_path / 'handoff.json'
    watch.write_json(bundle, {})
    monkeypatch.setattr(watch, 'find_saved', find)
    monkeypatch.setattr(watch, 'one', backup)
    first = watch.observe_task('3class', {}, watch.bind(bundle), tmp_path)
    second = watch.observe_task('3class', {}, watch.bind(bundle), tmp_path)

    assert first == second
    assert first['status'] == 'QUEUED'
    assert first['gpu_samples'] == [] and first['gpu_fresh'] is False
    assert first['provisional_scores'] == []
    assert calls == ['discover', ('yasharrs/example', 1), ('yasharrs/example', 1)]
    with pytest.raises(ValueError, match='different exact version'):
        watch.observe_task('3class', {}, watch.bind(bundle), tmp_path, watch.parse_ref('yasharrs/example', 'yasharrs', 2))
