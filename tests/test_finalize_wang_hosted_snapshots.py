import json

import pytest

from tools import finalize_wang_hosted_snapshots as finalize


def test_waits_for_complete_exact_backup_then_freezes_bytes(tmp_path):
    binding = dict(path='handoff.json', sha256='a')
    task = '3class'
    ref = 'yasharrs/exact'
    root = tmp_path/task
    path = root/'artifact_inventory'/'hosted-3class.json'
    path.parent.mkdir(parents=True)
    (root/'exact_saved_run.json').write_text(json.dumps(dict(task=task, handoff=binding, version=3,
                owner='yasharrs', ref=ref)), encoding='utf-8')
    row = dict(ref=ref, account='yasharrs', version_number=3, session_status='RUNNING',
               backup_complete=False, listing_stale=False, available_files=5, downloaded_files=2)
    path.write_text(json.dumps(row), encoding='utf-8')
    assert not finalize.backup_ready(task, tmp_path, binding, 3)
    with pytest.raises(ValueError, match='exact backup is incomplete'):
        finalize.freeze_inventory(path)
    row.update(session_status='COMPLETE', backup_complete=True, downloaded_files=5)
    path.write_text(json.dumps(row), encoding='utf-8')
    assert finalize.backup_ready(task, tmp_path, binding, 3)
    original = path.read_bytes()
    sealed = finalize.freeze_inventory(path)
    assert sealed.parent == path.parent and sealed.read_bytes() == original
    assert finalize.freeze_inventory(path) == sealed
    path.write_text(json.dumps(dict(row, checked_at='refreshed')), encoding='utf-8')
    assert sealed.read_bytes() == original
    with pytest.raises(ValueError, match='another exact version'):
        finalize.backup_ready(task, tmp_path, binding, 4)
