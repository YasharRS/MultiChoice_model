from pathlib import Path
import json,os
import pytest
from tools.apply_immutable_storage_preview import apply,digest


def setup(tmp_path):
    workspace=tmp_path/'work';run=workspace/'run';folder=run/'artifact_backups/job/v1';folder.mkdir(parents=True)
    canonical=folder/'canonical.bin';duplicate=folder/'duplicate.bin'
    canonical.write_bytes(b'synthetic immutable bytes');duplicate.write_bytes(canonical.read_bytes())
    key=digest(canonical);size=canonical.stat().st_size
    inventory=run/'artifact_inventory/job.json';inventory.parent.mkdir()
    inventory.write_text(json.dumps(dict(schema='vision_artifact_inventory_v1',status='backed_up',backup_complete=True,
        session_status='COMPLETE',files=[dict(local_path=str(p),sha256=key,downloaded_bytes=size,backup_status='verified')
        for p in (canonical,duplicate)])))
    preview=workspace/'preview.json';preview.write_text(json.dumps(dict(schema='immutable_backup_storage_preservation_v1',
        mode='preview',workspace=str(workspace),inventories=[dict(path=str(inventory),sha256=digest(inventory))],
        records=[dict(status='proposed',path=str(duplicate),canonical=str(canonical),bytes=size,sha256=key)])))
    return workspace,canonical,duplicate,preview


def test_actual_duplicate_paths_and_full_streams_survive(tmp_path):
    workspace,canonical,duplicate,preview=setup(tmp_path)
    result=apply(preview,workspace/'receipt.json',target_free=10**20)
    assert os.path.samefile(canonical,duplicate) and canonical.read_bytes()==duplicate.read_bytes()
    assert len(result['records'])==1 and result['logical_paths_removed']==result['unique_payloads_removed']==0
    with pytest.raises(ValueError):apply(preview,workspace/'receipt.json')


def test_active_root_or_changed_inventory_cannot_be_replaced(tmp_path):
    workspace,canonical,duplicate,preview=setup(tmp_path)
    assert not apply(preview,workspace/'exclude.json',exclude=[canonical.parents[3]])['records']
    assert not os.path.samefile(canonical,duplicate)
    inv=workspace/'run/artifact_inventory/job.json';inv.write_text(inv.read_text()+'\n')
    assert not apply(preview,workspace/'stale.json')['records']
    assert not os.path.samefile(canonical,duplicate)


def test_changed_payload_is_preserved_with_explicit_failed_receipt(tmp_path):
    workspace,canonical,duplicate,preview=setup(tmp_path);duplicate.write_bytes(b'changed unique bytes')
    receipt=workspace/'failed.json'
    with pytest.raises(ValueError,match='stream changed'):apply(preview,receipt)
    assert duplicate.read_bytes()==b'changed unique bytes' and not os.path.samefile(canonical,duplicate)
    assert json.loads(receipt.read_text())['status']=='failed_preserved'
