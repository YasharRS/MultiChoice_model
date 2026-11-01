import hashlib,json,os
from pathlib import Path
from tools.consolidate_immutable_artifacts import consolidate


def inventory(work,job,payload,recorded=None,outside=None):
    root=work/job;folder=root/'artifact_backups'/job/'v1';folder.mkdir(parents=True)
    file=outside or folder/'data.bin';file.write_bytes(payload)
    inv=root/'artifact_inventory/job.json';inv.parent.mkdir()
    sha=hashlib.sha256(payload if recorded is None else recorded).hexdigest()
    inv.write_text(json.dumps(dict(schema='vision_artifact_inventory_v1',status='backed_up',backup_complete=True,session_status='COMPLETE',
        files=[dict(local_path=str(file),backup_status='verified',downloaded_bytes=len(payload),sha256=sha)])))
    return file


def test_duplicate_immutable_payloads_keep_both_paths_and_all_bytes(tmp_path):
    work=tmp_path/'work';work.mkdir();a=inventory(work,'a',b'exact data');b=inventory(work,'b',b'exact data')
    r=consolidate(work,work/'receipt.json',apply=True,minimum_bytes=1,target_free_bytes=10**20)
    assert r['replaced_logical_files']==1 and r['unique_payloads_removed']==0 and r['logical_paths_removed']==0
    assert a.read_bytes()==b.read_bytes()==b'exact data' and os.path.samefile(a,b)
    second=consolidate(work,work/'second.json',apply=True,minimum_bytes=1,target_free_bytes=10**20)
    assert second['replaced_logical_files']==0


def test_changed_or_outside_bytes_are_never_consolidated(tmp_path):
    work=tmp_path/'work';work.mkdir();a=inventory(work,'a',b'good data')
    bad=inventory(work,'b',b'bad_ data',recorded=b'good data');outside=tmp_path/'outside.bin';inventory(work,'c',b'good data',outside=outside)
    r=consolidate(work,work/'receipt.json',apply=True,minimum_bytes=1,target_free_bytes=10**20)
    assert r['replaced_logical_files']==0 and bad.read_bytes()==b'bad_ data'
    assert not os.path.samefile(a,outside)
