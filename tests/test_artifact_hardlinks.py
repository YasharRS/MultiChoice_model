"""Disk reduction must retain exact archived bytes, names and inventory hashes."""
import hashlib,os
from pathlib import Path
import pytest
from behavioral.pilot.common import write,sha
from tools import deduplicate_verified_artifacts as module


def test_archive_paths_and_bytes_remain_after_storage_deduplication(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    work=tmp_path/'work';paths=[work/'one/x.npz',work/'two/y.npz'];data=b'abcde'*220000
    for p in paths:p.parent.mkdir(parents=True);p.write_bytes(data)
    inventory=work/'one/artifact_inventory/job.json'
    write(inventory,dict(backup_complete=True,session_status='COMPLETE',files=[dict(local_path=str(p),sha256=sha(p)) for p in paths]))
    original=sha(inventory);result=module.deduplicate([work/'one'],work/'receipt.json',apply=True)
    assert all(p.read_bytes()==data for p in paths) and os.path.samefile(*paths)
    assert result['physical_bytes_freed']==len(data) and sha(inventory)==original


def test_no_unverified_or_outside_workspace_files_are_replaced(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    work=tmp_path/'work';inventory=work/'artifact_inventory/job.json';outside=tmp_path/'outside.npz';outside.write_bytes(b'unchanged')
    write(inventory,dict(backup_complete=True,session_status='COMPLETE',files=[dict(local_path=str(outside),sha256=sha(outside))]))
    with pytest.raises(ValueError,match='escapes'):module.deduplicate([work],work/'receipt.json',apply=True)
    assert outside.read_bytes()==b'unchanged'


@pytest.mark.skipif(os.name!='nt',reason='Windows extended-length spelling')
def test_extended_length_inventory_paths_remain_inside_workspace(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    work=tmp_path/'work';paths=[work/'one/x.npz',work/'two/y.npz'];data=b'xyz'*400000
    for p in paths:p.parent.mkdir(parents=True);p.write_bytes(data)
    write(work/'artifact_inventory/job.json',dict(backup_complete=True,session_status='COMPLETE',
        files=[dict(local_path='\\\\?\\'+str(p),sha256=sha(p)) for p in paths]))
    r=module.deduplicate([work],work/'receipt.json',apply=True)
    assert r['physical_bytes_freed']==len(data) and os.path.samefile(*paths)


def test_wheel_only_preservation_excludes_models_even_if_the_bytes_match(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(module,'ROOT',repo)
    work=tmp_path/'work';data=b'dependency'*150000
    paths=[work/name for name in ('a.whl','b.whl','a.net','b.net')]
    for p in paths:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    inventory=work/'artifact_inventory/job.json';write(inventory,dict(backup_complete=True,session_status='COMPLETE',
        files=[dict(local_path=str(p),sha256=sha(p)) for p in paths]))
    before=sha(inventory)
    r=module.deduplicate([work],work/'receipt.json',apply=True,wheels_only=True)
    assert os.path.samefile(*paths[:2]) and not os.path.samefile(*paths[2:])
    assert all(p.read_bytes()==data for p in paths) and sha(inventory)==before
    assert r['wheel_dependencies_only'] and r['physical_bytes_freed']==len(data)
