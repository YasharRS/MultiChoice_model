import hashlib,json,os
import pytest
from pathlib import Path
from tools.consolidate_immutable_artifacts import consolidate
from tools.vision_artifacts import _io_path


def inventory(work,job,payload,recorded=None,outside=None):
    root=work/job;folder=root/'artifact_backups'/job/'v1';_io_path(folder).mkdir(parents=True)
    file=outside or folder/'data.bin';_io_path(file).write_bytes(payload)
    inv=root/'artifact_inventory/job.json';_io_path(inv.parent).mkdir()
    sha=hashlib.sha256(payload if recorded is None else recorded).hexdigest()
    _io_path(inv).write_text(json.dumps(dict(schema='vision_artifact_inventory_v1',status='backed_up',backup_complete=True,
        session_status='COMPLETE',listing_stale=False,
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


def test_explicit_inventory_scope_leaves_unlisted_backups_untouched(tmp_path):
    work=tmp_path/'work';work.mkdir();a=inventory(work,'a',b'identical');b=inventory(work,'b',b'identical')
    other=inventory(work,'unlisted',b'identical')
    chosen=[work/job/'artifact_inventory/job.json' for job in ('a','b')]
    report=consolidate(work,work/'receipt.json',apply=True,minimum_bytes=1,target_free_bytes=10**20,
                       inventory_paths=chosen)
    assert report['replaced_logical_files']==1 and os.path.samefile(a,b)
    assert not os.path.samefile(a,other)
    with pytest.raises(ValueError,match='complete exact backups'):
        consolidate(work,work/'missing.json',inventory_paths=[work/'c/artifact_inventory/job.json'])


def test_deep_windows_backup_paths_keep_both_payloads(tmp_path):
    work=tmp_path/('long-workspace-'+'x'*100);_io_path(work).mkdir()
    a=inventory(work,'a'+'x'*35,b'unchanged immutable source')
    b=inventory(work,'b'+'x'*35,b'unchanged immutable source')
    assert len(str(a))>260
    r=consolidate(work,work/'receipt.json',apply=True,minimum_bytes=1,target_free_bytes=10**20)
    assert r['replaced_logical_files']==1 and not any(x['status']=='skipped_error' for x in r['records'])
    assert os.path.samefile(_io_path(a),_io_path(b))
    assert _io_path(a).read_bytes()==_io_path(b).read_bytes()==b'unchanged immutable source'


def test_explicit_immutable_array_cache_needs_a_terminal_published_byte_equivalent(tmp_path):
    work=tmp_path/'work';work.mkdir();payload=b'\x93NUMPYimmutable array bytes'
    canonical=inventory(work,'a',payload)
    cache=work/'old_probe/_arrays';cache.mkdir(parents=True);x=cache/('x_'+'a'*24+'.npy');x.write_bytes(payload)
    unique=cache/('x_'+'b'*24+'.npy');unique.write_bytes(b'\x93NUMPYunique old array bytes')
    model=cache/'model.npy';model.write_bytes(payload)
    r=consolidate(work,work/'receipt.json',apply=True,minimum_bytes=1,target_free_bytes=10**20,array_cache_roots=[cache.parent])
    assert r['replaced_logical_files']==1 and r['unique_payloads_removed']==0
    assert os.path.samefile(canonical,x) and x.read_bytes()==payload
    assert not os.path.samefile(canonical,model) and unique.read_bytes()==b'\x93NUMPYunique old array bytes'
    with pytest.raises(ValueError,match='inside'):consolidate(work,work/'outside.json',array_cache_roots=[tmp_path])
