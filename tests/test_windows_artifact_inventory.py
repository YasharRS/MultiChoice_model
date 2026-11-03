"""Long OS paths cannot bypass canonical scope, byte counts or SHA256."""
from pathlib import Path
import hashlib,json
import pytest
from tools.collect_kaggle_wang_results import Inventory
from tools.windows_artifact_inventory import WindowsArtifactInventory,verify_source
from tools.vision_artifacts import _io_path


def fixture(root):
    job=dict(job='job',account='owner',kernel_slug='owner/example')
    deployment=dict(version_number=1)
    folder=(root/'artifact_backups/job'/hashlib.sha256(job['kernel_slug'].encode()).hexdigest()[:12]/'v1').resolve()
    local=folder/('a'*160+'.json')
    _io_path(local).parent.mkdir(parents=True)
    data=b'{"state":"ok"}'
    _io_path(local).write_bytes(data)
    value=dict(schema='vision_artifact_inventory_v1',job=job['job'],account=job['account'],
        ref=job['kernel_slug'],version_number=1,local_directory=str(folder),
        files=[dict(name='human_outputs/proof.json',backup_status='downloaded',
        local_path=str(local),downloaded_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())])
    path=root/'inventory.json';path.write_text(json.dumps(value))
    return path,job,deployment,root,local


def test_long_payload_keeps_original_bytes_and_canonical_logical_name(tmp_path):
    args=fixture(tmp_path);path,job,state,root,local=args
    assert len(str(local))>260
    if not local.is_file():
        with pytest.raises(ValueError,match='Downloaded artifact is missing'):
            Inventory(path,job,state,root)
    inv=WindowsArtifactInventory(path,job,state,root)
    assert inv.json('human_outputs/proof.json')==dict(state='ok')
    assert inv.get('human_outputs/proof.json').read_bytes()==b'{"state":"ok"}'
    assert json.loads(path.read_text())['files'][0]['local_path']==str(local)
    assert verify_source()['all_identity_hash_size_scope_checks_preserved']


def test_long_path_never_hides_modified_payload(tmp_path):
    path,job,state,root,local=fixture(tmp_path)
    _io_path(local).write_bytes(b'{"state":"no"}')
    with pytest.raises(ValueError,match='SHA256 mismatch'):
        WindowsArtifactInventory(path,job,state,root)


def test_os_prefix_is_applied_only_after_exact_version_containment(tmp_path):
    path,job,state,root,local=fixture(tmp_path)
    value=json.loads(path.read_text());value['files'][0]['local_path']=str(root/'outside.json')
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='escaped its exact-version'):
        WindowsArtifactInventory(path,job,state,root)
