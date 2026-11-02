import copy,hashlib,json,zipfile
from pathlib import Path
import pytest
from tools.drive_time_native_inventory import PrivateSourceInventory
from tools.native_source_storage import publication_policy


def setup(tmp_path):
    source={'files':{'decision/model.py':hashlib.sha256(b'fixed neurons').hexdigest()}}
    manifest=json.dumps(source).encode();bundle=tmp_path/'source.zip'
    with zipfile.ZipFile(bundle,'w') as z:
        z.writestr('source_manifest.json',manifest);z.writestr('decision/model.py',b'fixed neurons')
    job=dict(kernel_slug='owner/exact-v1',bundle_path=str(bundle),bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),source_manifest_sha256=hashlib.sha256(manifest).hexdigest(),source_publication_policy=publication_policy())
    receipt=dict(schema='ephemeral_native_runtime_source_receipt_v1',phase='worker_finished',passed=True,errors=[],ref=job['kernel_slug'],version=1,bundle_sha256=job['bundle_sha256'],source_manifest_sha256=job['source_manifest_sha256'],actual_member_sha256=source['files'],actual_member_count=1,expected_member_count=1,source_payload_bytes=13,source_publication_policy=publication_policy(),code_root='/kaggle/temp/wang_code/'+job['bundle_sha256'][:16],private_input_not_republished=True,neuronal_source_changed=False)
    path=tmp_path/'runtime_source_receipt.json';path.write_text(json.dumps(receipt))
    meta=dict(source_manifest=source,source_publication_policy=publication_policy(),source_integrity=dict(passed=True,phase='worker_finished',receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    class Remote:
        value={'backup_complete':True};path=tmp_path/'inventory.json'
        def get(self,name):
            if name=='runtime_source_receipt.json':return path
            raise ValueError('No scientific output supplied by this fixture')
        def json(self,name):return receipt if name=='runtime_source_receipt.json' else meta
        def bound(self,name,spec):raise ValueError('No remote artifact in fixture')
    return job,Remote(),receipt


def test_private_inputs_remain_explicit_and_corrupt_cache_is_rejected(tmp_path):
    job,remote,_=setup(tmp_path);inv=PrivateSourceInventory(remote,job,tmp_path/'output')
    name=inv.prefix+'decision/model.py';p=inv.get(name)
    assert p.read_bytes()==b'fixed neurons' and inv.proof['source_is_private_input_not_remote_output']
    with pytest.raises(ValueError):inv.bound(name,{'sha256':'a'*64})
    p.write_bytes(b'changed neuronal source')
    with pytest.raises(ValueError):inv.get(name)


def test_unbound_source_change_and_wrong_worker_version_cannot_pass(tmp_path):
    job,remote,receipt=setup(tmp_path)
    receipt['version']=2
    with pytest.raises(ValueError):PrivateSourceInventory(remote,job,tmp_path/'output')
    receipt['version']=1
    Path(job['bundle_path']).write_bytes(b'different private source')
    with pytest.raises(ValueError):PrivateSourceInventory(remote,job,tmp_path/'output')
