import hashlib,json,os
from pathlib import Path
from tools.consolidate_immutable_artifacts import consolidate


def case(work,run,*,status='COMPLETE',outside=None):
    folder=work/run
    path=outside if outside else folder/'input_weights/3class/checkpoint.net'
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=b'immutable checkpoint bytes'*100
    path.write_bytes(raw);h=hashlib.sha256(raw).hexdigest()
    inventory=folder/'artifact_inventory/job.json';inventory.parent.mkdir(parents=True)
    inventory.write_text(json.dumps(dict(schema='vision_artifact_inventory_v1',status='backed_up',
        session_status=status,backup_complete=True,files=[],input_weights=dict(role='frozen_input',generated=False,
        backup_complete=True,checkpoint_sha256={'3class':h},files=[dict(role='frozen_input',generated=False,
            task='3class',sha256=h,size_bytes=len(raw),backup_status='verified',local_path=str(path))]))),encoding='utf-8')
    return path


def test_frozen_weights_require_opt_in_and_keep_every_byte_and_path(tmp_path):
    work=tmp_path/'work';a=case(work,'one');b=case(work,'two')
    unchanged=consolidate(work,work/'preview.json',minimum_bytes=1)
    assert unchanged['proposed_logical_duplicate_bytes']==0
    before=a.read_bytes()
    value=consolidate(work,work/'applied.json',apply=True,minimum_bytes=1,
        target_free_bytes=10**20,include_frozen_inputs=True)
    assert value['replaced_logical_files']==1
    assert a.read_bytes()==b.read_bytes()==before and os.path.samefile(a,b)
    assert value['logical_paths_removed']==value['unique_payloads_removed']==0


def test_running_or_outside_checkpoint_is_never_modified(tmp_path):
    work=tmp_path/'work';a=case(work,'one');running=case(work,'running',status='RUNNING')
    outside=case(work,'escape',outside=tmp_path/'user_original.net')
    value=consolidate(work,work/'applied.json',apply=True,minimum_bytes=1,
        target_free_bytes=10**20,include_frozen_inputs=True)
    assert value['replaced_logical_files']==0
    assert not os.path.samefile(a,running) and not os.path.samefile(a,outside)
