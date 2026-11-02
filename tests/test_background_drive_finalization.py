import json
from pathlib import Path
import pytest
from tools.finalize_background_drive import register_local_selection,inventories_ready


def test_no_selection_registration_before_complete_two_job_native_verification(tmp_path):
    bank=tmp_path/'bank.json';destination=tmp_path/'registration.json'
    bank.write_text(json.dumps({'schema':'background_drive_noisy_R1_bank_v1','status':'partial','jobs':[]}))
    with pytest.raises(ValueError):register_local_selection(bank,destination)
    assert not destination.exists()


def test_terminal_backups_require_the_exact_version_and_input_weights(tmp_path):
    d=tmp_path/'artifact_inventory';d.mkdir();job=dict(job='b',kernel_slug='owner/b')
    inventory=dict(schema='vision_artifact_inventory_v1',ref='owner/b',version_number=1,backup_complete=True,
        session_status='COMPLETE',files=[{'name':'report.json'}],listing_stale=False,input_weights=dict(backup_complete=True))
    p=d/'b.json';p.write_text(json.dumps(inventory));assert inventories_ready([job],tmp_path)
    inventory['version_number']=2;p.write_text(json.dumps(inventory));assert not inventories_ready([job],tmp_path)
    inventory.update(version_number=1,input_weights=dict(backup_complete=False));p.write_text(json.dumps(inventory));assert not inventories_ready([job],tmp_path)
