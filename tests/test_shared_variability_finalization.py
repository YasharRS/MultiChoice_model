import copy,json
from tools.finalize_shared_variability import inventories_ready


def test_complete_status_alone_and_foreign_or_unpublished_files_cannot_start_fitting(tmp_path):
    jobs=[dict(job='native',kernel_slug='owner/frozen-v1')];path=tmp_path/'artifact_inventory/native.json';path.parent.mkdir()
    value=dict(schema='vision_artifact_inventory_v1',ref='owner/frozen-v1',version_number=1,backup_complete=True,session_status='COMPLETE',
        listing_stale=False,files=[dict(name='actual-published-file')],input_weights=dict(backup_complete=True))
    assert not inventories_ready(jobs,tmp_path)
    for key,replacement in [('backup_complete',False),('ref','owner/other'),('version_number',2),('session_status','RUNNING'),('files',[]),('listing_stale',True),('input_weights',{'backup_complete':False})]:
        changed=copy.deepcopy(value);changed[key]=replacement;path.write_text(json.dumps(changed))
        assert not inventories_ready(jobs,tmp_path)
    path.write_text(json.dumps(value));assert inventories_ready(jobs,tmp_path)
