import json
from tools.finalize_input_compression import inventories_ready


def test_complete_status_alone_foreign_versions_and_unpreserved_weights_cannot_trigger_fits(tmp_path):
    jobs=[dict(job='job',kernel_slug='account/exact')]
    assert not inventories_ready(jobs,tmp_path)
    folder=tmp_path/'artifact_inventory';folder.mkdir();path=folder/'job.json'
    value=dict(schema='vision_artifact_inventory_v1',ref='account/exact',version_number=1,
        backup_complete=True,session_status='COMPLETE',files=[dict(name='preserved.npz')],
        listing_stale=False,input_weights=dict(backup_complete=True))
    def save(v):path.write_text(json.dumps(v));return inventories_ready(jobs,tmp_path)
    assert save(value)
    for wrong in (dict(value,version_number=True),dict(value,version_number=2),dict(value,ref='other/exact'),
                  dict(value,files=[]),dict(value,listing_stale=True),dict(value,backup_complete=False),
                  dict(value,input_weights=dict(backup_complete=False))):
        assert not save(wrong)
