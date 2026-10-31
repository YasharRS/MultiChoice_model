from copy import deepcopy
from pathlib import Path
import pytest
from behavioral.pilot.common import sha,write
from tools.follow_causal_wang import validate_transfer,terminal_preserved


def fixture(tmp_path):
    p=tmp_path/'source.zip';p.write_bytes(b'immutable native source')
    three=dict(tasks=['3class'],account='target')
    four=dict(tasks=['4class'],n_choices=4,account='failed',kernel_slug='failed/four',round_id='phase',run_id='parent',
        native_plan=dict(seed=1729,batches=[dict(setting='unchanged')]),bundle_sha256=sha(p),bundle_path=str(p),seed=1729,
        expected_checkpoint_sha256={'4class':'fixed'},gpu_required=True,requested_machine_shape='NvidiaTeslaP100',
        wall_seconds=3600,round_account_budget_seconds=14400)
    new=deepcopy(four);new.update(account='target',kernel_slug='target/four',requested_machine_shape='NvidiaTeslaT4',
        source_transfer_review=dict(user_authorized=True,source_ref='failed/four',source_version=1))
    return dict(jobs=[three,four]),dict(jobs=[new])


def test_approved_transfer_changes_only_transport_not_frozen_scientific_identity(tmp_path):
    original,transfer=fixture(tmp_path)
    assert validate_transfer(original,transfer)[1]['account']=='target'
    for field,value in [('seed',2),('expected_checkpoint_sha256',{'4class':'other'}),('n_choices',3),('wall_seconds',3601)]:
        changed=deepcopy(transfer);changed['jobs'][0][field]=value
        with pytest.raises(ValueError):validate_transfer(original,changed)
    transfer['jobs'][0]['source_transfer_review']['user_authorized']=False
    with pytest.raises(ValueError):validate_transfer(original,transfer)


def test_backup_or_old_status_cannot_start_the_next_notebook_before_exact_source_is_terminal(tmp_path):
    job=dict(job='three',kernel_slug='owner/three',run_id='run')
    p=tmp_path/'deployment.json';inventory=tmp_path/'artifact_inventory/three.json'
    write(inventory,dict(ref=job['kernel_slug'],version_number=1,backup_complete=True))
    s=dict(run_id='run',jobs={'three':dict(ref=job['kernel_slug'],version_number=1,status='RUNNING')});write(p,s)
    with pytest.raises(ValueError,match='has not ended'):terminal_preserved(job,p)
    s['jobs']['three']['status']='COMPLETE';write(p,s)
    assert terminal_preserved(job,p)['status']=='COMPLETE'
    s['jobs']['three']['version_number']=2;write(p,s)
    with pytest.raises(ValueError):terminal_preserved(job,p)
