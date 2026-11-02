import json
from tools.finalize_input_reliability import inventories_ready, register_local_fit
import pytest


def test_inventory_gate_requires_each_exact_terminal_version_and_all_weights(tmp_path):
    folder = tmp_path/'artifact_inventory'; folder.mkdir(); jobs = []
    for i in range(4):
        job = dict(job=f'job{i}', kernel_slug=f'account{i}/test'); jobs.append(job)
        value = dict(schema='vision_artifact_inventory_v1', ref=job['kernel_slug'], version_number=1,
            backup_complete=True, session_status='COMPLETE', files=[dict(name='native-output')], input_weights=dict(backup_complete=True))
        (folder/(job['job']+'.json')).write_text(json.dumps(value))
    assert inventories_ready(jobs, tmp_path)
    path = folder/'job3.json'; value = json.loads(path.read_text()); value['version_number'] = 2; path.write_text(json.dumps(value))
    assert not inventories_ready(jobs, tmp_path)
    value['version_number'] = 1; value['input_weights']['backup_complete'] = False; path.write_text(json.dumps(value))
    assert not inventories_ready(jobs, tmp_path)


def test_local_registration_rejects_incomplete_neural_bank_before_fitting(tmp_path):
    bank = tmp_path/'bank.json'; bank.write_text(json.dumps(dict(status='incomplete_or_invalid', jobs=[{}]*4)))
    destination = tmp_path/'registration.json'
    with pytest.raises(ValueError, match='Independent complete'):
        register_local_fit(bank, destination)
    assert not destination.exists()
