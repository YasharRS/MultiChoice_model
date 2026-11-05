"""No live listing or partial preservation can unlock native collection."""
import json
import pytest
from tools.monitor_incumbent_precision import readiness


def case(tmp_path, status='COMPLETE'):
    job = dict(job='point', kernel_slug='owner/private-point')
    saved = dict(ref=job['kernel_slug'], version_number=1, status=status)
    inv = dict(schema='vision_artifact_inventory_v1', ref=job['kernel_slug'],
        version_number=1, session_status=status, backup_complete=True,
        listing_stale=False, files=[dict(name='report.json')],
        input_weights=dict(backup_complete=True))
    folder = tmp_path/'artifact_inventory'
    folder.mkdir()
    return job, dict(jobs={'point': saved}), inv, folder/'point.json'


def test_empty_running_listing_is_not_terminal_preservation(tmp_path):
    job, state, inv, path = case(tmp_path, 'RUNNING')
    inv['files'] = []
    path.write_text(json.dumps(inv))
    statuses, backups = readiness([job], state, tmp_path)
    assert statuses == {'point': 'RUNNING'} and backups == {'point': False}


@pytest.mark.parametrize('fault', ['stale', 'weights', 'version', 'session'])
def test_terminal_partial_or_wrong_identity_never_unlocks(tmp_path, fault):
    job, state, inv, path = case(tmp_path)
    if fault == 'stale': inv['listing_stale'] = True
    elif fault == 'weights': inv['input_weights']['backup_complete'] = False
    elif fault == 'version': inv['version_number'] = 2
    else: inv['session_status'] = 'RUNNING'
    path.write_text(json.dumps(inv))
    assert readiness([job], state, tmp_path)[1] == {'point': False}


def test_preserved_terminal_failure_is_distinguishable_from_success(tmp_path):
    job, state, inv, path = case(tmp_path, 'ERROR')
    path.write_text(json.dumps(inv))
    assert readiness([job], state, tmp_path) == ({'point': 'ERROR'}, {'point': True})
    state['jobs']['point']['ref'] = 'other/not-this-version'
    with pytest.raises(ValueError, match='Exact submitted'):
        readiness([job], state, tmp_path)
