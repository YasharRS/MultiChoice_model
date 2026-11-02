from copy import deepcopy
import json
from pathlib import Path

import pytest

from behavioral.pilot.common import sha
from tools.build_background_drive_jobs import ADDITIONS, ROOT, checked_repair


def review_file(tmp_path):
    bound = tmp_path / 'bound.json'
    bound.write_text('{}', encoding='utf-8')
    spec = dict(path=str(bound), sha256=sha(bound))
    value = dict(status='reviewed_technical_failure_repair_verified_not_resubmitted',
                 published_payloads_rehashed=True, local_budget_unchanged=True,
                 new_fits=0, no_retry_submitted=True, jobs_manifest=spec,
                 terminal_state=spec, retained_cost_snapshot=spec,
                 jobs=[dict(task=t, real_container_failure_reproduced=True,
                            real_saved_payload_repair_verified=True,
                            source_repair_is_serialization_only=True,
                            complete_bank=False, inventory=spec,
                            repaired_executor_sha256=sha(ROOT/ADDITIONS[1]))
                       for t in ('3class', '4class')])
    path = tmp_path / 'review.json'
    path.write_text(json.dumps(value), encoding='utf-8')
    return path, value


def test_a_reviewed_repair_grants_no_submission_or_retry_authorization(tmp_path):
    path, _ = review_file(tmp_path)
    result = checked_repair(path)
    assert result['path'] == str(path.resolve())
    assert result['review']['no_retry_submitted']
    assert 'authorized' not in result
    assert checked_repair(None) is None


@pytest.mark.parametrize('mutation', ['source', 'bank', 'fit', 'binding'])
def test_unverified_or_broadened_repair_is_rejected(tmp_path, mutation):
    path, value = review_file(tmp_path)
    if mutation == 'source':
        value['jobs'][0]['repaired_executor_sha256'] = '0' * 64
    elif mutation == 'bank':
        value['jobs'][0]['complete_bank'] = True
    elif mutation == 'fit':
        value['new_fits'] = 1
    else:
        value['jobs'][0]['inventory'] = deepcopy(value['jobs'][0]['inventory'])
        value['jobs'][0]['inventory']['sha256'] = '0' * 64
    path.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError):
        checked_repair(path)
