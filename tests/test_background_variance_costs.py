"""Terminal costs preserve old charges and never count unsubmitted shards."""
from pathlib import Path
import json
import pytest
from tools.charge_background_variance_accounts import close, sha


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture(tmp):
    jobs = []
    state = dict(run_id='toy-cost-closure', jobs={})
    accounts = {}
    (tmp/'artifact_inventory').mkdir()
    for index, account in enumerate('abcdef'):
        name = 'job_' + account
        ref = account + '/toy'
        jobs.append(dict(job=name, account=account, profile=account, kernel_slug=ref,
                         current_background_variance_v29=True,
                         native_plan=dict(coverage=dict(shard_index=0 if index < 2 else 1))))
        accounts[account] = dict(used_seconds=3., attempts=[], remaining_seconds=None)
        state['jobs'][name] = dict(ref=ref)
        if index >= 2:
            continue
        state['jobs'][name].update(version_number=1, status='ERROR',
            submitted_at='2026-11-03T00:00:00+00:00', checked_at='2026-11-03T00:01:00+00:00')
        payload = tmp / (name + '.json')
        write(payload, dict(wall_seconds=5.))
        inventory = dict(ref=ref, version_number=1, backup_complete=True, available_files=1,
                         downloaded_files=1, files=[dict(name='human_outputs/report.json',
                         local_path=str(payload), sha256=sha(payload), downloaded_bytes=payload.stat().st_size)])
        write(tmp/'artifact_inventory'/(name+'.json'), inventory)
    jp, sp, pp, out = [tmp/n for n in ('jobs.json', 'terminal.json', 'previous.json', 'costs.json')]
    write(jp, dict(run_id=state['run_id'], jobs=jobs))
    write(sp, state)
    write(pp, dict(account_cap_seconds=None, accounts=accounts))
    return jp, sp, pp, out


def quota(account, profile):
    return dict(account=account, profile=profile, remaining_hours=8., status='available')


def test_two_terminal_canaries_charge_once_and_preserve_previous_bytes(tmp_path):
    args = fixture(tmp_path)
    before = args[2].read_bytes()
    value = close(*args, fetch_quota=quota)
    assert args[2].read_bytes() == before
    assert len(value['additional_deduplicated_terminal_attempts']) == 2
    assert value['independent_published_rehash']['files'] == 2
    assert value['unsubmitted_accounts_not_charged'] == list('cdef')
    assert value['accounts']['a']['used_seconds'] == 63.
    assert value['accounts']['a']['attempts'][-1]['actual_worker_wall_seconds'] == 5.
    assert all(value['accounts'][a]['used_seconds'] == 3. for a in 'cdef')
    assert value['new_native_bank'] is None and not value['human_fit_accepted']
    with pytest.raises(FileExistsError):close(*args, fetch_quota=quota)


def test_ambiguous_pending_submission_cannot_be_treated_as_unsubmitted(tmp_path):
    args = fixture(tmp_path)
    state = json.loads(args[1].read_text())
    state['jobs']['job_c']['submission_requested_at'] = '2026-11-03T00:00:00+00:00'
    write(args[1], state)
    with pytest.raises(ValueError, match='ambiguous'):close(*args, fetch_quota=quota)
    assert not args[3].exists()


def test_changed_published_payload_prevents_cost_sealing(tmp_path):
    args = fixture(tmp_path)
    (tmp_path/'job_a.json').write_text('changed')
    with pytest.raises(ValueError, match='payload changed'):close(*args, fetch_quota=quota)
    assert not args[3].exists()


def test_an_already_charged_version_cannot_enter_the_next_ledger(tmp_path):
    args = fixture(tmp_path)
    previous = json.loads(args[2].read_text())
    previous['accounts']['a']['attempts'] = [dict(ref='a/toy', version=1)]
    write(args[2], previous)
    with pytest.raises(ValueError, match='already charged'):close(*args, fetch_quota=quota)
    assert not args[3].exists()
