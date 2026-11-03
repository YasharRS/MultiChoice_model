"""Preserve actual terminal variance attempts once, including gated canaries.

All published payloads are rehashed. Submission-to-terminal observation time
is an upper bound, never Kaggle billing or measured GPU utilization. Existing
attempts/caps are not reset. No notebook submission or human fitting occurs.
"""
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import argparse, copy, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json, state_lock
from tools.kaggle_account_quota import query
from tools.vision_artifacts import _io_path

TERMINAL = {'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELLED', 'CANCELED'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with _io_path(Path(path)).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def close(jobs, terminal, previous, output, bank=None, *, fetch_quota=query):
    jobs, terminal, previous, output = map(lambda p: Path(p).resolve(),
                                         (jobs, terminal, previous, output))
    if output.exists():
        raise FileExistsError('Preserve the unique cost closure; never charge twice')
    manifest, state, old = read(jobs), read(terminal), read(previous)
    root = terminal.parent
    if (len(manifest['jobs']) != 6 or old['account_cap_seconds'] is not None
            or state['run_id'] != manifest['run_id']
            or not all(j.get('current_background_variance_v29') for j in manifest['jobs'])):
        raise ValueError('Exact six-shard variance design and retained uncapped ledger required')
    submitted, unsubmitted = [], []
    for job in manifest['jobs']:
        saved = state['jobs'].get(job['job'], {})
        if saved.get('version_number') is None:
            if saved.get('submission_requested_at') or saved.get('kernel_id') or saved.get('submitted_at'):
                raise ValueError('Reconcile ambiguous submission before any cost closure')
            unsubmitted.append(job['account'])
            continue
        if (saved['version_number'] != 1 or saved.get('ref') != job['kernel_slug']
                or saved.get('status') not in TERMINAL):
            raise ValueError('Every actual exact-v1 attempt must be terminal')
        submitted.append((job, saved))
    if len(submitted) not in (2, 6):
        raise ValueError('Only two canaries or all six original shards may close')
    if len(submitted) == 2 and any(j['native_plan']['coverage']['shard_index'] != 0 for j, _ in submitted):
        raise ValueError('Partial closure must be exactly the original two task canaries')
    if bank is not None:
        bank = Path(bank).resolve()
        value = read(bank)
        if (len(submitted) != 6 or any(s['status'] != 'COMPLETE' for _, s in submitted)
                or value.get('schema') != 'native_background_variance_R3_bank_v29'
                or value.get('status') != 'verified' or value.get('native_data_paths') != 2520
                or value.get('jobs_manifest_sha256') != sha(jobs)
                or len(value['jobs']) != 6 or any(e['status'] != 'verified' for e in value['jobs'])):
            raise ValueError('A behavioral bank requires complete independent six-job provenance')
    accounts, added = copy.deepcopy(old['accounts']), []
    files = total = 0
    receipts = []
    for job, saved in submitted:
        path = root / 'artifact_inventory' / (job['job'] + '.json')
        inv = read(path)
        if (not inv.get('backup_complete') or inv.get('ref') != saved['ref']
                or inv.get('version_number') != 1
                or inv['available_files'] != inv['downloaded_files']
                or inv['downloaded_files'] != len(inv['files'])):
            raise ValueError('Preserve all exact-version published files before charging')
        if bank is not None:
            entry = next(e for e in value['jobs'] if e['ref'] == saved['ref'])
            if entry['inventory_sha256'] != sha(path):
                raise ValueError('Independent native inventory changed')
        report = None
        for payload in inv['files']:
            local = Path(payload['local_path']).resolve()
            if (not local.is_relative_to(root) or sha(local) != payload['sha256']
                    or _io_path(local).stat().st_size != payload['downloaded_bytes']):
                raise ValueError('Published payload changed or escaped its exact run')
            files += 1
            total += payload['downloaded_bytes']
            if payload['name'] == 'human_outputs/report.json':
                report = local
        seconds = (datetime.fromisoformat(saved['checked_at'])
                   - datetime.fromisoformat(saved['submitted_at'])).total_seconds()
        actual = read(report).get('wall_seconds') if report else None
        if seconds <= 0 or (actual is not None and actual <= 0):
            raise ValueError('Observed/available worker time must be positive')
        item = dict(account=job['account'], ref=saved['ref'], version=1,
                    status=saved['status'], wall_seconds=seconds,
                    actual_worker_wall_seconds=actual,
                    actual_worker_report=bind(report) if report else None,
                    assigned_physical_GPU_devices=2, not_an_exact_Kaggle_quota_charge=True,
                    terminal_observation_kind='submitted_to_frozen_terminal_observation_upper_bound',
                    budget_round=manifest['run_id'], terminal_state=bind(terminal))
        account = accounts[job['account']]
        if any((a.get('ref'), a.get('version')) == (saved['ref'], 1) for a in account['attempts']):
            raise ValueError('Exact notebook attempt already charged')
        account['attempts'].append(item)
        account['used_seconds'] += seconds
        account['remaining_seconds'] = None
        added.append(item)
        receipts.append(dict(ref=saved['ref'], inventory=bind(path)))
    quotas = {}
    with ThreadPoolExecutor(max_workers=len(submitted)) as pool:
        pending = [(job, pool.submit(fetch_quota, job['account'], job['profile']))
                   for job, _ in submitted]
        for job, future in pending:
            try:
                quotas[job['account']] = future.result()
            except Exception as error:
                quotas[job['account']] = dict(account=job['account'], profile=job['profile'],
                    status='unavailable', error=type(error).__name__,
                    checked_at=datetime.now(timezone.utc).isoformat())
    result = dict(schema='retained_account_costs_v1', recorded_at=datetime.now(timezone.utc).isoformat(),
                  account_cap_seconds=None, accounts=accounts, prior_snapshot=bind(previous),
                  additional_deduplicated_terminal_attempts=added, all_prior_charges_retained=True,
                  new_native_bank=bind(bank) if bank is not None else None,
                  actual_quota_snapshot=quotas, remaining_quota_not_inferred_from_costs=True,
                  unsubmitted_accounts_not_charged=unsubmitted,
                  independent_published_rehash=dict(files=files, bytes=total, inventories=receipts),
                  source_sha256={'tools/charge_background_variance_accounts.py': sha(__file__)},
                  human_fit_accepted=False, goal_complete=False)
    write_json(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'terminal', 'previous', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--bank', type=Path)
    a = p.parse_args()
    with state_lock(a.output):
        result = close(a.jobs, a.terminal, a.previous, a.output, a.bank)
    print(json.dumps(dict(status='charged_once', attempts=len(result['additional_deduplicated_terminal_attempts']),
                          payloads=result['independent_published_rehash']['files'])))
