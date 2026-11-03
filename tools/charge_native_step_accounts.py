"""Preserve each terminal rank1 attempt once; official quota stays separate."""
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

RUN = '20261031t201300z-rank1-step-20261103t052301z'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with _io_path(Path(path)).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def close(output):
    output = Path(output).resolve()
    run = ROOT.parent / 'work/kaggle_parallel_vision' / RUN
    if output.exists():
        raise FileExistsError('This run already has a cost closure; never charge twice.')
    bank = read(run / 'verified_01/comparison.json')
    manifest = read(ROOT / 'dist/kaggle_parallel_vision' / RUN / 'jobs_manifest.json')
    terminal = run / 'terminal_deployment_01.json'
    state = read(terminal)
    if (read(run / 'native_controller.json')['status'] != 'native_bank_verified'
            or bank.get('schema') != 'rank1_native_step_ownTRAIN_R3_bank_v29'
            or bank['status'] != 'verified' or bank['native_data_paths'] != 10080
            or len(bank['jobs']) != 6 or len(bank['candidates']) != 20):
        raise ValueError('The complete independently verified native bank is required.')
    previous = ROOT.parent / 'work/pooled_human_fit_20261103_v29/account_costs_after_rank1_native_01.json'
    old = read(previous)
    accounts, added = copy.deepcopy(old['accounts']), []
    files = total = 0
    for job in manifest['jobs']:
        saved = state['jobs'][job['job']]
        inventory_path=run / 'artifact_inventory' / (job['job'] + '.json')
        inventory = read(inventory_path)
        native_job=next(v for v in bank['jobs'] if v['ref']==saved['ref'])
        if (sha(inventory_path)!=native_job['inventory_sha256']
                or inventory['available_files']!=inventory['downloaded_files'] or inventory['downloaded_files']!=len(inventory['files'])):
            raise ValueError('Frozen native inventory proof changed')
        if (saved['status'] != 'COMPLETE' or saved['ref'] != job['kernel_slug']
                or saved['version_number'] != 1 or not inventory['backup_complete']
                or inventory['ref'] != saved['ref'] or inventory['version_number'] != 1):
            raise ValueError('Exact terminal and preserved output identities must agree.')
        for payload in inventory['files']:
            path = Path(payload['local_path']).resolve()
            if (not path.is_relative_to(run.resolve()) or sha(path) != payload['sha256']
                    or _io_path(path).stat().st_size != payload['downloaded_bytes']):
                raise ValueError('A published output no longer matches its preserved bytes.')
            files += 1
            total += payload['downloaded_bytes']
        report_path = next(p['local_path'] for p in inventory['files'] if p['name'] == 'human_outputs/report.json')
        report = read(report_path)
        elapsed = (datetime.fromisoformat(saved['checked_at']) - datetime.fromisoformat(saved['submitted_at'])).total_seconds()
        if elapsed <= 0 or report['wall_seconds'] <= 0:
            raise ValueError('A positive observed interval and actual worker time are required.')
        item = dict(account=job['account'], ref=saved['ref'], version=1, status='COMPLETE',
                    wall_seconds=elapsed, actual_worker_wall_seconds=report['wall_seconds'],
                    actual_worker_report=bind(report_path), assigned_physical_GPU_devices=2,
                    not_an_exact_Kaggle_quota_charge=True, conservative_full_budget=False,
                    terminal_observation_kind='last_checked_terminal_snapshot_upper_bound_not_first_completion_or_billing',
                    budget_round=RUN, terminal_state=bind(terminal))
        account = accounts[job['account']]
        if any((a.get('ref'), a.get('version')) == (item['ref'], 1) for a in account['attempts']):
            raise ValueError('The exact submitted attempt is already charged.')
        account['attempts'].append(item)
        account['used_seconds'] += elapsed
        account['remaining_seconds'] = None
        added.append(item)
    if len(added) != 6 or files <= 0:
        raise ValueError('All six jobs and every published file must be preserved.')
    quota_path = run / 'account_quota_after_native_step_01.json'
    if quota_path.exists():
        quotas = read(quota_path)
    else:
        quotas = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(query, j['account'], j['profile']) for j in manifest['jobs']]
            for job, future in zip(manifest['jobs'], futures):
                try:
                    quotas[job['account']] = future.result()
                except Exception as exc:
                    quotas[job['account']] = dict(account=job['account'], profile=job['profile'],
                        status='unavailable', error=type(exc).__name__, checked_at=datetime.now(timezone.utc).isoformat())
        write_json(quota_path, quotas)
    if set(quotas) != {j['account'] for j in manifest['jobs']} or any(quotas[j['account']]['profile'] != j['profile'] for j in manifest['jobs']):
        raise ValueError('Official quota account/profile identities differ.')
    cache = ROOT.parent / 'work/dashboard_live_20261031/account_gpu_quotas.json'
    with state_lock(cache):
        value = read(cache) if cache.exists() else {}
        value.update(quotas)
        write_json(cache, value)
    result = dict(schema='retained_account_costs_v1', recorded_at=datetime.now(timezone.utc).isoformat(),
                  account_cap_seconds=None, accounts=accounts, prior_snapshot=bind(previous),
                  all_historical_cost_snapshots=old.get('all_historical_cost_snapshots', []),
                  additional_deduplicated_terminal_attempts=added, all_prior_charges_retained=True,
                  remaining_quota_not_inferred_from_costs=True, actual_quota_snapshot=bind(quota_path),
                  new_native_bank=bind(run / 'verified_01/comparison.json'),
                  independent_published_rehash=dict(files=files, bytes=total),
                  source_sha256={str(Path(__file__).relative_to(ROOT)).replace('\\', '/'): sha(__file__)},
                  note='Submission-to-last-terminal snapshot upper bounds and actual worker wall are separate from official quota. No runtime cap reinstated; no previous charge removed.')
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with state_lock(args.output):
        result = close(args.output)
    print(json.dumps(dict(status='charged_once', new_attempts=6, preserved=result['independent_published_rehash'])))
