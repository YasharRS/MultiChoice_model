"""Dispatch and preserve independently prepared, private Wang GPU comparisons."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shutil import disk_usage
from threading import Lock
import json
import sys

from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import account_client, prepare_job, registered_profiles, safe_message, state_lock, status_request
from tools.kaggle_account_quota import account_profiles
from tools.run_goal37_temporal import complete_inventory
from tools.run_t11_confidence_r10 import (
    Controller as ExactController, IMAGE, RUNS, ROOT, Shard, checked, read, bind, require,
)
from tools.upload_private_wang_bundles import validate as validate_source
from tools.verify_private_gpu_submission import pinned_runtime


ACTIVE = {'QUEUED','RUNNING','INITIALIZING','PENDING','SUBMITTED','CANCEL_REQUESTED'}
FINISHED = {'COMPLETE','ERROR','CANCELLED','CANCEL_ACKNOWLEDGED','FAILED'}
R1_SCHEMA = 'final_wang_candidates_preparation_v1'
PAIRED_SCHEMA = 'final_wang_native_paired_repeats_preparation_v1'


class Candidate(Shard):
    @property
    def receipt(self):
        return self.work/'final_wang_controller.json'


class CandidateController(ExactController):
    def __init__(self, shard):
        super().__init__(shard)
        self.record['planned_new_native_paths'] = shard.job['new_native_image_paths']

    def action(self, name):
        if name == 'status':
            deadline = status_retry_deadline(self.shard.saved())
            if deadline is not None and datetime.now(timezone.utc) < deadline:
                resume_at = deadline.isoformat()
                if self.record.get('status_retry_after_at') != resume_at:
                    self.stamp(self.record.get('status', 'monitoring_exact_version'),
                               status_retry_after_at=resume_at)
                return 75
            if self.record.get('status_retry_after_at') is not None:
                self.stamp(self.record.get('status', 'monitoring_exact_version'),
                           status_retry_after_at=None)
        return super().action(name)


def status_retry_deadline(saved):
    error = saved.get('last_error') or {}
    seconds = error.get('retry_after_seconds')
    timestamp = error.get('at')
    if (error.get('action') != 'status' or error.get('http') != 429 or type(seconds) is not int
            or seconds <= 0 or not isinstance(timestamp, str)):
        return None
    try:
        since = datetime.fromisoformat(timestamp)
        if since.tzinfo is not None:
            return since + timedelta(seconds=seconds)
    except (ValueError, OverflowError):
        pass
    return None


def load_shard(path):
    path = Path(path).resolve(strict=True)
    prep = read(path)
    jobs = checked(prep['jobs_manifest'])
    state = Path(prep['state']['path']).resolve(strict=True)
    require(path.parent.parent == RUNS and state == path.parent/'deployment.json'
            and prep['schema'] in (R1_SCHEMA, PAIRED_SCHEMA) and prep['status'] == 'prepared_not_submitted'
            and prep['run_id'] == path.parent.name and prep['raw_human_upload'] is False,
            'Expected one sealed local candidate')
    manifest = read(jobs)
    job, = manifest['jobs']
    require(manifest['schema'] == 'parallel_vision_jobs_v1' and manifest['run_id'] == job['run_id'] == prep['run_id']
            and job['expected_version_number'] == 1
            and job['tasks'] in (['3class'],['4class']) and job['required_GPU_workers'] == 2
            and job['human_data_uploaded'] is False and job.get('raw_human_records_included',False) is False
            and job.get('human_fitting',False) is False and job['snn_training'] is False,
            'Job identity, circuit count or data access differs')
    task = job['tasks'][0]
    repeats = tuple(job['native_plan']['coverage']['repeat_ids'])
    n = 180*int(task[0])*len(repeats)
    if prep['schema'] == PAIRED_SCHEMA:
        receipts = prep
        request = read(checked(prep['request']))
        require(repeats == tuple(prep['repeats']) and 0 not in repeats and request['task'] == task
                and request['request_id'] == job['request_id'] and prep['job'] == job['job']
                and job['operation'] == 'Wang_parameter_repeats', 'Unexpected paired repeat request')
        cold_marker = 'FINAL_WANG_REPEATS_PREFLIGHT_OK'
    else:
        receipts = prep['jobs'][job['job']]
        checked(prep['requests'])
        require(repeats == (0,) and job['operation'] == 'Wang_parameter_candidate_R0',
                'The R1 job must use the paired repeat zero')
        cold_marker = 'FINAL_WANG_PAIRED_RATE_PREFLIGHT_OK'
    source = checked(receipts['source_bundle'])
    require(repeats and sorted(set(repeats)) == list(repeats) and all(type(r) is int and 0<=r<=9 for r in repeats)
            and job['new_native_image_paths'] == n
            and source == Path(job['bundle_path']).resolve(strict=True)
            and receipts['source_bundle']['sha256'] == job['bundle_sha256'],
            'Missing exact source or full per-repeat coverage')
    proof = checked(receipts['cold_proof']).read_text(encoding='utf-8')
    require(cold_marker in proof,'Exact locally extracted source check required')
    runtime = pinned_runtime(job)
    metadata, _, fingerprint = prepare_job(job)
    require(metadata['enable_gpu'] is True and metadata['is_private'] is True
            and metadata['machine_shape'] == 'NvidiaTeslaT4' and metadata['docker_image'] == IMAGE
            and runtime['required_nvcc_version'] == '12.8.93'
            and metadata['dataset_sources'] == [job['bundle_input']['ref']]
            and not metadata.get('kernel_sources') and not metadata.get('competition_sources')
            and job['bundle_input']['ref'].split('/',1)[0] == job['account'],
            'Require own-account private pinned T4 and its exact data-free source')
    validate_source(job)
    verify_notebook_job(Path(job['directory'])/metadata['code_file'],job)
    forecast = (32 + 2*(n//20))*2**20
    require(type(forecast) is int and forecast>0, 'No output size forecast')
    shard = Candidate(bind(path),jobs,prep['jobs_manifest'],state,prep['state'],job,repeats,forecast,0.,fingerprint)
    shard.saved()
    return shard


def active_refs(account, exclude):
    found = set()
    for path in RUNS.glob('*/deployment*.json'):
        try:
            state = read(path)
        except (OSError,ValueError):
            continue
        for entry in state.get('jobs',{}).values():
            if (entry.get('account') == account and entry.get('ref') != exclude
                    and entry.get('status') in ACTIVE and entry.get('version_number')):
                found.add((entry['ref'], entry['version_number']))
    return found


def require_available(shard):
    account, profile = shard.job['account'], shard.job['profile']
    configured = account_profiles().get(account) == profile
    if account == profile == 'hmohammadi03' and not configured:
        backup = registered_profiles().get(profile, {})
        configured = backup.get('name') == profile and backup.get('role') == 'backup'
    require(configured, 'Unregistered isolated compute account')
    outstanding = active_refs(account,shard.job['kernel_slug'])
    if not outstanding:
        return
    with account_client(shard.job,timeout=(8,15)) as client:
        for ref,version in sorted(outstanding):
            status = status_request(client, {'kernel_slug':ref},version)['status']
            require(status in FINISHED, f'Account {account} has outstanding {ref} v{version} ({status})')


def forecast_storage(shards):
    needed = 0
    included = {shard.state.resolve() for shard in shards}
    for shard in shards:
        if complete_inventory(shard.work,shard.job,shard.saved()):
            continue
        inventory = read(shard.inventory) if shard.inventory.exists() else {}
        needed += max(0,max(shard.forecast,inventory.get('available_bytes') or 0)
                      -(inventory.get('downloaded_bytes') or 0))
    for path in RUNS.glob('final-wang-*/deployment.json'):
        if path.resolve() in included:
            continue
        state = read(path)
        manifest = read(Path(state['jobs_manifest']))
        entries = state['jobs']
        for job in manifest['jobs']:
            saved = entries[job['job']]
            if saved.get('status') not in ACTIVE or saved.get('version_number') is None:
                continue
            inventory_path = path.parent/'artifact_inventory'/f"{job['job']}.json"
            inventory = read(inventory_path) if inventory_path.exists() else {}
            estimate = (32 + 2*(job['new_native_image_paths']//20))*2**20
            needed += max(0,max(estimate,inventory.get('available_bytes') or 0)
                          -(inventory.get('downloaded_bytes') or 0))
    # Respect space already committed to the active exact t11 R10 jobs.
    for path in RUNS.glob('t11-confidence-r10-*/preparation.json'):
        prep = read(path)
        state = read(prep['deployment'])
        for name,entry in state['jobs'].items():
            if entry.get('version_number') and entry['status'] in (ACTIVE | {'COMPLETE'}):
                inventory = path.parent/'artifact_inventory'/f'{name}.json'
                details = read(inventory) if inventory.exists() else {}
                if details.get('backup_complete') is not True:
                    estimate = max(prep['maximum_published_bytes'], details.get('available_bytes') or 0)
                    needed += max(0, estimate - (details.get('downloaded_bytes') or 0))
    headroom = 64*2**20
    free = disk_usage(RUNS).free
    return dict(free_bytes=free, remaining_output_bytes=needed, working_bytes=headroom, enough=free>=needed+headroom)


def run(shards):
    lock = Lock()

    def one(shard):
        controller = None
        try:
            with state_lock(RUNS/f"final_wang_account_{shard.job['account']}"):
                controller = CandidateController(shard)
                phase = controller.record.get('status')
                if phase in ('native_artifacts_preserved','technical_failure_preserved'):
                    checked(controller.record['terminal'])
                    checked(controller.record['inventory'])
                    return phase == 'native_artifacts_preserved'
                if not controller.record['submission_intent']:
                    require_available(shard)
                    controller.stage()
                    require(forecast_storage(shards)['enough'], 'Await space for measured outputs')
                controller.submit_once()
                controller.audit()
                return controller.monitor(lock)
        except Exception as exc:
            if controller is not None:
                controller.stamp('requires_exact_reconciliation',error=safe_message(str(exc)))
            else:
                print(json.dumps(dict(ref=shard.job['kernel_slug'], status='account_dispatch_unavailable',
                                      error=safe_message(str(exc)))), flush=True)
            return False

    require(forecast_storage(shards)['enough'],'Insufficient space for current and proposed artifact backups')
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        return all(list(pool.map(one,shards)))


def monitor_existing(shard):
    with state_lock(RUNS/f"final_wang_account_{shard.job['account']}"):
        controller = CandidateController(shard)
        require(controller.record['submission_intent'] is True and shard.saved()['version_number'] == 1
                and controller.record.get('official_server_audit'),
                'Monitor-only recovery requires an existing audited exact submission')
        controller.exact_saved()
        if controller.record.get('status') in ('native_artifacts_preserved', 'technical_failure_preserved'):
            checked(controller.record['terminal'])
            checked(controller.record['inventory'])
            return controller.record['status'] == 'native_artifacts_preserved'
        controller.audit()
        return controller.monitor(Lock())


if __name__ == '__main__':
    if sys.argv[1:2] == ['feedback']:
        from tools.control_final_wang_feedback import main as feedback

        feedback(sys.argv[2:])
        raise SystemExit(0)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--preparation',action='append',required=True,type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--monitor-existing',action='store_true',
                      help='Poll and preserve one previously submitted, independently audited exact version')
    args = parser.parse_args()
    shards = [load_shard(p) for p in args.preparation]
    require(1<=len(shards)<=6 and len({s.job['account'] for s in shards}) == len(shards),
            'Assign at most one independent notebook per account')
    if args.run:
        raise SystemExit(0 if run(shards) else 2)
    if args.monitor_existing:
        require(len(shards) == 1, 'Monitor only one existing exact run at a time')
        raise SystemExit(0 if monitor_existing(shards[0]) else 2)
    print(json.dumps(dict(ready=all(s.saved()['version_number'] is None for s in shards),
                          references=[s.job['kernel_slug'] for s in shards], storage=forecast_storage(shards))))
