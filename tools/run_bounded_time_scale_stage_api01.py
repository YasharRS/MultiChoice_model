"""Finite, unique private transfer/submit/preserve/verify stage; no human fit.

Observation timeouts leave the child alive and explicitly unresolved. No
automatic repeat submission, fitter, cancellation or recurring scheduler exists.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, os, shutil, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json, state_lock
from tools.vision_artifacts import sha256_file
from tools.verify_bounded_time_scale_submission_api01 import stage_jobs
from tools.finalize_input_reliability import inventories_ready, TERMINAL
from tools.run_native_step_stage import process
from tools.kaggle_account_quota import query as measured_quota
from concurrent.futures import ThreadPoolExecutor

SOURCE_NAMES = ('tools/run_bounded_time_scale_stage_api01.py', 'tools/verify_bounded_time_scale_submission_api01.py', 'tools/preflight_bounded_time_scale_jobs.py', 'tools/collect_bounded_time_scale.py', 'tools/bounded_time_scale_inventory.py', 'tools/bounded_time_scale_collector_source.py', 'tools/bounded_time_scale_source.py', 'tools/native_aware_payload.py', 'tools/build_bounded_time_scale_jobs.py', 'bridge/native_aware_capsule.py', 'bridge/incumbent_wang_capsule.py', 'bridge/human_bridge_capsule.py', 'behavioral/research/native_aware_plan.py', 'behavioral/research/native_aware_gpu.py', 'behavioral/research/native_aware_validation.py', 'tools/windows_artifact_inventory.py', 'tools/native_source_storage.py', 'tools/drive_time_native_inventory.py', 'bridge/frozen_case_capsule.py', 'tools/backup_vision_outputs.py', 'tools/kaggle_parallel_vision.py', 'tools/kaggle_account_quota.py', 'tools/time_scale_controller_source.py', 'tools/time_scale_submission_source.py', 'behavioral/research/bounded_time_scale_plan.py', 'behavioral/research/bounded_time_scale_gpu.py', 'behavioral/research/bounded_time_scale_native_validation.py', 'behavioral/research/bounded_time_scale_validation.py')


def check_preflight(jobs, root):
    manifest = json.loads(jobs.read_text())
    stage_jobs(manifest)
    proof = json.loads((root / 'independent_input_preflight_01.json').read_text())
    if (proof['status'] != 'verified_not_submitted'
            or proof.get('all_canonical_input_programs_executed') is not True
            or proof['native_data_paths'] != 1620
            or proof['jobs_manifest'] != dict(path=str(jobs), sha256=sha256_file(jobs))):
        raise ValueError('Independent actual input-program proof required')
    for job in manifest['jobs']:
        spec = job['time_scale_registration']
        if sha256_file(spec['path']) != spec['sha256']:
            raise ValueError('Registered immutable native design changed')
        for name, digest in json.loads(Path(spec['path']).read_text())['source_sha256'].items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError('Bound scientific source changed: ' + name)
    return manifest

def run(jobs, state, api, science):
    jobs, state, api, science = (Path(p).resolve() for p in (jobs, state, api, science))
    root = state.parent
    manifest = check_preflight(jobs, root)
    record = root / 'stage_controller.json'
    if record.exists():
        raise FileExistsError('Revalidate the existing unique stage controller')
    upload = json.loads((root / 'source_upload_controller.json').read_text())
    source = process(upload['pid'])
    if source and 'upload_wang_bo_sources.py' not in source['CommandLine']:
        raise ValueError('Uploader PID belongs to another process')
    steps, tick = [], time.monotonic()
    logs = root / 'stage_controller_logs'
    logs.mkdir()
    hashes = {n: sha256_file(ROOT / n) for n in SOURCE_NAMES}
    value = dict(schema='finite_qualified_head_Wang_time_scale_stage_v29',
                 status='running', phase='waiting_private_sources', pid=os.getpid(),
                 jobs_manifest=str(jobs), jobs_manifest_sha256=sha256_file(jobs),
                 uploader_pid=upload['pid'], uploader_identity=source,
                 source_sha256=hashes, steps=steps, recurring_scheduler=False,
                 human_fitting_performed=False, human_fit_accepted=False, goal_complete=False)

    def save(**fields):
        value.update(fields, updated_at=datetime.now(timezone.utc).isoformat(),
                     wall_seconds=time.monotonic() - tick)
        write_json(record, value)

    def execute(label, python, script, args, watchdog, required=True):
        if any(sha256_file(ROOT / n) != d for n, d in hashes.items()):
            raise ValueError('Bound source changed during native stage')
        log = logs / (f'{len(steps):04d}-' + label + '.log')
        start = time.monotonic()
        save(phase=label)
        with log.open('x', encoding='utf-8') as stream:
            child = subprocess.Popen([str(python), '-X', 'utf8', '-u', str(ROOT / script),
                                      *map(str, args)], cwd=ROOT, stdout=stream,
                                     stderr=subprocess.STDOUT)
            save(child_pid=child.pid, child_script=script, child_log=str(log))
            try:
                code = child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                save(status='needs_review', phase='child_status_unresolved', child_pid=child.pid)
                raise RuntimeError('Observe the same untouched child; do not duplicate')
        steps.append(dict(step=label, returncode=code, wall_seconds=time.monotonic() - start,
                          log=str(log), log_sha256=sha256_file(log)))
        save(child_pid=None, child_script=None)
        print(json.dumps(dict(step=label, returncode=code)), flush=True)
        if code and required:
            raise RuntimeError(label + ' failed; preserve and establish cause before retry')
        return code

    with state_lock(record):
        save()
        print(json.dumps(dict(stage_controller_pid=os.getpid(), record=str(record))), flush=True)
        try:
            while source:
                if time.monotonic() - tick > 7200:
                    raise TimeoutError('Source observation watchdog; uploader left untouched')
                time.sleep(5)
                current = process(upload['pid'])
                if current and current['CreationDate'] != source['CreationDate']:
                    raise ValueError('Uploader PID reused')
                source = current
            upload = json.loads((root / 'source_upload_controller.json').read_text())
            if upload['status'] != 'ready':
                raise ValueError('Private sources not ready; no notebook submission')
            for artifact in json.loads((root / 'source_inputs.json').read_text())['jobs']:
                journal = json.loads((root / 'private_sources' / (artifact['job'] + '.json')).read_text())
                if (journal['status'] != 'ready_private_v1'
                        or journal['ref'] != artifact['bundle_input']['ref']
                        or journal['bundle_sha256'] != artifact['bundle_sha256']):
                    raise ValueError('Source readiness/identity differs')
            if state.exists() and any(s.get('version_number') or s.get('submission_requested_at')
                                      for s in json.loads(state.read_text())['jobs'].values()):
                raise ValueError('Existing/ambiguous submission must be reconciled, never repeated')
            # Fresh official measurements, rather than a stale source-upload estimate.
            def quota_one(job):return job['account'],measured_quota(job['account'],job['profile'])
            with ThreadPoolExecutor(max_workers=2) as pool:
                quota=dict(pool.map(quota_one,manifest['jobs']))
            write_json(root/'quota_before_dispatch_01.json',quota)
            for job in manifest['jobs']:
                q = quota[job['account']]
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(q['checked_at'])).total_seconds()
                if (q['profile'] != job['profile'] or q['status'] != 'available' or not 0 <= age < 1800
                        or q['remaining_hours'] * 3600 < 2 * job['conservative_expected_run_seconds']):
                    raise ValueError('Fresh measured account quota required before dispatch')
            prepared=json.loads((root/'preparation.json').read_text())
            remaining=prepared['published_forecast_bytes']+prepared['collector_forecast_bytes']+prepared['weights_forecast_bytes']+prepared['save_reserve_bytes']
            if shutil.disk_usage(root).free < remaining:
                raise ValueError('Full scientific output/checkpoint/save reserve required')
            execute('official_preflight', api, 'tools/kaggle_parallel_vision.py',
                    ['--jobs', jobs, '--state', state, '--action', 'preflight'], 300)
            execute('submit_once', api, 'tools/kaggle_parallel_vision.py',
                    ['--jobs', jobs, '--state', state, '--action', 'submit'], 600)
            execute('official_exact_v1_audit', api, 'tools/verify_bounded_time_scale_submission_api01.py',
                    ['--jobs', jobs, '--state', state, '--output', root / 'server_submission_validation_01.json'], 300)
            write_json(root / 'submitted_deployment_snapshot_01.json', json.loads(state.read_text()))
            last_backup = 0.
            monitor_start = time.monotonic()
            while time.monotonic() - monitor_start < 45000:
                code = execute('exact_version_status', api, 'tools/kaggle_parallel_vision.py',
                               ['--jobs', jobs, '--state', state, '--action', 'status'], 90, required=False)
                if code:
                    save(phase='status_temporarily_unavailable')
                    time.sleep(30)
                    continue
                deployment = json.loads(state.read_text())
                statuses = {}
                for job in manifest['jobs']:
                    saved = deployment['jobs'][job['job']]
                    if saved.get('ref') != job['kernel_slug'] or saved.get('version_number') != 1:
                        raise ValueError('Exact submitted version changed')
                    statuses[job['job']] = saved.get('status')
                terminal = all(s in TERMINAL for s in statuses.values())
                save(phase='preserving' if terminal else 'exact_remote_status_observed', native_status=statuses)
                if terminal or time.monotonic() - last_backup > 180:
                    execute('backup_all', api, 'tools/backup_vision_outputs.py',
                            ['--jobs', jobs, '--state', state, '--input-weights-root',
                             ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'],
                            1800, required=False)
                    last_backup = time.monotonic()
                if terminal and inventories_ready(manifest['jobs'], root):
                    if any(s != 'COMPLETE' for s in statuses.values()):
                        raise ValueError('Terminal failure preserved; establish cause before retry')
                    snapshot = root / 'terminal_deployment_01.json'
                    write_json(snapshot, deployment)
                    execute('independent_native_collection', science, 'tools/collect_bounded_time_scale.py',
                            ['--jobs', jobs, '--state', snapshot, '--output', root / 'verified_01'], 1800)
                    save(status='native_bank_verified', phase='awaiting_original_ownTRAIN_behavioral_comparison',
                         verified_bank=str(root / 'verified_01/comparison.json'))
                    return value
                time.sleep(30)
            raise TimeoutError('Observation watchdog; remote workers left untouched')
        except Exception as exc:
            save(status='needs_review', error=type(exc).__name__ + ': ' + str(exc))
    return value

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'api-python', 'science-python'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.jobs, args.state, args.api_python, args.science_python)
    raise SystemExit(0 if result['status'] == 'native_bank_verified' else 2)
