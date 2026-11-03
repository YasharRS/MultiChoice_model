"""One finite local continuation of the existing native variance controller.

No polling/submitting/cancelling Kaggle jobs or independent neural simulation.
Wait for the actual existing controller/child, preserve terminal costs, then
fit/review ownTRAIN behavior only for its independently verified full bank.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json, state_lock
from tools.run_background_variance_stage import process


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def preflight(registration, parent_record):
    registration, parent_record = Path(registration).resolve(), Path(parent_record).resolve()
    reg, parent = read(registration), read(parent_record)
    policy = read(reg['policy']['path'])
    if bind(reg['policy']['path']) != reg['policy']:
        raise ValueError('Frozen behavioral policy changed')
    for name, digest in {**reg['source_sha256'], **policy['native_source_sha256']}.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered scientific interpretation changed: ' + name)
    jobs = read(policy['native_jobs']['path'])
    if (bind(policy['native_jobs']['path']) != policy['native_jobs']
            or parent['jobs_manifest_sha256'] != policy['native_jobs']['sha256']
            or Path(parent['jobs_manifest']).resolve() != Path(policy['native_jobs']['path']).resolve()
            or len(jobs['jobs']) != 6 or any(not j.get('current_background_variance_v29') for j in jobs['jobs'])):
        raise ValueError('Existing native controller and behavioral policy must share exact six jobs')
    return reg, policy, parent


def run(registration, parent_record, api, science, output):
    registration, parent_record, api, science, output = map(lambda p: Path(p).resolve(),
        (registration, parent_record, api, science, output))
    root = parent_record.parent
    record = root/'behavior_post_controller.json'
    if record.exists():
        raise FileExistsError('Observe the existing post-controller; do not start another')
    reg, policy, parent = preflight(registration, parent_record)
    original = process(parent['pid'])
    if original and 'run_background_variance_construction_stage' not in original['CommandLine']:
        raise ValueError('Native parent PID now belongs to a different command')
    names = set(reg['source_sha256']) | set(policy['native_source_sha256']) | {
        'tools/finalize_background_variance_behavior.py', 'tools/review_native_residual_rank1.py'}
    frozen = {name: sha(ROOT/name) for name in names}
    logs = root/'behavior_controller_logs'
    logs.mkdir()
    tick, steps = time.monotonic(), []
    value = dict(schema='finite_native_variance_behavioral_continuation_v29', pid=os.getpid(),
        status='running', phase='waiting_existing_native_controller', parent_pid=parent['pid'],
        parent_creation=original['CreationDate'] if original else None,
        native_parent_record=str(parent_record), registration=bind(registration),
        output=str(output), source_sha256=frozen, steps=steps, software_submits_or_cancels=False,
        recurring_scheduler=False, human_fit_accepted=False, goal_complete=False)

    def save(**fields):
        value.update(fields, updated_at=datetime.now(timezone.utc).isoformat(),
                     wall_seconds=time.monotonic()-tick)
        write_json(record, value)

    def execute(label, python, script, args, watchdog):
        if any(sha(ROOT/n) != d for n, d in frozen.items()):
            raise ValueError('Bound continuation/observer source changed')
        log = logs/(f'{len(steps):03d}-'+label+'.log')
        start = time.monotonic()
        with log.open('x', encoding='utf-8') as stream:
            child = subprocess.Popen([str(python), '-X', 'utf8', '-u', str(ROOT/script),
                *map(str, args)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            save(phase=label, child_pid=child.pid, child_script=script)
            try:
                code = child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                save(status='needs_review', phase='existing_child_liveness_unresolved')
                raise RuntimeError('Observe the same child handle before taking further action')
        steps.append(dict(step=label, returncode=code, wall_seconds=time.monotonic()-start,
                          log=bind(log)))
        save(child_pid=None)
        print(json.dumps(dict(step=label, returncode=code)), flush=True)
        if code:
            raise RuntimeError(label+' failed; preserve and identify its cause before retry')

    with state_lock(record):
        save()
        print(json.dumps(dict(post_controller_pid=os.getpid(), record=str(record))), flush=True)
        try:
            while True:
                if time.monotonic()-tick > 54000:
                    raise TimeoutError('Observation watchdog; existing native workers untouched')
                current = process(parent['pid'])
                if current:
                    if not original or current['CreationDate'] != original['CreationDate']:
                        raise ValueError('Native parent PID was reused; reconcile original handle')
                    save(phase='waiting_existing_native_controller', parent_liveness_verified=True)
                    time.sleep(15)
                    continue
                terminal = read(parent_record)
                child = process(terminal['child_pid']) if terminal.get('child_pid') else None
                if child and terminal.get('child_script', '') in child['CommandLine']:
                    save(phase='waiting_existing_native_child', native_child_pid=terminal['child_pid'])
                    time.sleep(15)
                    continue
                break
            preflight(registration, parent_record)
            state = root/'terminal_deployment_01.json'
            if not state.exists():
                state = root/'terminal_cost_snapshot_01.json'
                if state.exists():
                    raise FileExistsError('Existing terminal cost snapshot requires reconciliation')
                data = read(root/'deployment.json')
                submitted = [s for s in data['jobs'].values() if s.get('version_number')]
                if not submitted or any(s.get('status') not in
                        ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELLED', 'CANCELED') for s in submitted):
                    raise ValueError('Native parent stopped without all submitted jobs terminal')
                write_json(state, data)
            bank = Path(policy['prospective_native_bank'])
            verified = terminal['status'] == 'native_bank_verified'
            arguments = ['--jobs', policy['native_jobs']['path'], '--terminal', state,
                         '--previous', policy['prior_GPU_ledger']['path'],
                         '--output', reg['current_GPU_ledger_target']]
            if verified:
                arguments += ['--bank', bank]
            execute('preserve_terminal_costs', api, 'tools/charge_background_variance_accounts.py',
                    arguments, 1800)
            if not verified:
                save(status='scientific_controls_ineligible_preserved' if
                    terminal['status']=='scientific_controls_ineligible_preserved' else
                    'native_failure_preserved_diagnosis_required', phase='no_behavior_fit',
                    native_terminal_status=terminal['status'], new_behavioral_fits=0,
                    current_GPU_ledger=bind(reg['current_GPU_ledger_target']))
                return value
            execute('fit_ownTRAIN_once', science, 'tools/fit_background_variance_observers.py',
                ['--registration', registration, '--bank', bank, '--output', output], 8000)
            review = output.parent/(output.name+'_TRAIN_review_01')
            execute('independent_TRAIN_review', science, 'tools/review_background_variance_observers.py',
                    ['--fits', output, '--output', review], 1800)
            result = read(review/'TRAIN_verification.json')
            if result['status'] not in ('verified', 'verified_available_invalid_preserved'):
                raise ValueError('TRAIN review did not verify the available attempts')
            selected = sum(s['selected_arm'] != 'reference' for s in result['ownTRAIN_selection'])
            save(status='TRAIN_review_verified', phase='awaiting_locked_comparison_or_failure_localization',
                 TRAIN_review=bind(review/'TRAIN_verification.json'),
                 new_arm_selected_contexts=selected, held_evaluation_performed=False)
        except Exception as error:
            save(status='needs_review', error=type(error).__name__+': '+str(error))
    return value


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('registration', 'parent-record', 'api-python', 'science-python', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.check_only:
        preflight(a.registration, a.parent_record)
        print(json.dumps(dict(status='continuation_inputs_verified', new_fits=0)))
    else:
        result = run(a.registration, a.parent_record, a.api_python, a.science_python, a.output)
        raise SystemExit(0 if result['status'] in ('TRAIN_review_verified',
            'scientific_controls_ineligible_preserved', 'native_failure_preserved_diagnosis_required') else 2)
