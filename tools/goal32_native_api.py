"""Independent immutable input preflight and private Goal32 dispatch registration."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import base64
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import verify_server
from tools.upload_private_wang_bundles import validate


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Immutable registration binding changed')
    return read(spec['path'])


def history_bindings(manifest, prep, design):
    """Reject ownership/optimizer identity drift before paying for GPU paths."""
    objective = prep['bindings']['objective_registration']
    bound(objective)
    if design['bindings']['objective_registration'] != objective:
        raise ValueError('Preparation/native design objective binding differs')
    for job in manifest['jobs']:
        task = job['tasks'][0]
        history = bound(design['reserved_histories'][task])
        identity = history['identity']
        digest = hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        matching = [r for r in history['records'] if r['id'] == job['GP_pending_record_id']]
        if (history['schema'] != 'goal32_native_GP_history_v1' or len(matching) != 1
                or history['identity_sha256'] != digest or digest != job['GP_history_identity_sha256']
                or identity['task'] != task or identity['context'] != 'source_0'
                or identity['head_sha256'] != job['native_plan']['candidates'][0]['mapping_sha256']
                or identity['objective_sha256'] != objective['sha256']
                or identity['support_sha256'] != job['GP_support_sha256']
                or job['objective_registration_sha256'] != objective['sha256']):
            raise ValueError('Registered task/head/objective/support reservation differs')
        row = matching[0]
        if (row['status'] != 'pending' or row['objective'] is not None
                or row['parameter_key'] != job['joint_intrinsic_design']['parameter_key']
                or row['unit_point'] != job['joint_intrinsic_design']['unit_point']
                or row['evaluation_key'] != job['GP_evaluation_key']):
            raise ValueError('Pending GP point and actual native parameters differ')


def embedded_job(notebook):
    tree = ast.parse(read(notebook)['cells'][1]['source'])
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'JOB' for t in n.targets))
    token = ast.literal_eval(node.value.args[0].args[0].args[0])
    return json.loads(lzma.decompress(base64.b64decode(token)))


def preflight(jobs, output):
    import numpy as np
    from copy import deepcopy
    from behavioral.research.joint_intrinsic_image_plan import load_capsule, reconstruct_plan
    from behavioral.research.joint_intrinsic_domain import circuit
    from bridge.synaptic_image_capsule import batch_input
    from decision.config import WangConfig
    jobs, output = Path(jobs).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each independent preflight')
    manifest = read(jobs)
    work = ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']
    prep = read(work/'preparation.json')
    design = bound(manifest['native_measurement_design'])
    if (prep['jobs_manifest'] != bind(jobs) or len(manifest['jobs']) != 6
            or set(design['jobs']) != {j['job'] for j in manifest['jobs']}):
        raise ValueError('Exact six initial point preparations required')
    history_bindings(manifest, prep, design)
    checked, sources = [], {}
    for job in manifest['jobs']:
        if job['joint_intrinsic_design'] != design['jobs'][job['job']]:
            raise ValueError('Prospective point ownership differs')
        bundle, _ = validate(job)
        notebook = Path(job['directory'])/'native_images.ipynb'
        if sha(notebook) != job['notebook_sha256']:
            raise ValueError('Prepared notebook changed')
        if embedded_job(notebook) != {n: v for n, v in job.items() if n != 'notebook_sha256'}:
            raise ValueError('The submitted job literal differs')
        _, _, fingerprint = prepare_job(job)
        task = job['tasks'][0]
        source = work/'source_portable'/task
        if task not in sources:
            with zipfile.ZipFile(bundle) as archive:
                source_manifest = json.loads(archive.read('source_manifest.json'))
            for name, digest in source_manifest['files'].items():
                if name.endswith('.py') and name.startswith(('decision/', 'bridge/', 'behavioral/')):
                    if sha(ROOT/name) != digest or sha(source/name) != digest:
                        raise ValueError('Packaged numerical source differs: '+name)
            env = dict(os.environ, PYTHONPATH=str(source), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            command = (
                "from pathlib import Path; import os; "
                "import behavioral.research.joint_intrinsic_image_gpu as w; "
                "import behavioral.research.joint_intrinsic_image_validation as v; "
                "p=Path(os.environ['PYTHONPATH']).resolve(); "
                "assert Path(w.__file__).resolve().is_relative_to(p); "
                "assert Path(v.__file__).resolve().is_relative_to(p); "
                "print('GOAL32_FOREIGN_CWD_IMPORT_PASS')")
            child = subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'), '-c', command],
                                   cwd=ROOT.parent, env=env, text=True, capture_output=True, timeout=90)
            (work/('cold_child_'+task+'.log')).write_text(child.stdout+child.stderr, encoding='utf-8')
            if child.returncode or 'GOAL32_FOREIGN_CWD_IMPORT_PASS' not in child.stdout:
                raise RuntimeError('Native cold child import failed')
            sources[task] = bind(source/'source_manifest.json')
        caps = job['evidence_capsule']
        capsule = load_capsule(source/caps['relative_directory'], caps['manifest_sha256'], task,
                               job['expected_checkpoint_sha256'][task])
        plan = reconstruct_plan(job, capsule)
        cfg = WangConfig(int(task[0]), batch_size=20, seed=2026110201, stim_on_ms=50, stim_off_ms=1050)
        batches = []
        for batch in plan['batches']:
            e, gain, slots, physical, schedule, audit = batch_input(capsule, batch, cfg)
            neutral = deepcopy(batch)
            neutral['setting']['circuit'] = circuit([.5]*6).to_dict()
            old = batch_input(capsule, neutral, cfg)
            if (not np.array_equal(e, old[0]) or gain != old[1] or slots != old[2]
                    or not np.array_equal(schedule, old[4])):
                raise ValueError('Intrinsic parameters changed the frozen sensory input')
            if (e.max()*gain*.0001 > 1 or not np.isfinite(schedule).all() or np.any(schedule < 0)):
                raise ValueError('Actual sensory Hz outside Poisson domain')
            if batch['index'] == 2:
                with np.load(source/job['baseline_anchor']['relative_path'], allow_pickle=False) as anchor:
                    if not np.array_equal(anchor['input_evidence'], e) or float(anchor['gain_hz']) != gain:
                        raise ValueError('Exact original actual-image input replay changed')
            batches.append(dict(batch=batch['index'], phase=batch['phase'], slots=slots,
                                sensory_unchanged=True, actual_physical_parameters=physical.to_dict(),
                                head_sha256=audit['spec']['mapping_sha256']))
        checked.append(dict(job=job['job'], task=task, ref=job['kernel_slug'],
                            parameter_key=plan['point']['parameter_key'], source_fingerprint=fingerprint,
                            full_noisy_native_paths=plan['coverage']['native_data_paths'], batches=batches))
    # Preparation/source bytes already exist; still retain full future outputs + reserve.
    required = prep['storage']['full_output_forecast_bytes'] + prep['storage']['save_reserve_bytes']
    free = shutil.disk_usage(work).free
    if free < required:
        raise OSError('Future full outputs and save reserve no longer fit')
    result = dict(schema='independent_goal32_six_native_input_preflight_v1', status='verified_not_submitted',
                  checked_at=datetime.now(timezone.utc).isoformat(), jobs_manifest=bind(jobs),
                  preparation=bind(work/'preparation.json'), native_design=manifest['native_measurement_design'],
                  checked=checked, source_manifests=sources, free_bytes=free,
                  future_output_and_reserve_bytes=required, raw_human_uploaded=False,
                  new_neural_paths=0, new_human_fits=0, actual_CUDA_pending=True,
                  human_fit_accepted=False, goal_complete=False)
    write_json(output, result)
    return result


def register(jobs, output):
    from tools.kaggle_account_quota import snapshot
    jobs, output = Path(jobs).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve immutable dispatch authorization')
    manifest = read(jobs)
    work = ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']
    proof = work/'independent_input_preflight_01.json'
    if read(proof)['jobs_manifest'] != bind(jobs) or read(proof)['status'] != 'verified_not_submitted':
        raise ValueError('Independent exact input preflight required')
    prep = read(work/'preparation.json')
    if (read(proof)['preparation'] != bind(work/'preparation.json')
            or read(proof)['native_design'] != manifest['native_measurement_design']):
        raise ValueError('Preparation/design drifted after independent preflight')
    history_bindings(manifest, prep, bound(manifest['native_measurement_design']))
    journals = []
    for job in manifest['jobs']:
        path = work/'source_uploads'/(job['job']+'.json')
        value = read(path)
        if (value['status'] != 'ready_private_v1' or value['ref'] != job['bundle_input']['ref']
                or value['version'] != 1 or value['bundle_sha256'] != job['bundle_sha256']):
            raise ValueError('Exact own-account private source v1 required')
        journals.append(bind(path))
    quota_path = work/'quota_before_dispatch_01.json'
    quotas = snapshot(quota_path, ttl=0)
    if any(quotas[j['account']]['status'] != 'available' or quotas[j['account']]['remaining_hours'] <= 0
           for j in manifest['jobs']):
        raise ValueError('Real account quota not available')
    objective = bound(prep['bindings']['objective_registration'])
    closure = ['tools/monitor_goal32_native.py','tools/goal32_native_api.py','tools/backup_vision_outputs.py',
               'tools/collect_joint_intrinsic_images.py','behavioral/research/joint_intrinsic_image_validation.py',
               'behavioral/research/joint_intrinsic_image_gpu.py','behavioral/research/joint_intrinsic_image_plan.py',
               'behavioral/research/goal32_gp_search.py','tools/score_goal32_native_point.py']
    closure = sorted(set(closure) | set(objective['source_sha256']))
    result = dict(schema='registered_goal32_six_actual_native_execution_v1',
                  status='ready_for_single_exact_submission', recorded_at=datetime.now(timezone.utc).isoformat(),
                  run_id=manifest['run_id'], jobs_manifest=bind(jobs), native_design=manifest['native_measurement_design'],
                  state_path=str((work/'deployment.json').resolve()),
                  input_preflight=bind(proof), private_source_journals=journals, quota=bind(quota_path),
                  source_sha256={n:sha(ROOT/n) for n in closure}, objective_registration=prep['bindings']['objective_registration'],
                  reserved_histories=read(manifest['native_measurement_design']['path'])['reserved_histories'],
                  input_weight_backup_root=prep['input_weight_backup_root'],
                  one_finite_controller=True, recurring_scheduler='paused', max_local_fitters=2,
                  API_interpreter='C:/Users/YRS/AppData/Local/Programs/Python/Python313/python.exe',
                  numerical_interpreter=str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),
                  child_idle_watchdogs_seconds=dict(status=300.,backup=3600.,collection=1800.,scoring=1260.,quota=300.),
                  prior_GPU_costs=read(ROOT/'research/GOAL_EXECUTION_20261104_v32.json')['prior_GPU_costs'],
                  prior_local_costs=read(ROOT/'research/GOAL_EXECUTION_20261104_v32.json')['prior_local_costs'],
                  joint_CPU_fixture_review=bind(ROOT.parent/'work/pooled_human_fit_20261105_v32/joint_intrinsic_CPU_review_01.json'),
                  auto_new_scientific_jobs=False, technical_retry='cause_verified_standing_authorization',
                  raw_humans_uploaded=False, human_fit_accepted=False, goal_complete=False)
    write_json(output, result)
    return result


def quota(jobs, output):
    from tools.kaggle_account_quota import snapshot
    if Path(output).exists():
        raise FileExistsError('Preserve quota snapshots')
    values=snapshot(output,ttl=0)
    accounts={j['account'] for j in read(jobs)['jobs']}
    return dict(status='available' if all(values[a].get('status')=='available' for a in accounts) else 'partly_unavailable')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight','register','verify-server','quota'))
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--state', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    r = verify_server(a.jobs,a.state,a.output) if a.action == 'verify-server' else globals()[a.action](a.jobs,a.output)
    print(json.dumps(dict(status=r['status'])))
