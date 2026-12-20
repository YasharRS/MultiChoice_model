"""Independently verify the supplementary exact-t11 CPU/CUDA technical replay.

This is a physical implementation proof only. It never reads human outcomes,
scores a candidate, changes the original pilot registration, or loosens parity
tolerances. The original pilot's other fixture and replay gates remain needed.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from decision.synaptic_precision import SynapticCircuit
from decision.synaptic_precision_validation import fixture, source_hashes
from decision.validation import compare_snapshots
from tools.collect_class_column_native import complete_inventory, verify_server_proof
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.review_synaptic_precision_readback import verify_receipt
from tools.windows_artifact_inventory import WindowsArtifactInventory


def require(value, message):
    if not value:
        raise ValueError(message)


def code_cell(notebook):
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    require(len(cells) == 1, 'One immutable technical control cell is required')
    source = cells[0]['source']
    return source if isinstance(source, str) else ''.join(source)


def initial_constants(code):
    nodes = ast.parse(code).body
    names = ('JOB_JSON', 'CONTROL', 'WORKER')
    result = {}
    for name, node in zip(names, nodes[:3]):
        require(isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name,
            'Immutable control preamble differs')
        result[name] = ast.literal_eval(node.value)
    return result


def verify_source(inv, job, pilot_jobs, cpu_root):
    require(sha(job['bundle_path']) == job['bundle_sha256'], 'Control source capsule changed')
    metadata = read(Path(job['directory'])/'kernel-metadata.json')
    notebook_path = Path(job['directory'])/metadata['code_file']
    require(sha(notebook_path) == job['notebook_sha256'], 'Submitted control notebook changed')
    code = code_cell(read(notebook_path))
    published_notebook = '__notebook__.ipynb' in inv.files
    if published_notebook:
        require(code_cell(inv.json('__notebook__.ipynb')) == code, 'Published control code differs')
    constants = initial_constants(code)
    embedded_job = json.loads(constants['JOB_JSON'])
    require(pilot_jobs and job['bundle_sha256'] == pilot_jobs[0]['bundle_sha256'],
        'Technical control must retain the first original pilot source capsule')
    # The builder cloned the pilot job before serializing the control cell.
    # Its inherited notebook checksum therefore names the original pilot,
    # while the submitted job and official server proof name the new notebook.
    expected_embedded = dict(job, notebook_sha256=pilot_jobs[0]['notebook_sha256'])
    require(embedded_job == expected_embedded
        and inv.json('remote_job_manifest.json') == embedded_job,
        'Published exact control job differs from submission')
    cpu_names = {'fixture.npz', 'snapshot.npz', 'parameters.json'}
    require(set(constants['CONTROL']) == cpu_names, 'Only the exact three CPU control files may be embedded')
    for name, encoded in constants['CONTROL'].items():
        raw = base64.b64decode(encoded, validate=True)
        require((cpu_root/name).read_bytes() == raw and inv.get('cpu_control/'+name).read_bytes() == raw,
            'Embedded/published CPU control differs: '+name)
    worker_bytes = base64.b64decode(constants['WORKER'], validate=True)
    worker_path = ROOT/'tools/run_goal35_t11_cuda_control.py'
    require(worker_bytes == worker_path.read_bytes()
        and inv.get('exact_t11_worker.py').read_bytes() == worker_bytes,
        'Exact technical CUDA worker changed')
    # The notebook is itself fingerprinted by Kaggle. Its loop binds the two
    # separate subprocesses to physical devices and imports the same capsule.
    require("for gpu in (0,1):" in code
        and "CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(code)" in code
        and "'--reference',str(ref)" in code,
        'Both physical device replays must receive the same saved fixture')
    physics = source_hashes()
    with zipfile.ZipFile(job['bundle_path']) as archive:
        manifest = json.loads(archive.read('source_manifest.json'))
        require(set(archive.namelist()) == set(manifest['files']) | {'source_manifest.json'},
            'Uninventoried source capsule payload')
        require(all(manifest.get(n) is False for n in
            ('contains_human_data', 'human_outcomes_included', 'contains_vision_weights', 'human_response_targets_included')),
            'Forbidden source payload')
        prefix = 'wang_code/'+job['bundle_sha256'][:16]+'/'
        require(inv.json(prefix+'source_manifest.json') == manifest, 'Published source inventory changed')
        for name, digest in manifest['files'].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest
                and sha(inv.get(prefix+name)) == digest, 'Published immutable source differs: '+name)
        for name, digest in physics.items():
            require(manifest['files'].get('decision/'+name) == digest,
                'CPU and CUDA physical source differ: '+name)
    pilot_bundles = []
    for pilot in pilot_jobs:
        require(sha(pilot['bundle_path']) == pilot['bundle_sha256'], 'Original pilot source capsule changed')
        with zipfile.ZipFile(pilot['bundle_path']) as archive:
            original = json.loads(archive.read('source_manifest.json'))
            for name, digest in physics.items():
                require(original['files'].get('decision/'+name) == digest,
                    'Supplemental control does not cover the original pilot physical code')
        pilot_bundles.append(dict(job=pilot['job'], bundle_sha256=pilot['bundle_sha256']))
    return dict(physics_source_sha256=physics, control_bundle_sha256=job['bundle_sha256'],
        pilot_bundles=pilot_bundles, worker_sha256=hashlib.sha256(worker_bytes).hexdigest(),
        submitted_notebook=bind(notebook_path), published_notebook_available=published_notebook,
        embedded_notebook_checksum=dict(status='inherited_original_pilot_checksum_explicitly_verified',
            embedded_sha256=embedded_job['notebook_sha256'],
            original_pilot_notebook_sha256=pilot_jobs[0]['notebook_sha256'],
            actual_submitted_control_notebook_sha256=job['notebook_sha256'],
            scientific_job_fields_equal=True,
            official_control_source_fingerprint_still_required=True),
        notebook_source_evidence=('published_code_and_official_exact_version_fingerprint'
            if published_notebook else 'local_submitted_notebook_hash_and_official_exact_version_fingerprint'),
        unpublished_notebook_limitation=(None if published_notebook else
            'Kaggle did not publish __notebook__.ipynb; official server source fingerprint verifies the submitted code, while published CPU files and worker bytes are checked separately.'),
        exact_embedded_CPU_files=True,
        published_source_payload_rehashed=True, both_device_subprocesses_bound_in_fingerprinted_code=True)


def review(jobs_path, state_path, pilot_jobs_path, cpu_root, cpu_review_path, output=None):
    jobs_path, state_path, pilot_jobs_path, cpu_root, cpu_review_path = (
        Path(p).resolve() for p in (jobs_path, state_path, pilot_jobs_path, cpu_root, cpu_review_path))
    output = Path(output).resolve() if output is not None else None
    require(output is None or not output.exists(), 'Preserve each independent supplemental review attempt')
    tick, cpu = time.monotonic(), time.process_time()
    manifest, state, pilots = read(jobs_path), read(state_path), read(pilot_jobs_path)
    require(manifest['run_id'] == state['run_id'] and len(manifest['jobs']) == 1,
        'One exact submitted technical control run required')
    job = manifest['jobs'][0]
    saved = state['jobs'][job['job']]
    require(job['stage'] == 'exact_t11_technical_cpu_cuda_control'
        and job['new_native_image_paths'] == 0 and job['human_fitting'] is False
        and saved['status'] == 'COMPLETE' and type(saved['version_number']) is int
        and saved['version_number'] == 1, 'Exact COMPLETE technical ref/v1 required')
    server = verify_server_proof(state_path.parent/'server_submission_validation_01.json', jobs_path, [job], state)
    inv = WindowsArtifactInventory(state_path.parent/'artifact_inventory'/(job['job']+'.json'), job, saved, state_path.parent)
    complete_inventory(inv)
    cpu_review = read(cpu_review_path)
    require(cpu_review['status'] == 'cpu_isolation_verified_cuda_pending'
        and len(cpu_review['checks']) == 2 and all(c['passed'] for c in cpu_review['checks']),
        'Independent exact CPU replica-isolation proof required')
    for name, key in [('fixture.npz','fixture_sha256'), ('snapshot.npz','snapshot_sha256'), ('parameters.json','parameters_sha256')]:
        require(sha(cpu_root/name) == cpu_review[key], 'Independently reviewed CPU file changed')
    parameters = read(cpu_root/'parameters.json')
    require(SynapticCircuit.from_dict(parameters).to_dict() == parameters, 'Exact canonical t11 parameter dictionary required')
    require(len(pilots['jobs']) == 3 and all(j['tasks'] == ['3class'] for j in pilots['jobs'])
        and all(c['circuit'] == parameters for j in pilots['jobs'] for c in j['native_plan']['candidates']),
        'Supplemental circuit must equal every fixed-circuit original pilot candidate')
    source_proof = verify_source(inv, job, pilots['jobs'], cpu_root)
    cfg, current_schedule, current_replay, current_e, current_i = fixture(3)
    require((cfg.n_e, cfg.n_i, cfg.batch_size, cfg.dt_ms) == (1600, 400, 2, .1)
        and cfg.to_dict()['method'] == 'euler' and cfg.to_dict()['precision'] == 'float64',
        'Exact full-neuron fixture and integration clock required')
    with np.load(cpu_root/'fixture.npz', allow_pickle=False) as a:
        rates = a['rates'].copy()
        require(np.array_equal(rates, current_schedule.rates_hz)
            and np.array_equal(a['initial_e'], current_e) and np.array_equal(a['initial_i'], current_i),
            'CPU fixture inputs no longer reproduce the original physical fixture')
        for name, value in current_replay.items():
            if value is not None:
                require(np.array_equal(a[name+'_indices'], value[0])
                    and np.array_equal(a[name+'_times_ms'], value[1]), 'CPU replay stream changed')
    with np.load(cpu_root/'snapshot.npz', allow_pickle=False) as a:
        expected = {n: a[n].copy() for n in a.files}
    devices = []
    for gpu in (0, 1):
        prefix = 'human_outputs/gpu'+str(gpu)+'/'
        report = inv.json(prefix+'report.json')
        require(report['schema'] == 'goal35_exact_t11_cuda_control_v1' and report['passed'] is True,
            'Both actual CUDA controls must pass')
        bindings = [('fixture_sha256',cpu_root/'fixture.npz'), ('cpu_snapshot_sha256',cpu_root/'snapshot.npz'),
            ('parameters_sha256',cpu_root/'parameters.json'), ('cuda_snapshot_sha256',inv.get(prefix+'cuda_snapshot.npz')),
            ('argument_receipt_sha256',inv.get(prefix+'arguments.json'))]
        require(all(report[key] == sha(path) for key, path in bindings), 'CUDA result binding changed')
        receipt = verify_receipt(inv, prefix+'arguments.json', [parameters, parameters], rates)
        with np.load(inv.get(prefix+'cuda_snapshot.npz'), allow_pickle=False) as a:
            actual = {n: a[n].copy() for n in a.files}
        parity = compare_snapshots(expected, actual)
        require(parity['passed'] and parity == report['comparison'],
            'Independent exact-t11 CPU/CUDA parity or fixed tolerance failed')
        devices.append(dict(gpu=gpu, parity=parity, runtime_argument_replay=receipt,
            report=bind(inv.get(prefix+'report.json')), cuda_snapshot=bind(inv.get(prefix+'cuda_snapshot.npz'))))
    result = dict(schema='independent_goal35_exact_t11_supplemental_physics_review_v1',
        status='verified_supplemental_exact_t11_CPU_CUDA', jobs_manifest=bind(jobs_path),
        terminal_state=bind(state_path), original_pilot_jobs_manifest=bind(pilot_jobs_path),
        server_submission_validation=server, complete_inventory=bind(inv.path),
        independent_CPU_review=bind(cpu_review_path), CPU_fixture=bind(cpu_root/'fixture.npz'),
        CPU_snapshot=bind(cpu_root/'snapshot.npz'), CPU_parameters=bind(cpu_root/'parameters.json'),
        circuit_parameters=parameters, exact_circuit=parameters,
        physics_source_hashes=source_proof['physics_source_sha256'], source_proof=source_proof, devices=devices,
        original_pilot_other_gates_still_required=True, original_pilot_registration_unchanged=True,
        retrospective_technical_control=True, biological_parameters_or_parity_tolerances_changed=False,
        new_native_image_paths=0, raw_human_rows_read=0, held_human_outcomes_read=False,
        human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        reviewer_source=bind(Path(__file__)))
    if output is not None:
        write_json(output, result)
    return result


def verify(jobs, state, pilot_jobs=None, cpu_root=None, cpu_review=None):
    """Recompute the complete proof; do not trust a saved passing JSON flag."""
    pilot_jobs = pilot_jobs or ROOT/'dist/kaggle_parallel_vision/goal35-class-column-20261105t113200z/jobs_manifest.json'
    cpu_root = cpu_root or ROOT.parent/'work/pooled_human_fit_20261105_v35/exact_t11_cpu_control_02'
    cpu_review = cpu_review or Path(cpu_root).parent/'exact_t11_cpu_review_01.json'
    return review(jobs, state, pilot_jobs, cpu_root, cpu_review)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'pilot-jobs', 'cpu-root', 'cpu-review', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = review(args.jobs, args.state, args.pilot_jobs, args.cpu_root, args.cpu_review, args.output)
    print(json.dumps(dict(status=result['status'], output=str(args.output))))
