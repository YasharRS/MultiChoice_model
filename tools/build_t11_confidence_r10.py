"""Build private GPU shards for the fixed t11 confidence replication."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import t11_confidence_r10_gpu as worker
from tools import build_goal41_k3_t11_focal_r10 as focal
from tools.build_goal38_k3_pool_common_pilot import protected_bootstrap
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import now, prepare_job, state_lock, write_json
from tools.upload_private_wang_bundles import validate
from tools.verify_private_gpu_submission import pinned_runtime


ROOT, WORK = focal.ROOT, focal.WORK
REMOTE = WORK / 'kaggle_parallel_vision'
PREFIX = 't11-confidence-r10-'
MODULE = 'behavioral/research/t11_confidence_r10_gpu.py'
BASE = REMOTE / 'goal41-k3-t11-focal-r10-20261112t045559z/source.zip'
BASE_SHA = '2de6d8d40bcdf09b01bcc86d071296aa557596433493062d8a23f00739f8162b'
CAPSULE_DIR = 't11_confidence_r10_inputs'
ASSIGNMENTS = {'yasharrs': (1, 2, 3), 'yshahir': (4, 5, 6), 'aahm18766': (7, 8, 9)}
SEEDS = worker.SEEDS
MAX_SHARD_BYTES = 120 * 2**20
RESERVE = 512 * 2**20
require = focal.require


def original():
    old_job, anchor_meta, anchor_array, anchor_ref, _, _, _, refs = focal.archived_inputs()
    inventory = focal.read(focal.checked(refs['original_t11_inventory']))
    row_path = focal.checked(refs['original_t11_R0_endpoints'])
    rows = sorted(focal.lines(row_path), key=lambda row: (row['batch'], row['slot']))
    require(len(rows) == 540 and {r['index'] for r in rows} == set(range(540)), 'Exact original 540 R0 required')
    old_batches, old_evidence, original_refs = [], [], []
    setting = anchor_meta['setting']
    for batch_number in range(5, 32):
        meta, e, activity_ref, meta_ref = focal.activity(inventory, batch_number)
        block = rows[20*(batch_number-5):20*(batch_number-4)]
        require(meta['valid_slots'] == list(range(20)) and meta['setting'] == setting
                and meta['decision_readout_policy'] == focal.worker.POLICY
                and meta['native_seed'] == focal.worker.OLD_SEED and meta['input_window_ms'] == [50, 1050.0],
                'Original t11 physical batch changed')
        for slot, (item, row) in enumerate(zip(meta['items'], block, strict=True)):
            require(row['repeat'] == 0 and row['split'] == 'test_noisy' and row['setting'] == setting
                    and row['native_seed'] == focal.worker.OLD_SEED and row['task'] == '3class'
                    and row['batch'] == batch_number and row['slot'] == slot
                    and all(row[k] == item[k] for k in ('index', 'source_id', 'label', 'noise_level', 'repeat', 'expected_slot'))
                    and row['physical_native_path'] == dict(ref=old_job['kernel_slug'], version=1,
                                                            batch=batch_number, slot=slot, seed=focal.worker.OLD_SEED),
                    'Original t11 stimulus, circuit, or stream identity changed')
        old_batches.append(block)
        old_evidence.append(e)
        original_refs.append(dict(batch=batch_number, activity=activity_ref, metadata=meta_ref))
    require(np.array_equal(old_evidence[0], anchor_array) and len(set(SEEDS.values()) | {focal.worker.OLD_SEED}) == 10
            and not set(SEEDS.values()) & set(focal.worker.SEEDS.values()), 'Anchor or repeat seed collision')
    return old_job, setting, anchor_ref, old_batches, np.stack(old_evidence), dict(refs, all_R0_batches=original_refs)


def build_plan(settings, rows, evidence, repeat_ids):
    def pack(number, repeat, block):
        anchor = number == 0
        return dict(index=number, phase='baseline_anchor' if anchor else worker.DATA_PHASE, setting=settings,
                    items=[focal.item(row['index'], repeat, slot) for slot, row in enumerate(block)],
                    native_seed=focal.worker.OLD_SEED if anchor else SEEDS[repeat], technical_replay=anchor)

    batches = [pack(0, 0, rows[0])]
    for repeat in repeat_ids:
        start = len(batches)
        batches.extend(pack(start+j, repeat, block) for j, block in enumerate(rows))
    plan = dict(schema='human_pilot_native_plan_v1', stage=worker.STAGE, task='3class', seed=1729,
                neural_seed=focal.worker.OLD_SEED, batch_size=20, native_execution=worker.BACKEND, batches=batches,
                human_outcomes_included=False, raw_human_records_included=False,
                coverage=dict(image_indices=list(range(540)), native_data_paths=540*len(repeat_ids),
                              repeats=list(repeat_ids), full_presented_noisy_coverage=True))
    plan['plan_sha256'] = fingerprint(plan)
    return plan, np.concatenate((evidence[:1], *([evidence] * len(repeat_ids))))


def source_bundle(path, extras):
    focal.checked(focal.bind(BASE), BASE_SHA)
    with ZipFile(BASE) as prior, ZipFile(path, 'x', ZIP_DEFLATED, compresslevel=5) as output:
        manifest = json.loads(prior.read('source_manifest.json'))
        require(set(prior.namelist()) == set(manifest['files']) | {'source_manifest.json'}
                and all(not manifest[key] for key in focal.FLAGS), 'Invalid protected parent bundle')
        files = {}
        for name, digest in sorted(manifest['files'].items()):
            member = PurePosixPath(name)
            require(not member.is_absolute() and '..' not in member.parts and '\\' not in name, 'Unsafe member')
            if member.parts[0] == 'focal_inputs':
                continue
            payload = prior.read(name)
            require(sha256(payload).hexdigest() == digest, 'Changed archived physical source ' + name)
            output.writestr(name, payload)
            files[name] = digest
        for name, source in sorted(extras.items()):
            require(name not in files, 'Source changes could replace approved dynamics')
            payload = source.read_bytes()
            output.writestr(name, payload)
            files[name] = sha256(payload).hexdigest()
        encoded = json.dumps(dict(schema='t11_confidence_r10_source_v1', files=files,
                                  archived_physics_sha256=BASE_SHA, **{k: False for k in focal.FLAGS}),
                             sort_keys=True).encode()
        output.writestr('source_manifest.json', encoded)
    with ZipFile(path) as archive:
        require(archive.testzip() is None, 'Packed source CRC mismatch')
    return focal.bind(path), sha256(encoded).hexdigest()


COLD = """
import json, sys
from pathlib import Path
import numpy as np
root, spec = (Path(p).resolve() for p in sys.argv[1:])
sys.path.insert(0, str(root))
from behavioral.research import t11_confidence_r10_gpu as worker
from behavioral.research import joint_intrinsic_image_gpu as parent
from decision import synaptic_precision_graph as graph
assert all(Path(m.__file__).resolve().is_relative_to(root) for m in (worker, parent, graph))
job = json.loads(spec.read_text(encoding='utf-8'))
capsule = worker.Frozen(job, root / job['evidence_capsule']['relative_directory'])
with np.load(root / job['baseline_anchor']['relative_path'], allow_pickle=False) as stored:
    reference = {key: stored[key] for key in stored.files}
    assert parent.verify_old_anchor(reference, job)['status'] == 'verified'
for i in range(len(job['native_plan']['batches'])):
    batch, evidence, physical, schedule = capsule.batch_input(i)
    assert all(item is not None for item in batch['items']) and schedule.shape == (30000, 20, 3)
    assert not schedule[:500].any() and not schedule[10500:].any()
    assert physical.to_dict() == batch['setting']['circuit'] and np.all((schedule >= 0) & (schedule <= 10000))
print('T11_R10_COLD_VERIFIED')
"""


def prepare_shard(run, account, repeats, origin, bootstrap, registration):
    old_job, setting, anchor, old_rows, evidence, refs = origin
    parent, parent_meta, parent_preparation, parent_server = bootstrap
    shard = f'{run}-{account}'
    out, dist = REMOTE / shard, ROOT / 'dist/kaggle_parallel_vision' / shard
    out.mkdir()
    name = 'wang-t11-confidence-r10'
    directory = dist / name
    directory.mkdir(parents=True)
    inputs = out / CAPSULE_DIR
    inputs.mkdir()
    plan, values = build_plan(setting, old_rows, evidence, repeats)
    array_path, capsule_meta = inputs / 'evidence.npz', inputs / 'manifest.json'
    np.savez_compressed(array_path, input_evidence=values)
    write_json(capsule_meta, dict(schema='t11_confidence_r10_inputs_v1', gain_hz=focal.worker.GAIN,
                                  file=array_path.name, sha256=focal.sha(array_path), plan_sha256=plan['plan_sha256'],
                                  checkpoint_sha256=focal.worker.CHECKPOINT, mapping_sha256=focal.worker.MAPPING))
    bundle, bundle_manifest = source_bundle(out / 'source.zip', {
        CAPSULE_DIR+'/manifest.json': capsule_meta, CAPSULE_DIR+'/evidence.npz': array_path, MODULE: ROOT/MODULE})
    source_name = 't11-r10-src-' + bundle['sha256'][:12]
    ref = f'{account}/{name}-{run.removeprefix(PREFIX)}'
    anchor_meta = dict(relative_path='input_anchor/activity.npz', sha256=anchor['sha256'], ref=old_job['kernel_slug'],
                       version=1, batch=focal.ANCHOR_INDEX, source_job=old_job['job'],
                       source_inventory_sha256=refs['original_t11_inventory']['sha256'])
    job = dict(job=name, account=account, profile=account, directory=str(directory), run_id=shard,
               round_id=old_job['round_id'], stage=worker.STAGE, family='Fixed t11 confidence R10', tasks=['3class'],
               n_choices=3, profiles=old_job['profiles'], kernel_slug=ref, native_execution=worker.BACKEND,
               native_seed=focal.worker.OLD_SEED, native_plan=plan, stimulus_envelope_ms=1050., gain_hz=focal.worker.GAIN,
               new_native_image_paths=540*len(repeats), repeat_ids=list(repeats), expected_version_number=1,
               requested_machine_shape='NvidiaTeslaT4', gpu_required=True, required_GPU_workers=2,
               required_docker_image=parent['required_docker_image'], required_nvcc_version=parent['required_nvcc_version'],
               wall_seconds=5400, save_reserve_seconds=300, expected_checkpoint_sha256={'3class': focal.worker.CHECKPOINT},
               baseline_anchor=anchor_meta, decision_readout=focal.worker.POLICY, synaptic_CPU_reference=old_job['synaptic_CPU_reference'],
               evidence_capsule=dict(relative_directory=CAPSULE_DIR, manifest_sha256=focal.sha(capsule_meta)),
               human_data_uploaded=False, raw_human_records_included=False, human_fitting=False, snn_training=False,
               recurrent_fitting=False, fixed_vision_and_connector=True, changed_parameters=[], no_automatic_next_stage=True,
               bundle_path=bundle['path'], bundle_sha256=bundle['sha256'],
               bundle_input=dict(ref=f'{account}/{source_name}', version=1, is_private=True,
                                 file_name='t11_confidence_r10.bin', sha256=bundle['sha256']),
               expected_input_versions={source_name: dict(owner=account, version=1)})
    notebook = focal.notebook(parent, parent_meta, job)
    notebook['cells'][0]['source'] = '# Fixed t11 neural repeats for confidence controls'
    notebook['cells'][1]['source'] = notebook['cells'][1]['source'].replace(focal.MODULE.replace('/', '.')[:-3],
                                                                         MODULE.replace('/', '.')[:-3])
    note = directory / 'native_images.ipynb'
    write_json(note, notebook)
    job['notebook_sha256'] = focal.sha(note)
    write_json(directory/'kernel-metadata.json', dict(parent_meta, id=ref, title=ref.split('/')[1], code_file=note.name,
                                                       dataset_sources=[job['bundle_input']['ref']]))
    job_spec = directory/'job-spec.json'
    write_json(job_spec, job)
    verify_notebook_job(note, job)
    prepare_job(job)
    validate(job)
    pinned_runtime(job)
    manifest, state = dist/'jobs_manifest.json', out/'deployment.json'
    write_json(manifest, dict(schema='parallel_vision_jobs_v1', run_id=shard, stage=worker.STAGE, jobs=[job],
                              round_id=job['round_id'], raw_human_upload=False))
    write_json(state, dict(schema='parallel_vision_deployment_v1', run_id=shard, jobs_manifest=str(manifest),
                           jobs={name: dict(job=name, ref=ref, profile=account, account=account,
                                            status='PREPARED_NOT_SUBMITTED', version_number=None)}))
    with TemporaryDirectory(dir=WORK, prefix='t11-cold-') as temp:
        folder = Path(temp)/'source'
        with ZipFile(bundle['path']) as archive:
            archive.extractall(folder)
        process = subprocess.run([str(WORK/'vision_runtime/Scripts/python.exe'), '-I', '-B', '-X', 'utf8', '-c', COLD,
                                  str(folder), str(job_spec)], cwd=temp, capture_output=True, text=True,
                                 encoding='utf-8', timeout=120)
    cold_log = out/'cold_source_preflight.log'
    cold_log.write_text(process.stdout + process.stderr, encoding='utf-8')
    require(process.returncode == 0 and 'T11_R10_COLD_VERIFIED' in process.stdout,
            f'Cold source/schedule validation failed; see {cold_log}')
    cold = out/'cold_source_preflight.json'
    write_json(cold, dict(status='verified_offline_before_submission', registration=registration,
                          jobs_manifest=focal.bind(manifest), source_target_rows_included=False,
                          exact_original_schedules=True, code_log=focal.bind(cold_log), new_native_image_paths=1620))
    preparation = out/'preparation.json'
    write_json(preparation, dict(schema='t11_confidence_r10_preparation_v1', status='prepared_offline_not_submitted',
                                 run_id=shard, builder=focal.bind(__file__), jobs_manifest=focal.bind(manifest),
                                 registration=registration, deployment=str(state), initial_deployment=focal.bind(state),
                                 cold_source_preflight=focal.bind(cold), source_bundle=bundle,
                                 source_manifest_sha256=bundle_manifest, pinned_parent_preparation=parent_preparation,
                                 pinned_parent_server=parent_server, repeat_ids=list(repeats), new_native_image_paths=1620,
                                 maximum_published_bytes=MAX_SHARD_BYTES, expected_ref=ref, expected_version=1,
                                 raw_human_data_uploaded=False, new_remote_submissions=0))
    return focal.bind(preparation)


def prepare(run):
    require(re.fullmatch(PREFIX+r'\d{8}t\d{6}z', run), 'Fresh lower-case UTC run identifier required')
    required = RESERVE + len(ASSIGNMENTS) * MAX_SHARD_BYTES + 24*2**20
    require(disk_usage(WORK).free >= required, 'Insufficient shared space for source, backups and local save reserve')
    root = REMOTE / run
    with state_lock(root):
        root.mkdir()
        origin, bootstrap = original(), protected_bootstrap()
        registration = root/'registration.json'
        write_json(registration, dict(schema='t11_confidence_r10_registration_v1', status='registered_before_simulation',
                                      builder=focal.bind(__file__), worker=focal.bind(ROOT/MODULE), source=focal.bind(BASE),
                                      original=origin[-1], exact_circuit=origin[1], locked_readout=focal.worker.POLICY,
                                      repeats=10, original_image_paths=540, new_image_paths=4860,
                                      accounts={a: list(r) for a,r in ASSIGNMENTS.items()},
                                      seeds={'0': focal.worker.OLD_SEED, **{str(n): s for n,s in SEEDS.items()}},
                                      reused_R0=True, different_seeds_for_each_image_repeat=True,
                                      paired_random_streams_across_image_batches_within_a_repeat=True,
                                      each_repeat_has_all_540_images=True, raw_human_uploaded=False, registered_at=now()))
        shards = [prepare_shard(run, account, repeats, origin, bootstrap, focal.bind(registration))
                  for account, repeats in ASSIGNMENTS.items()]
        path = root/'preparation_index.json'
        write_json(path, dict(schema='t11_confidence_r10_dispatch_index_v1', registration=focal.bind(registration),
                              preparations=shards, status='verified_offline_not_submitted'))
        return focal.bind(path)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    print(json.dumps(prepare(parser.parse_args().run_id), indent=2))
