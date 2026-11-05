"""Build two portable identity-transfer capsules, without uploading anything.

Only learned operator weights, frozen model payloads and stimulus metadata are
portable. The local proposal report, including human aggregate targets, is
deliberately not copied. Original logical parent paths are preserved by hardlinks.
"""
from pathlib import Path
import argparse, json, os, shutil, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.score_goal33_native_point import read, bind, bound
from bridge.class_shared_coupling_capsule import SCHEMA, mapping_identity, ClassSharedEvidenceCapsule

WORK = ROOT.parent/'work'


def clone_immutable(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if (not source.is_relative_to(WORK.resolve()) or not destination.is_relative_to(WORK.resolve())
            or not source.is_dir() or destination.exists()):
        raise ValueError('Fresh work-contained immutable parent view required')
    def link(a, b):
        a = Path(a).resolve()
        if not a.is_relative_to(source) or not a.is_file():
            raise ValueError('Parent payload escaped the inspected immutable directory')
        try: os.link(a, b)
        except OSError: shutil.copyfile(a, b)
        if bind(a)['sha256'] != bind(b)['sha256']:
            raise ValueError('Parent copy changed bytes')
        return b
    shutil.copytree(source, destination, copy_function=link,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))


def prepare(registration, output):
    start, tick = time.process_time(), time.monotonic()
    reg = read(registration); review = bound(reg['direction_review'])
    if (review['status'] != 'verified_TRAIN_proposal_directions_not_native_fits'
            or reg['raw_human_upload'] or reg['new_remote_submissions'] != 0):
        raise ValueError('Independently reviewed proposal and local-only preparation required')
    for name, digest in reg['source_sha256'].items():
        if bind(ROOT/name)['sha256'] != digest: raise ValueError('Registered preparation source changed')
    preparation = bound(review['manifest']); origin = bound(reg['original_jobs'])
    original_work = Path(reg['original_work']).resolve(); output = Path(output).resolve()
    if not output.is_relative_to(WORK.resolve()) or output.exists():
        raise FileExistsError('Fresh separate work capsule directory required')
    fallback = sum(p.stat().st_size for task in ('3class', '4class')
        for d in ('evidence_inputs', 'human_evidence')
        if (original_work/'source_portable'/task/d).exists()
        for p in (original_work/'source_portable'/task/d).rglob('*') if p.is_file())
    forecast = dict(copy_fallback_bytes=fallback, preparation_bytes=2*1024**2,
                    save_reserve_bytes=512*1024**2)
    if shutil.disk_usage(WORK).free < sum(forecast.values()):
        raise OSError('Portable fallback plus save reserve does not fit')
    output.mkdir(parents=True); records = {}
    for task, spec in preparation['tasks'].items():
        proposal = bound(spec)
        if review['tasks'][task]['result'] != spec:
            raise ValueError('Proposal differs from independently reviewed direction')
        job = next(j for j in origin['jobs'] if j['tasks'] == [task]); old = job['evidence_capsule']
        source = original_work/'source_portable'/task; task_root = output/task; task_root.mkdir()
        for directory in ('evidence_inputs', 'human_evidence'):
            if (source/directory).exists(): clone_immutable(source/directory, task_root/directory)
        root = task_root/'class_shared_evidence'; root.mkdir()
        weights = proposal['portable_weights']; bound_path = Path(weights['path'])
        if bind(bound_path) != weights: raise ValueError('Learned weight identity changed')
        shutil.copyfile(bound_path, root/'operator_weights.npz')
        parent = read(task_root/old['relative_directory']/'manifest.json')
        manifest = dict(schema=SCHEMA, task=task, classes=proposal['class_order'], identity=parent['identity'],
            parent=dict(directory=old['relative_directory'], manifest_sha256=old['manifest_sha256'],
                case='source_0' if task == '3class' else 'causal-kernel',
                mapping_sha256=proposal['base_head_sha256'], contrast=proposal['fixed_parent_contrast'],
                positive_scale95=proposal['original_static_clean_TRAIN_q95'],
                circuit=proposal['frozen_circuit_parameters']),
            weights=dict(relative_path='operator_weights.npz', sha256=weights['sha256']),
            parameters=dict(mix=0., gain=1., temporal_tilt=0.), context='source_0',
            TRAIN_signature=proposal['original_TRAIN_signature'],
            training_scope='human_ownTRAIN_native_response_proposal_direction',
            human_supervision_used=True, raw_human_records_included=False,
            human_response_targets_included=False, SNN_training=False,
            per_image_normalization=False, probabilities_are_sensory_input=False)
        manifest['mapping_sha256'] = mapping_identity(manifest)
        write_json(root/'manifest.json', manifest)
        cap = ClassSharedEvidenceCapsule(root, bind(root/'manifest.json')['sha256'], task,
                                         proposal['base_checkpoint_sha256'])
        records[task] = dict(manifest=bind(root/'manifest.json'), portable_root=str(task_root),
            portable_files=[str(p.relative_to(task_root)).replace('\\', '/')
                for p in sorted(task_root.rglob('*')) if p.is_file()],
            original_checkpoint_sha256=proposal['base_checkpoint_sha256'],
            effective_mapping_sha256=cap.cases['class-shared-transfer']['mapping_sha256'],
            prior_parent_mapping_sha256=proposal['base_head_sha256'],
            prepared_images=len(cap.samples['test_noisy']), independent_input_review_pending=True)
    result = dict(schema='class_shared_coupling_identity_capsules_preparation_v33',
        status='portable_identity_capsules_prepared_not_submitted', registration=bind(registration),
        direction_review=reg['direction_review'], tasks=records, storage_forecast=forecast,
        raw_human_or_target_upload=False, new_remote_submissions=0, new_native_paths=0,
        held_human_outcomes_read=False, human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-start, wall_seconds=time.monotonic()-tick)
    write_json(output/'manifest.json', result); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = prepare(a.registration, a.output)
    print(json.dumps(dict(status=r['status'], new_remote_submissions=0)))
