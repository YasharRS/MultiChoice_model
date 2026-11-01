"""Independently verify four separately identified paired-learning SNN caches.

No classifier fitting, training, neuron simulation or human observations.
All original TEST pixels/features must reproduce; TRAIN sources stay disjoint.
Preserved three-case collector SHA256 55c45a5e453d1b7d2b9e31819806744c471ca43f78c48ae5fc491a03fc13fd27.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, write, sha, artifact
from bridge.data import TASKS, fingerprint
from tools.collect_kaggle_wang_results import Inventory

CASES = ('original', 'physical_initial', 'sg', 'class_stdp')
LEVELS = (0., .68, .74, .8, .86, .92)


def require(value, message):
    if not value:
        raise ValueError(message)


def row_key(row):
    return row['split'], row['row_index']


def validate_events(arrays, n):
    require(set(arrays) == {c + '__' + r for c in CASES for r in ('global_sum', 'regional_sum')},
            'Unexpected sensory cases or representations')
    activity = {}
    for case in CASES:
        g, r = arrays[case + '__global_sum'], arrays[case + '__regional_sum']
        require(g.dtype == np.uint16 and r.dtype == np.uint8 and
                g.shape == (n, 30, 400) and r.shape == (n, 30, 400, 3, 3),
                'First-event geometry/dtype differs')
        require(np.array_equal(g, r.sum(axis=(-2, -1))) and
                np.all(r.sum(axis=1) <= 25) and np.all(g.sum(axis=1) <= 225),
                'Spatial partition or first-event temporal bounds differ')
        activity[case] = g.sum(axis=(1, 2)).tolist()
    return activity


def check_two_GPU_samples(telemetry,ref):
    matched=[s for s in telemetry if s.get('ref')==ref and type(s.get('version_number')) is int and s['version_number']==1
             and s.get('source')=='notebook_nvidia_smi' and len(s.get('gpus',[]))==2
             and all(type(g.get('index')) is int for g in s['gpus']) and {g['index'] for g in s['gpus']}=={0,1}]
    concurrent=[s for s in matched if all(type(g.get('utilization_percent')) in (int,float)
                and np.isfinite(g['utilization_percent']) and 0<g['utilization_percent']<=100 for g in s['gpus'])]
    require(bool(concurrent),'No measured concurrent activity from both assigned GPUs')
    return dict(exact_version_samples=len(matched),samples_with_both_GPUs_active=len(concurrent),
                last_concurrent_measurement=concurrent[-1].get('measured_at'),live_utilization=False)


def validate_layout(rows, task, expected_train_sources, workers):
    classes, (_, nc, nn), _ = TASKS[task]
    require(workers in (1, 2), 'One/two actual GPU workers required')
    expected = dict(train_augmented=expected_train_sources * 6, test_clean=nc, test_noisy=nn)
    require(len(rows) == sum(expected.values()) and len({row_key(r) for r in rows}) == len(rows),
            'Missing/duplicated image/noise rows')
    result = {}
    for split, n in expected.items():
        values = sorted((r for r in rows if r['split'] == split), key=lambda r: r['row_index'])
        require([r['row_index'] for r in values] == list(range(n)), 'Original split order/coverage differs')
        for row in values:
            require(type(row['label']) is int and 0 <= row['label'] < len(classes) and
                    row['source_id'].split('/', 1)[0] == classes[row['label']], 'Class/source order differs')
            shard = int.from_bytes(hashlib.sha256(row['source_id'].encode()).digest()[:8], 'little') % workers
            require(row['_shard'] == shard, 'Canonical source/noise group crossed GPU shards')
        result[split] = values
    train = result['train_augmented']; groups = {}
    for row in train:
        require(row['noise_level'] in LEVELS and row['row_index'] ==
                row['canonical_index'] * 6 + LEVELS.index(row['noise_level']), 'TRAIN bin/noise order differs')
        groups.setdefault(row['source_id'], []).append(row)
    require(len(groups) == expected_train_sources, 'TRAIN source count differs')
    for group in groups.values():
        require(sorted(r['noise_level'] for r in group) == list(LEVELS) and
                len({r['canonical_index'] for r in group}) == 1 and len({r['label'] for r in group}) == 1,
                'All six derivatives must belong to one TRAIN source and class')
    test_sources = {r['source_id'] for r in result['test_clean']}
    require(not set(groups) & test_sources, 'Visual TRAIN/TEST source overlap')
    require({r['source_id'] for r in result['test_noisy']} == test_sources, 'Clean/noisy TEST source identity differs')
    for split, levels in [('test_clean', (0.,)), ('test_noisy', LEVELS[1:])]:
        require(all(r['noise_level'] in levels for r in result[split]), 'Wrong TEST noise levels')
        require(len({(r['source_id'], r['noise_level']) for r in result[split]}) == len(result[split]),
                'Duplicate source/noise identity')
        for label in range(len(classes)):
            for level in levels:
                require(sum(r['label'] == label and r['noise_level'] == level for r in result[split]) == 36,
                        'TEST class/noise coverage differs')
    return result


def check_noise_audit(row):
    audit = row['input']
    require(audit['kind'] == 'generated_visual_TRAIN' and audit['source_id'] == row['source_id'],
            'TRAIN input provenance differs')
    require(audit['spec'] == dict(level=row['noise_level'], mode='cumulative', seed=42, gray=127, jpeg_quality=95),
            'Matched noise/JPEG recipe differs')
    expected_seed = int.from_bytes(hashlib.blake2b(
        ('42|' + row['source_id'] + '|cumulative|shared-prefix').encode(), digest_size=8).digest(), 'little')
    require(audit['derived_seed'] == expected_seed and audit['visible_pixels'] > 0 and
            audit['selected_pixels'] == int(audit['visible_pixels'] * row['noise_level']) and
            0 <= audit['changed_foreground_pixels'] <= audit['selected_pixels'] and
            audit['image_space_background'] == 127 and audit['legacy_absolute_path_seed'] is False,
            'Foreground selection count, background or canonical random seed differs')
    require(all(len(audit[key]) == 64 for key in ('mask_sha256', 'encoded_sha256')), 'Missing pixel hashes')


def collect(jobs_path, state_path, output):
    jobs_path, state_path, output = map(lambda p: Path(p).resolve(), (jobs_path, state_path, output))
    require(not output.exists(), 'Keep every independent verification immutable')
    manifest, deployment = read(jobs_path), read(state_path)
    require(manifest['run_id'] == deployment['run_id'] and len(manifest['jobs']) == 1, 'Wrong deployment')
    job = manifest['jobs'][0]; task = job['tasks'][0]; saved = deployment['jobs'][job['job']]
    require(job['stage'] == 'research_paired_learning_cache' and job['family']=='paired_learning_cache' and job['required_GPU_workers']==2 and job['cases'] == list(CASES) and
            not job['snn_training'] and not job['human_data_uploaded'], 'Wrong scientific scope')
    require(saved['status'] == 'COMPLETE' and saved['ref'] == job['kernel_slug'] and
            saved['version_number'] == 1, 'Completed exact v1 required')
    inv = Inventory(state_path.parent / 'artifact_inventory' / (job['job'] + '.json'), job, saved, state_path.parent)
    require(inv.value['backup_complete'], 'Preserve every published file before verification')
    expected = dict(job); expected.pop('notebook_sha256', None)
    remote = inv.json('remote_job_manifest.json'); report = inv.json('research_outputs/report.json')
    require(remote == report and remote['job'] == expected and remote['status'] == 'complete' and
            not remote['snn_training'] and not remote['human_data_uploaded'] and remote['worker_exit_code'] == 0 and
            remote['torch']['cuda_available'], 'Remote job/result/CUDA scope differs')
    require(sha(job['bundle_path']) == job['bundle_sha256'], 'Source ZIP changed')
    with zipfile.ZipFile(job['bundle_path']) as z:
        source = json.loads(z.read('source_manifest.json'))
        require(source['snn_training'] is False and source['human_data_included'] is False, 'Source scope differs')
        for name, digest in source['files'].items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest == sha(inv.get('research_code/' + name)),
                    'Published scientific code changed: ' + name)
    vendor = jobs_path.parent / 'vendor.zip'
    require(sha(vendor) == job['vendor_sha256'], 'Vendor ZIP changed')
    with zipfile.ZipFile(vendor) as z:
        for name in z.namelist():
            if not name.endswith('/'):
                require(sha(inv.get('research_code/_vendor/' + name)) == hashlib.sha256(z.read(name)).hexdigest(),
                        'Published dependency changed')
    preparation = read(state_path.parent / 'preparation.json'); inputs = Path(preparation['inputs'])
    require(sha(inputs) == preparation['inputs_sha256'] == job['input_audit_sha256'], 'Input audit changed')
    audit = read(inputs)
    from tools.build_paired_learning_cache import checked_inputs
    checked,learning_job=checked_inputs(inputs)
    require(checked==audit and audit['trained_cases']==job['trained_cases'] and audit['fixed_channel_thresholds']==job['fixed_channel_thresholds'],
            'Pinned paired learning inputs differ')
    require(sha(learning_job['bundle_path'])==source['learning_parent_bundle_sha256']==learning_job['bundle_sha256'],
            'Paired learning parent source changed')
    with zipfile.ZipFile(learning_job['bundle_path']) as parent:
        retained=json.loads(parent.read('source_manifest.json'))['files']
    require(source['retained_learning_source_files_sha256']==retained
            and set(source['files'])==set(retained)|{'vision/paired_learning_cache.py'}
            and all(source['files'][name]==digest for name,digest in retained.items()),
            'A preserved vision/encoder/threshold implementation changed')
    learned_inventory=read(audit['source_inventory'])
    require(sha(audit['source_inventory'])==audit['source_inventory_sha256'],'Paired learning source inventory changed')
    for case in ('sg','class_stdp'):
        spec=job['trained_cases'][case]
        weight=artifact(learned_inventory,spec['canonical_weight_path']);metadata_path=artifact(learned_inventory,spec['canonical_metadata_path'])
        metadata=read(metadata_path)
        require(sha(weight)==spec['weight_sha256'] and sha(metadata_path)==spec['metadata_sha256']
                and metadata['parameter_sha256']==spec['parameter_sha256'] and metadata['family']==spec['family']
                and metadata['channel_thresholds']==job['fixed_channel_thresholds'],'Nominated learning arm/activation changed')
    thresholds=np.asarray(job['fixed_channel_thresholds']['values'],dtype=np.float32)
    require(thresholds.shape==(400,) and np.isfinite(thresholds).all() and np.all(thresholds>0)
            and hashlib.sha256(thresholds.tobytes()).hexdigest()==job['fixed_channel_thresholds']['sha256'],
            'Saved initial-mass physical thresholds differ')
    old_proof=read(audit['original_TEST_proof'])['tasks'][task]
    prefix = 'research_outputs/feature_cache/'
    result = inv.json(prefix + 'manifest.json')
    require(result == remote['feature_result'] and result['job'] == expected and
            result['schema'] == 'paired_learning_feature_bank_v1' and result['status'] == 'complete' and
            not result['snn_training'] and not result['human_data_uploaded'] and
            result['completed_rows'] == job['expected_rows'], 'Frozen feature worker incomplete')
    count = result['worker_count']; require(count==2 and set(result['shards']) == {'0','1'}, 'Two actual GPU shards required')
    rows, chunks, models = [], [], None
    equality_checks = 0
    for number in range(count):
        folder = prefix + 'shard' + str(number) + '/'
        shard = inv.json(folder + 'cache_manifest.json')
        require(shard == result['shards'][str(number)] and shard['schema']=='paired_learning_feature_shard_v1' and shard['status'] == 'complete' and
                shard['weights_unchanged'] and shard['source_hashes_verified_at_read'] and
                shard['geometry'] == [30, 400, 15, 15] and shard['blank_events'] == 0 and
                not shard['snn_training'] and not shard['human_data_used'] and not shard['full_spatial_tensors_saved'] and
                shard['train_sources_digest'] == job['train_sources_digest'] and shard['shard'] == number and
                shard['shard_count'] == count and shard['device'] == 'cuda:' + str(number), 'Frozen GPU shard scope differs')
        require(shard['full_path_equality_checks'] >= 1, 'Shared prefix was not checked against full inference')
        equality_checks += shard['full_path_equality_checks']
        if models is None:
            models = shard['models']
        require(shard['models'] == models and set(models) == set(CASES), 'Model/activation identity crossed shards')
        tested = 0; completed = 0; shard_rows = []
        for part in shard['chunks']:
            array_path, row_path = inv.get(folder + part['array']), inv.get(folder + part['rows'])
            require(sha(array_path) == part['sha256'] and sha(row_path) == part['rows_sha256'] and
                    array_path.stat().st_size == part['bytes'], 'Feature/row chunk changed')
            values = json.loads(row_path.read_text()); require(len(values) == part['n'], 'Chunk row count differs')
            with np.load(array_path, allow_pickle=False) as a:
                arrays = {key: a[key] for key in a.files}; activity = validate_events(arrays, len(values))
                for i, row in enumerate(values):
                    row['_shard'] = number
                    row['activity'] = {case: activity[case][i] for case in CASES}
                    if row['split'] == 'train_augmented':
                        check_noise_audit(row)
                    else:
                        spec = job['reference_test'][row['split']]; index = row['row_index']
                        require(0 <= index < spec['n'] and row['input']['kind'] == 'original_TEST_file' and
                                row['input']['image_sha256'] == spec['image_sha256'][index], 'Actual TEST pixels changed')
                        for representation in ('global_sum', 'regional_sum'):
                            actual = hashlib.sha256(arrays['original__' + representation][i].tobytes()).hexdigest()
                            require(actual == spec['feature_sha256'][index][representation], 'Original TEST feature reproduction failed')
                        tested += 1
            rows.extend(values); shard_rows.extend(values); completed += len(values)
            chunks.append(dict(array_path=str(array_path), sha256=part['sha256'], rows_path=str(row_path),
                               rows_sha256=part['rows_sha256'], n=len(values), shard=number))
        require(completed == shard['completed_rows'] == shard['expected_rows'] and
                tested == shard['reference_test_rows_checked'], 'Shard coverage differs')
        expected_checks = {(r['split'], r['label'], r['noise_level']) for r in shard_rows
                           if r['noise_level'] in (0., .92)}
        require(shard['full_path_equality_checks'] == len(expected_checks),
                'Shared/full inference equality coverage differs')
    layout = validate_layout(rows, task, job['expected_train_sources'], count)
    for case,identity in models.items():
        trained=case in ('sg','class_stdp');spec=job['trained_cases'][case] if trained else None
        require(identity['task']==task and identity['classes']==list(TASKS[task][0])
                and identity['profile']==job['preprocessing'] and identity['model_settings']==job['model_settings'],'Case activation differs')
        require(identity['parameter_sha256']==(spec['parameter_sha256'] if trained else job['expected_initial_parameter_sha256'])
                and identity['checkpoint_sha256']==(spec['weight_sha256'] if trained else job['expected_checkpoint_sha256'][task])
                and identity['channel_threshold_sha256']==(None if case=='original' else job['fixed_channel_thresholds']['sha256']),
                'Original/physical/SG/class-STDP identity differs')
        if trained:
            require(identity['checkpoint_metadata_sha256']==spec['metadata_sha256']
                    and identity['learning_arm']==spec['learning_arm'] and identity['learning_family']==spec['family'],
                    'Distinct learning arm metadata was mixed')
    telemetry=[json.loads(line) for line in inv.get('research_outputs/gpu_samples.jsonl').read_text().splitlines() if line.strip()]
    GPU_activity=check_two_GPU_samples(telemetry,job['kernel_slug'])
    for split in ('test_clean', 'test_noisy'):
        old = old_proof['splits'][split]; require(sha(old['samples_path']) == old['samples_sha256'], 'Original TEST rows changed')
        original = json.loads(Path(old['samples_path']).read_text())
        key = lambda r: (r['source_id'], r['label'], r['noise_level'], r['split'])
        require(list(map(key, layout[split])) == list(map(key, original)), 'TEST label/image/noise order differs from original')
    output.mkdir(parents=True)
    splits = {}
    for split, values in layout.items():
        path = output / (split + '_samples.json'); write(path, values)
        splits[split] = dict(n=len(values), samples_path=str(path), samples_sha256=sha(path))
    proof = dict(schema='verified_paired_learning_SNN_cases_v1', status='verified', task=task, classes=list(TASKS[task][0]),
        cases=models, ref=job['kernel_slug'], version=1, chunks=chunks, splits=splits,
        jobs_manifest=str(jobs_path), jobs_manifest_sha256=sha(jobs_path), inventory=str(inv.path), inventory_sha256=sha(inv.path),
        source_bundle_sha256=job['bundle_sha256'], input_audit=str(inputs), input_audit_sha256=sha(inputs),
        verifier_sha256=sha(__file__), all_original_TEST_pixels_and_features_match=True, shared_full_route_checks=equality_checks,
        every_case_saw_identical_pixels=True, extracted_rows=len(rows), case_feature_rows=len(rows)*4,
        snn_training=False, classifier_fitting=False, human_fit_accepted=False, human_data_used=False,
        prior_kernel_TRAIN_recipe_is_different=True, source_split_disjoint=True,
        both_GPU_activity_measured=True,paired_learning_source_review_sha256=audit['review_sha256'],
        historical_GPU_activity=GPU_activity,
        retained_learning_source_files_sha256=source['retained_learning_source_files_sha256'])
    write(output / 'comparison.json', proof)
    return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args(); value = collect(a.jobs, a.state, a.output)
    print(json.dumps({key: value[key] for key in ('status', 'task', 'extracted_rows', 'case_feature_rows')}))
