"""Independent offline review of complete Goal37 recurrence input programs.

No network, neural simulation, fitting or human response table is opened. The
scalar reconstruction uses frozen evidence arrays, explicit class compression,
fixed clean-TRAIN scaling and an independently calculated 0.1ms schedule.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research import recurrence_interaction_domain as domain
from behavioral.research.recurrence_interaction_ax import identity_hash
from behavioral.research.recurrence_interaction_plan import load_capsule, make_plan, DATA_PHASE
from behavioral.research.recurrence_interaction_input import batch_input
from decision.config import WangConfig
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.recurrence_interaction_source import verify as verify_sources
from tools.verify_private_gpu_submission import pinned_runtime

ACCOUNTS = {'3class': {'yasharrs': 'yasharrs', 'yshahir': 'yshahir', 'aahm18766': 'aahm18766'},
            '4class': {'yasharrshahir': 'personal', 'ibrainbytes': 'ibrainbytes', 'barekati77': 'barekati77'}}
SOURCE_FLAGS = ('contains_human_data', 'human_outcomes_included', 'human_response_targets_included',
                'contains_vision_weights')


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(binding):
    path = Path(binding['path']).resolve(strict=True)
    require(bind(path) == binding, 'Immutable preparation dependency changed: '+path.name)
    return path


def safe_member(name):
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (isinstance(name, str) and bool(name) and '\\' not in name and ':' not in name
            and not path.is_absolute() and '..' not in path.parts and '.' not in path.parts)


def source_bundle(path, source_root, registration):
    """Hash every member against both its inventory and the extracted origin."""
    source_root = Path(source_root).resolve()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and all(safe_member(n) for n in names),
                'Duplicate or unsafe member in native source ZIP')
        manifest_bytes = archive.read('source_manifest.json')
        manifest = json.loads(manifest_bytes)
        require(set(names) == set(manifest['files']) | {'source_manifest.json'}
                and all(manifest.get(n) is False for n in SOURCE_FLAGS),
                'Private model source must contain no human observations, targets or SNN checkpoints')
        require(manifest.get('fixed_SNN_and_connector') is True,
                'The source capsule must explicitly preserve SNN and class-head identity')
        for name, digest in manifest['files'].items():
            require(safe_member(name), 'Source inventory member escaped its root')
            payload = archive.read(name)
            origin = (source_root/name).resolve()
            require(origin.is_relative_to(source_root) and hashlib.sha256(payload).hexdigest() == digest
                    and origin.is_file() and sha(origin) == digest,
                    'ZIP/origin payload differs: '+name)
            if name in registration['source_sha256']:
                require(digest == registration['source_sha256'][name],
                        'Submitted executable differs from its prospective registration: '+name)
        require((source_root/'source_manifest.json').read_bytes() == manifest_bytes,
                'Origin source inventory differs from submitted source inventory')
    return dict(source_bundle=bind(path), source_manifest=bind(source_root/'source_manifest.json'),
                files=len(manifest['files']), source_bytes=sum((source_root/n).stat().st_size for n in manifest['files']))


def manual_program(capsule, batch, config):
    """Rebuild ordered evidence and Hz without any production input helper."""
    k, setting = config.n_choices, batch['setting']
    require((config.batch_size, config.dt_ms, config.duration_ms, config.stim_on_ms, config.stim_off_ms)
            == (20, .1, 3000., 50., 1050.), 'Protected native clock and full batch must remain fixed')
    require(len(batch['items']) == 20 and setting['window_ms'] == 1000., 'Exactly20 physical input slots required')
    physical = domain.SynapticCircuit.from_dict(setting['circuit'])
    require(physical.to_dict() == setting['circuit'] and physical.ampa_decay_ms == 2.
            and physical.sensory_event_scale == 1., 'The sensory event kinetics may not change')
    name = setting['evidence_case']; case = capsule.cases[name]
    gain = 40.*float(setting['gain'])/float(case['positive_scale95'])
    require(np.isfinite(gain) and gain > 0, 'One positive fixed clean visual TRAIN scale is required')
    evidence = np.zeros((20, 30, k), dtype=np.float64); slots = []
    kinds = {'control' in item for item in batch['items'] if item is not None}
    require(len(kinds) == 1, 'Do not mix control and image inputs')
    for slot, item in enumerate(batch['items']):
        if item is None:
            continue
        slots.append(slot)
        if 'control' in item:
            if item['control'] == 'background':
                rates = np.zeros(k, dtype=np.float64)
            elif item['control'] == 'equal':
                rates = np.full(k, 40., dtype=np.float64)
            elif item['control'] == 'preferred':
                require(type(item['preferred']) is int and 0 <= item['preferred'] < k,
                        'A preferred-control class must be explicit')
                rates = np.full(k, 40.*(1.-.256/(k-1)), dtype=np.float64)
                rates[item['preferred']] = 40.*(1.+.256)
            else:
                raise ValueError('Unregistered nominal control')
            evidence[slot] = rates/gain
            continue
        require(item['split'] == 'test_noisy' and type(item['index']) is int,
                'Only original presented noisy image inputs are allowed')
        sample = capsule.samples['test_noisy'][item['index']]
        require(all(item[n] == sample[n] for n in ('source_id', 'label', 'noise_level')),
                'Frozen image/class/noise order changed')
        raw = capsule.arrays[name]['test_noisy'][item['index']]
        require(raw.dtype == np.float64 and raw.shape == (30, k) and np.isfinite(raw).all()
                and not np.any(raw < 0), 'Frozen full-precision nonnegative evidence required')
        fraction = float(setting['contrast'])
        evidence[slot] = raw if fraction == 1 else fraction*raw+(1.-fraction)*raw.mean(axis=1, keepdims=True)
    # Integer scalar boundaries avoid the production linspace implementation.
    boundaries = [500+round(10000*b/30) for b in range(31)]
    schedule = np.zeros((30000, 20, k), dtype=np.float64)
    for b in range(30):
        schedule[boundaries[b]:boundaries[b+1]] = evidence[:, b]*gain
    require(np.isfinite(schedule).all() and not np.any(schedule < 0) and not np.any(schedule*.0001 > 1),
            'Native nonnegative Hz/Bernoulli domain violated; no clipping')
    return evidence, gain, slots, physical, schedule


def expected_streams(capsule):
    samples = capsule.samples['test_noisy']
    ordered = sorted(range(len(samples)), key=lambda i: hashlib.sha256(
        ('0|full-repeated|test_noisy|'+samples[i]['source_id']+'|'+
         format(samples[i]['noise_level'], '.12g')).encode()).hexdigest())
    return {index: (position % 20, 0) for position, index in enumerate(ordered)}


def point_request(group, spec, registration, task):
    require(group['context'] == 'source_0' and group['identity']['task'] == task
            and group['identity']['objective_sha256'] == registration['sha256']
            and group['identity_sha256'] == identity_hash(group['identity']),
            'Immutable full-ownTRAIN optimizer identity changed')
    candidates = [p for p in group['candidates'] if p['parameter_key'] == spec['parameter_key']]
    require(len(candidates) == 1, 'Exactly one prospective reserved point must own this job')
    point = candidates[0]
    require(point['status'] == 'pending' and point['objective'] is None
            and point['parameters'] == domain.circuit(task, point['unit_point']).to_dict()
            and point['parameter_key'] == domain.key(task, 'source_0', point['unit_point'])
            and point['evaluation_key'] == fingerprint(dict(identity_sha256=group['identity_sha256'],
                                                           parameter_key=point['parameter_key']))
            and spec['optimizer_identity_sha256'] == group['identity_sha256']
            and spec['parameter_order'] == list(domain.ORDER)
            and all(point[n] == spec[n] for n in ('parameters', 'unit_point', 'trial_index', 'method',
                                                 'parameter_key', 'evaluation_key')),
            'Native physical point differs from the exact pending Ax reservation')
    state = read(checked(group['ax_state_binding'])); history = read(checked(group['history_binding']))
    require(state['identity_sha256'] == group['identity_sha256'] == history['identity_sha256']
            and state['identity'] == group['identity'] == history['identity']
            and state['records'] == history['records']
            and [p for p in state['records'] if p['parameter_key'] == point['parameter_key']] == [point],
            'Dispatch snapshot/history no longer preserves the exact reserved arm')
    return point


def cpu_fixtures(job, source_root, task, point):
    from decision.protected_kinetic_validation import load_index
    folder = Path(source_root)/job['synaptic_CPU_reference']['relative_directory']
    index, actual = load_index(folder, int(task[0]))
    require(sha(folder/'index.json') == job['CPU_portable_index_sha256']
            and sha(folder/'report.json') == job['synaptic_CPU_reference']['manifest_sha256']
            == index['original_report']['sha256'], 'New-point CPU fixture index/report changed')
    baseline, candidate = domain.anchor(task).to_dict(), point['parameters']
    orders = [case['parameters'] for case in actual['cases'].values()]
    require([baseline, candidate] in orders and [candidate, baseline] in orders,
            'Every newly proposed circuit requires both actual CPU slot orders with its protected anchor')
    cfg = WangConfig(**actual['config'])
    require((cfg.n_e, cfg.n_i, cfg.batch_size, cfg.dt_ms) == (1600, 400, 2, .1),
            'The parity fixture must retain full2000-neuron isolated circuits')
    report = read(folder/'report.json')
    require(report.get('passed') is True, 'The new-point deterministic CPU physical fixture failed')
    return dict(index=bind(folder/'index.json'), report=bind(folder/'report.json'),
                exact_point_and_anchor_both_slot_orders=True, cases=len(actual['cases']))


def review(preparation, output):
    cpu, wall = time.process_time(), time.monotonic()
    preparation, output = Path(preparation).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent offline preparation proof')
    prep = read(preparation)
    require(prep['schema'] == 'goal37_recurrence_offline_preparation_v1'
            and prep['status'] == 'prepared_not_submitted', 'A new immutable native preparation is required')
    require(output == Path(prep['independent_preflight_path']).resolve(),
            'Use the independently predeclared proof path; do not change the preparation to bind its own hash')
    jobs_path = checked(prep['jobs_manifest']); manifest = read(jobs_path)
    requests = read(checked(prep['requests'])); reg = read(checked(prep['registration']))
    require(reg['schema'] == 'goal37_recurrence_interaction_registration_v1'
            and requests['schema'] == 'goal37_recurrence_native_candidates_v1'
            and requests['registration'] == requests['analysis_registration'] == prep['registration'],
            'Prospective request and scientific registration bindings differ')
    for name, digest in reg['source_sha256'].items():
        require(sha(ROOT/name) == digest, 'Registered source changed: '+name)
    for spec in reg.get('source_bindings', []):
        checked(spec)
    checked(reg['goal']); checked(prep['collector'])
    protocol = read(checked(reg['protocol']))
    state_path = checked(prep['state']); state = read(state_path)
    jobs = manifest['jobs']; names = {j['job'] for j in jobs}
    require(1 <= len(jobs) <= 6 and len(names) == len(jobs) == len({j['account'] for j in jobs})
            and names == set(state['jobs']) and manifest['run_id'] == state['run_id']
            and manifest['stage'] == 'research_goal37_recurrence_interaction'
            and all(v['version_number'] is None and v['status'] == 'PREPARED_NOT_SUBMITTED' for v in state['jobs'].values()),
            'Only unique prepared, unsubmitted exact-v1 private account jobs can pass this gate')
    derivation = verify_sources(ROOT)
    design = read(checked(manifest['native_measurement_design']))
    require(design['schema'] == 'goal37_recurrence_native_design_v1' and design['run_id'] == manifest['run_id']
            and design['bindings']['objective_registration'] == prep['registration']
            and design['bindings']['requests'] == prep['requests'] and set(design['jobs']) == names,
            'Native scientific design/request ownership changed')
    all_points = {(task, p['evaluation_key']) for task, group in requests['tasks'].items() for p in group['candidates']}
    seen = set(); bundles = {}; proofs = []; expected_runtime = None
    for job in jobs:
        task = job['tasks'][0]; k = int(task[0]); saved = state['jobs'][job['job']]
        require(task in ACCOUNTS and ACCOUNTS[task].get(job['account']) == job['profile']
                and saved['ref'] == job['kernel_slug'] and saved['account'] == job['account']
                and saved['profile'] == job['profile'] and job['run_id'] == manifest['run_id'],
                'The task/account/profile or exact notebook reference changed')
        point = point_request(requests['tasks'][task], job['recurrence_interaction_design'], prep['registration'], task)
        pair = task, point['evaluation_key']; require(pair not in seen, 'Duplicate dispatch of one pending Ax request'); seen.add(pair)
        require(job['recurrence_interaction_design'] == design['jobs'][job['job']]
                and job['changed_parameters'] == list(domain.ORDER) and job['recurrent_fitting'] is True
                and job['connector_weights_changed'] is False and job['snn_training'] is False
                and job['human_data_uploaded'] is False and job['raw_human_records_included'] is False
                and job['expected_version_number'] == 1 and job['required_GPU_workers'] == 2,
                'Only the registered three intrinsic dimensions may differ')
        metadata, _, _ = prepare_job(job)
        notebook_path = Path(job['directory'])/metadata['code_file']; verify_notebook_job(notebook_path, job)
        runtime = pinned_runtime(job)
        require(runtime['required_nvcc_version'] == '12.8.93'
                and metadata['docker_image'] == runtime['requested_docker_image']
                and metadata['docker_image_pinning_type'] == 'original' and metadata['is_private'] is True
                and metadata['enable_gpu'] is True and metadata['machine_shape'] == 'NvidiaTeslaT4',
                'Private original pinned CUDA12.8.93/T4 submission metadata required')
        if expected_runtime is None:
            expected_runtime = runtime
        require(runtime == expected_runtime, 'All measurements require the same pinned CUDA environment')
        source = job['bundle_input']
        require(source['is_private'] is True and source['version'] == 1
                and source['ref'].split('/')[0] == job['account'] and source['sha256'] == job['bundle_sha256']
                and job['expected_input_versions'] == {source['ref'].split('/')[1]: dict(owner=job['account'], version=1)}
                and prep['source_bundles'][task] == bind(job['bundle_path']), 'Private owner-local immutable source version required')
        cap_path = Path(job['evidence_origin_manifest']).resolve(); source_root = cap_path.parent.parent
        require(sha(cap_path) == job['evidence_origin_manifest_sha256'] == job['evidence_capsule']['manifest_sha256'],
                'Frozen evidence origin changed')
        if task not in bundles:
            bundles[task] = source_bundle(checked(prep['source_bundles'][task]), source_root, reg)
        require(job['source_manifest_sha256'] == bundles[task]['source_manifest']['sha256'],
                'Job/source inventory identity changed')
        capsule = load_capsule(cap_path.parent, sha(cap_path), task, job['expected_checkpoint_sha256'][task])
        plan = make_plan(capsule, task, job['recurrence_interaction_design'])
        require(plan == job['native_plan'] and plan['neural_seed'] == job['native_seed'] == 2026110201,
                'Independently rebuilt native point/clock/seed plan differs')
        cfg = WangConfig(k, batch_size=20, seed=job['native_seed'], stim_on_ms=50, stim_off_ms=1050)
        streams = expected_streams(capsule); images = set(); sources = Counter(); maximum = 0.; anchors = []
        for batch in plan['batches']:
            actual = batch_input(capsule, batch, cfg); manual = manual_program(capsule, batch, cfg)
            require(np.array_equal(actual[0], manual[0]) and actual[1] == manual[1] and actual[2] == manual[2]
                    and actual[3].to_dict() == manual[3].to_dict() and np.array_equal(actual[4], manual[4]),
                    'Scalar evidence/Hz/slot/clock reconstruction differs from the native worker input')
            maximum = max(maximum, float(manual[4].max()))
            if batch['phase'] == DATA_PHASE:
                for slot, item in enumerate(batch['items']):
                    if item is None:
                        continue
                    require(item['index'] not in images and (slot, item['repeat']) == streams[item['index']]
                            and item['expected_slot'] == slot and 'control' not in item,
                            'Full image order/reference repeat0 physical stream changed')
                    images.add(item['index']); sources[item['source_id']] += 1
            if batch['index'] in (2, 3):
                spec = job['baseline_anchor' if batch['index'] == 2 else 'parent_anchor']
                archive = (source_root/spec['relative_path']).resolve()
                require(archive.is_relative_to(source_root) and sha(archive) == spec['sha256'],
                        'Archived actual old/selected-parent anchor changed')
                with np.load(archive, allow_pickle=False) as saved_arrays:
                    require(np.array_equal(saved_arrays['input_evidence'], manual[0])
                            and float(saved_arrays['gain_hz']) == manual[1],
                            'Old or selected-parent actual input replay is not byte-exact')
                anchors.append(dict(batch=batch['index'], archive=bind(archive), byte_exact_input_and_gain=True))
        require(images == set(range(180*k)) and len(sources) == 36*k and set(sources.values()) == {5},
                'Every original source must retain exactly five noisy image inputs')
        fold = next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold'] == 0)
        own_images = sum(n for s, n in sources.items() if s in set(fold['train_ids']))
        require(own_images == domain.TRAIN_IMAGES[task] and fold['train_signature'] == domain.SUPPORT[task],
                'Complete original source0 ownTRAIN coverage changed')
        cpu_proof = cpu_fixtures(job, source_root, task, point)
        proofs.append(dict(job=job['job'], task=task, parameter_key=point['parameter_key'],
            evaluation_key=point['evaluation_key'], candidate_id=plan['candidates'][0]['id'],
            full_input_programs=len(images), ownTRAIN_input_programs=own_images, maximum_Hz=maximum,
            input_schedule_byte_exact=True, original_seed_slots_preserved=True, actual_anchors=anchors,
            new_point_CPU_parity=cpu_proof))
    require(seen == all_points and set(bundles) == {task for task, _ in seen},
            'Each reserved request needs exactly one private account-local job')
    require(sum(x['full_input_programs'] for x in proofs) == prep['new_native_paths'],
            'Prepared full native input count changed')
    result = dict(schema='goal37_recurrence_secondary_offline_input_review_v1', status='verified_not_submitted',
        preparation=bind(preparation), jobs_manifest=prep['jobs_manifest'], requests=prep['requests'],
        registration=prep['registration'], prepared_state=prep['state'], source_bundles=prep['source_bundles'],
        design=manifest['native_measurement_design'], source_derivation=derivation, bundle_checks=bundles,
        checks=proofs, full_input_programs=sum(p['full_input_programs'] for p in proofs),
        all_not_submitted=True, raw_human_outcomes_read=False, held_human_outcomes_read=False,
        new_simulations=0, new_fits=0, remote_calls=0, source=bind(__file__),
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall)
    output.parent.mkdir(parents=True, exist_ok=True); write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.preparation.resolve().parent/'secondary_offline_input_review_01.json'
    result = review(args.preparation, output)
    print(json.dumps(dict(status=result['status'], review=bind(output), input_programs=result['full_input_programs'])))
