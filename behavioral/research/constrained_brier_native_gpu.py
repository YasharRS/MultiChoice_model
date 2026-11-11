"""Run the fixed K4 connector pilot with exact protected native pairing."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.pilot.gpu import validate_plan
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.case_parallel_gpu import physical_device, save_batch, validate_counts, worker_environment
from behavioral.research.connector_gpu import batch_input as original_batch_input
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal, wait_file
from bridge.constrained_brier_capsule import CASE, GAIN, REFERENCE_CASE, TASK, WINDOW_MS, ConstrainedBrierEvidence
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.runner import progress
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from decision.readout import causal_rates
from decision.synaptic_precision import SynapticCircuit


BACKEND = 'two_gpu_goal37_k4_constrained_connector_v1'
CIRCUIT_VARIANT = 'fixed_protected_default_k4_constrained_connector_v1'
DATA = 'goal37_constrained_connector_ownTRAIN_K4_R0'
ANCHOR = 'protected_exact_anchor'
MASKED = 'protected_masked_anchor'
TECHNICAL = ('background_control', 'rotating_control', ANCHOR, MASKED)
SEED = 2026110201
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435'
RAW_SHA = '5b6b12a77e1e134d1c57635525a435d5152c38b57cb2ef95ff8f6f921022de92'
READOUT_SHA = 'f68146f0db08ecbd7d6054cb0fed86fb9893d657c02af69c06a477a2aef70aae'
REFERENCE_MAPPING = '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'
CHECKPOINT = '295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b'
REFERENCE_REF = 'yasharrshahir/wang-r10-4c-s0-20261101t213001z'
REFERENCE_REFS = {REFERENCE_REF, 'aahm18766/wang-r10-4c-s1-20261101t213001z',
                  'ibrainbytes/wang-r10-4c-s2-20261101t213001z'}
READOUT = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=0.)
NOISES = {.68, .74, .8, .86, .92}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def physical_parameters():
    # The pinned backend exposes more parameters. Each stays at the old default.
    parameters = SynapticCircuit()
    expanded = parameters.to_dict()
    old = ExtendedCircuit().to_dict()
    require({key: expanded[key] for key in old} == old
            and parameters.nmda_conductance_scale == parameters.sensory_event_scale == 1.
            and (parameters.inhibitory_tau_ms, parameters.ampa_decay_ms, parameters.gaba_decay_ms) == (10., 2., 5.),
            'The pinned implementation must use the original physical defaults')
    return parameters


def dispatch(plan):
    validate_plan(plan)
    batches = plan['batches']
    reference = batches[0]['setting']
    candidate, = plan['candidates']
    mapping = candidate['mapping_sha256']
    require(plan['task'] == TASK and plan['stage'] == DATA and plan['native_execution'] == BACKEND
            and plan['neural_seed'] == SEED and tuple(b['phase'] for b in batches[:4]) == TECHNICAL
            and all(b['setting'] == reference for b in batches[:4])
            and reference == dict(id='case-baseline', circuit=ExtendedCircuit().to_dict(), gain=GAIN,
                                  contrast=1., window_ms=1000., evidence_case=REFERENCE_CASE,
                                  mapping_sha256=REFERENCE_MAPPING)
            and candidate == dict(reference, id='k4-constrained-' + mapping[:12], evidence_case=CASE,
                                  mapping_sha256=mapping)
            and len(mapping) == 64 and mapping != REFERENCE_MAPPING,
            'Wrong fixed K4 circuit, input or pilot identity')
    require(all(item and item['control'] == 'background' for item in batches[0]['items'])
            and all(item and item['control'] in ('equal', 'preferred') for item in batches[1]['items']),
            'Original nominal controls are required')
    anchor = batches[2]['items']
    masked = batches[3]['items']
    require(anchor[0] is not None and any(item is not None for item in anchor[1::2])
            and masked == [item if slot % 2 == 0 else None for slot, item in enumerate(anchor)],
            'Exact predeclared retained-slot anchor required')
    seen, groups, sources = set(), set(), {}
    for batch in batches[4:]:
        group = (batch['protected_ref'], batch['protected_batch'])
        require(batch['phase'] == DATA and batch['setting'] == candidate and batch['protected_version'] == 1
                and group[0] in REFERENCE_REFS and type(group[1]) is int and group[1] >= 2 and group not in groups
                and any(item is not None for item in batch['items']), 'Foreign or duplicate protected physical group')
        groups.add(group)
        for slot, item in enumerate(batch['items']):
            if item is None:
                continue
            i = item['index']
            require(type(i) is int and 0 <= i < 720 and i not in seen and item['split'] == 'test_noisy'
                    and item['expected_slot'] == slot and item['repeat'] == 0 and item['role'] == DATA
                    and item['noise_level'] in NOISES and item['label'] in range(4),
                    'A physical image, slot or repeat differs')
            seen.add(i)
            sources.setdefault(item['source_id'], []).append((item['label'], item['noise_level']))
    coverage = plan['coverage']
    require(len(seen) == coverage['native_data_paths'] == 200 and len(groups) == 36
            and sorted(seen) == coverage['image_indices'] and coverage['native_repeats_per_image'] == 1
            and coverage['final_R10_confirmation'] is False
            and all(len(rows) == 5 and {n for _, n in rows} == NOISES and len({k for k, _ in rows}) == 1
                    for rows in sources.values())
            and Counter(rows[0][0] for rows in sources.values()) == Counter({k: 10 for k in range(4)}),
            'Preserve 200 unique stimuli and the 36 original physical groups')
    return dict(batches_by_gpu={str(g): list(range(g, len(batches), 2)) for g in (0, 1)},
                replay_batch_index=2, masked_replay_batch_index=3, replay_owner=0,
                native_plan_sha256=plan['plan_sha256'])


def bound(root, spec):
    path = (root / spec['relative_path']).resolve(strict=True)
    require(path.is_relative_to(root) and sha(path) == spec['sha256'], 'A protected archive member changed')
    return path


def load_archive(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def load_capsule(job, root):
    def directory(spec):
        path = (root / spec['relative_directory']).resolve(strict=True)
        require(path.is_dir() and path.is_relative_to(root), 'Invalid portable sensory directory')
        return path

    old, new = job['evidence_capsule'], job['constrained_evidence']
    reference = FrozenCaseEvidenceCapsule(directory(old), old['manifest_sha256'], TASK, CHECKPOINT)
    capsule = ConstrainedBrierEvidence(reference, directory(new), new['manifest_sha256'])
    require(capsule.manifest['mapping_sha256'] == job['native_plan']['candidates'][0]['mapping_sha256']
            and capsule.manifest['image_indices'] == job['native_plan']['coverage']['image_indices'],
            'Native support differs from the verified constrained evidence')
    return capsule


def preflight_job(job, root):
    plan = job['native_plan']
    allocation = dispatch(plan)
    require(job['tasks'] == [TASK] and job['n_choices'] == 4 and job['native_execution'] == BACKEND
            and job['circuit_variant'] == CIRCUIT_VARIANT and job['recurrent_fitting'] is False
            and job['expected_checkpoint_sha256'][TASK] == CHECKPOINT and job['decision_readout'] == READOUT
            and job['stimulus_envelope_ms'] == WINDOW_MS[1] and job['required_docker_image'] == IMAGE
            and job['required_nvcc_version'] == '12.8.93' and job.get('native_seed', SEED) == SEED,
            'Exact protected K4 native execution registration required')
    anchor = job['protected_anchor']
    raw, readout = anchor['raw'], anchor['readout']
    require(raw['sha256'] == RAW_SHA and readout['sha256'] == READOUT_SHA
            and (raw['ref'], raw['version'], raw['batch']) == (REFERENCE_REF, 1, 2)
            and anchor['retained_slots'] == [s for s, row in enumerate(plan['batches'][3]['items']) if row is not None],
            'Archive identity, fixture, or masked slot support changed')
    bound(root, raw)
    bound(root, readout)
    return allocation


def batch_input(capsule, batch, cfg):
    evidence, gain, valid, old, schedule = original_batch_input(capsule, batch, cfg)
    require(old.to_dict() == ExtendedCircuit().to_dict()
            and schedule.shape == (30000, 20, 4) and schedule.dtype == np.float64
            and np.isfinite(schedule).all() and np.all(schedule >= 0.)
            and float(schedule.max()) * .0001 <= 1.
            and not np.any(schedule[:500]) and not np.any(schedule[10500:])
            and not np.any(schedule[:, sorted(set(range(20)) - set(valid))]),
            'Original input clock, padded slots, or native Hz domain differs')
    return evidence, gain, valid, old, schedule


def verify_anchor(raw, chosen, job, root, slots=None):
    spec = job['protected_anchor']
    old = load_archive(bound(root, spec['raw']))
    old_readout = load_archive(bound(root, spec['readout']))
    rates = causal_rates(old['pool_counts'], dt_ms=.1, pool_size=240, window_ms=50)
    rebuilt = apply_policy(rates, old['time_ms'], READOUT, window_ms=1000.)
    keep = list(range(20)) if slots is None else slots
    omitted = sorted(set(range(20)) - set(keep))
    require(slots is None or (slots == spec['retained_slots'] and 0 in slots), 'Protected mask changed')
    require(set(rebuilt) == set(old_readout) == set(chosen), 'Protected selected-readout fields differ')

    def equal(a, b):
        return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)

    readout_checks = {key: equal(old_readout[key], rebuilt[key]) and
                      equal(old_readout[key][keep], chosen[key][keep]) for key in rebuilt}
    checks = native_equal(dict(old, pool_counts=old['pool_counts'][keep]),
                          dict(raw, pool_counts=raw['pool_counts'][keep]))
    require(checks['passed'] and all(readout_checks.values()) and float(raw['gain_hz']) == float(old['gain_hz'])
            and np.array_equal(old['input_evidence'][keep], raw['input_evidence'][keep])
            and not np.any(raw['input_evidence'][omitted]),
            'Protected archived counts, slot-0 rasters, selected readout or input did not replay exactly')
    return dict(status='verified', source_ref=REFERENCE_REF, source_version=1, source_batch=2,
                anchor_sha256=RAW_SHA, anchor_selected_readout_sha256=READOUT_SHA, checks=checks,
                selected_readout_checks=readout_checks, retained_slots=keep, masked_slots=omitted,
                raster_slot=0, technical_anchor_not_a_scored_new_trial=True)


def merge_worker_results(plan, workers, complete=False):
    allocation = dispatch(plan)['batches_by_gpu']
    require(len(workers) == 2, 'Both physical worker records are required')
    rows = {}
    for gpu, worker in enumerate(workers):
        require(worker['gpu'] == gpu and worker['assigned_batches'] == allocation[str(gpu)], 'GPU ownership changed')
        for row in worker['batches']:
            i = row['index']
            require(i not in rows and i in allocation[str(gpu)], 'A canonical batch ran twice or on the wrong GPU')
            batch = plan['batches'][i]
            require(row['phase'] == batch['phase'] and row['candidate'] == batch['setting']['id']
                    and row['n'] == sum(item is not None for item in batch['items']),
                    'Canonical coverage changed')
            rows[i] = dict(row, gpu=gpu)
    if complete:
        flags = {worker['scientific_nominal_ineligible'] for worker in workers}
        expected = len(TECHNICAL) if flags == {True} else len(plan['batches'])
        require(len(flags) == 1 and set(rows) == set(range(expected))
                and all(worker['status'] == 'complete' for worker in workers),
                'Both workers must finish the complete eligible canonical plan')
    return [rows[i] for i in sorted(rows)]


def device_gate(gpu, payload, folder, temp, deadline):
    root = Path(payload['root'])
    output = root / 'gpu_validation' if gpu == 0 else folder / 'gpu_validation'
    with (folder / 'gate.log').open('w') as stream:
        try:
            subprocess.run(
                [sys.executable, '-u', '-m', 'decision.protected_kinetic_validation', '--output',
                 str(temp / 'gate'), '--reference', payload['validation_dir'], '--k', '4'],
                stdout=stream, stderr=subprocess.STDOUT, check=True,
                timeout=max(1, min(1200, deadline - time.monotonic())))
        finally:
            if (temp / 'gate').exists():
                shutil.copytree(temp / 'gate', output, ignore=shutil.ignore_patterns('cuda_build'))
    require(read(output / 'report.json')['passed'], 'Pinned CPU/CUDA fixture failed on the physical GPU')
    return dict(gate_path=output.relative_to(root).as_posix(), gate_sha256=sha(output / 'report.json'))


def child(payload):
    from decision.cuda_toolchain import build_with_verified_standard, configure_brian2cuda
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport
    from decision.synaptic_precision import build_synaptic_network
    import brian2 as br

    gpu, root, code = payload['gpu'], Path(payload['root']), Path(payload['code'])
    folder = root / 'parallel_workers' / f'gpu{gpu}'
    folder.mkdir(parents=True, exist_ok=False)
    deadline, job = payload['work_deadline'], payload['job']
    plan = job['native_plan']
    allocation = dispatch(plan)
    cfg = WangConfig(**payload['config'])
    temp = Path(os.environ['WANG_BUILD_ROOT'])
    result = dict(status='starting', gpu=gpu, assigned_batches=allocation['batches_by_gpu'][str(gpu)],
                  batches=[], config=cfg.to_dict())
    try:
        temp.mkdir(parents=True, exist_ok=False)
        capsule = load_capsule(job, code)
        physical = physical_parameters()
        pci = physical_device(folder)
        result.update(physical_pci=pci, **device_gate(gpu, payload, folder, temp, deadline))
        compiler = configure_brian2cuda(br)
        build = temp / 'native'
        model = build_synaptic_network(
            cfg, parameters=physical, backend='cuda_standalone',
            stimulus_rates_hz=RateSchedule(np.zeros((30000, 20, 4))), build_directory=build)
        model.run()
        compile_check = build_with_verified_standard(br.device, build, run=False)
        write(folder / 'compiled.json', dict(physical_pci=pci, config=cfg.to_dict(), compiler_setup=compiler,
                                            compile_check=compile_check, physical_parameters=physical.to_dict()))
        peers = [root / 'parallel_workers' / f'gpu{device}' for device in (0, 1)]
        for peer in peers:
            wait_file(peer / 'compiled.json', deadline)

        def evaluate(i, destination):
            if deadline - time.monotonic() < 60:
                raise TimeoutError('Insufficient time for a complete native batch')
            started = time.monotonic()
            batch = plan['batches'][i]
            e, gain, valid, old, schedule = batch_input(capsule, batch, cfg)
            receipt_name = destination.relative_to(root).as_posix().replace('/', '__') + '.json'
            receipt = root / 'argument_receipts' / receipt_name
            native_start = time.monotonic()
            run_verified_argument_transport(
                br.device, model.run_args(RateSchedule(schedule), physical), receipt_path=receipt,
                results_directory='current_results', with_output=False)
            native_end = time.monotonic()
            raw = model.collect()
            meta = save_batch(destination, batch, raw, e, gain, valid, old, capsule, cfg, job)
            meta.update(constrained_evidence_sha256=job['constrained_evidence']['manifest_sha256'],
                        executed_physical_parameters=physical.to_dict(),
                        runtime_argument_receipt=dict(relative_path=receipt.relative_to(root).as_posix(),
                                                      sha256=sha(receipt)))
            if i in (2, 3):
                proof = destination / 'protected_anchor_verification.json'
                write(proof, verify_anchor(load_archive(destination / 'activity.npz'),
                                           load_archive(destination / 'selected_readout.npz'),
                                           job, code, valid if i == 3 else None))
                meta['artifacts'][proof.name] = dict(bytes=proof.stat().st_size, sha256=sha(proof))
            write(destination / 'batch.json', meta)
            static = (build / 'static_arrays').resolve()
            for name in br.device.run_args_arrays:
                path = (static / name).resolve()
                if path.parent == static and path.name.startswith('init_') and path.is_file():
                    path.unlink()
            return dict(index=i, candidate=batch['setting']['id'], phase=batch['phase'], n=len(valid),
                        wall_seconds=time.monotonic() - started, native_start=native_start,
                        native_end=native_end, native_seconds=native_end - native_start)

        if gpu == 0:
            write(folder / 'replay_serial.json', evaluate(2, folder / 'replay_serial'))
        wait_file(root / 'parallel_replay_start.json', deadline)
        parallel = evaluate(2, folder / 'replay_parallel')
        write(folder / 'replay_parallel.json', parallel)
        wait_file(root / 'parallel_replay_approved.json', deadline)
        masked = evaluate(3, folder / 'replay_masked')
        write(folder / 'replay_masked.json', masked)
        for peer in peers:
            wait_file(peer / 'replay_masked.json', deadline)
            require(read(peer / 'replay_masked/protected_anchor_verification.json')['status'] == 'verified',
                    'Both devices must reproduce protected retained physical paths')

        nominal_path = root / 'batches' / f'batch_{gpu:04d}'
        nominal = evaluate(gpu, nominal_path)
        chosen = load_archive(nominal_path / 'selected_readout.npz')
        gate = (dict(background_crossings=int(np.count_nonzero(~chosen['timeout']))) if gpu == 0
                else dict(preferred=preferred_response(plan['batches'][gpu]['items'], chosen['choice'], 4)))
        write(folder / 'nominal_gate.json', gate)
        for peer in peers:
            wait_file(peer / 'nominal_gate.json', deadline)
        background, preferred = [read(peer / 'nominal_gate.json') for peer in peers]
        ineligible = background['background_crossings'] > 1 or not preferred['preferred']['eligible']
        result.update(scientific_nominal_ineligible=ineligible, nominal_controls=dict(background, **preferred))
        canonical = 2 + gpu
        replay_folder = folder / ('replay_parallel' if gpu == 0 else 'replay_masked')
        shutil.copytree(replay_folder, root / 'batches' / f'batch_{canonical:04d}')
        result['batches'].extend((nominal, dict(parallel if gpu == 0 else masked, replay_reused=True)))
        write(folder / 'result.json', result)
        times = [nominal['wall_seconds']]
        if not ineligible:
            for i in result['assigned_batches']:
                if i < len(TECHNICAL):
                    continue
                if deadline - time.monotonic() < max(times) * 1.2:
                    raise TimeoutError('No remaining time for another complete native batch')
                row = evaluate(i, root / 'batches' / f'batch_{i:04d}')
                result['batches'].append(row)
                times.append(row['wall_seconds'])
                write(folder / 'result.json', result)
        result['status'] = 'complete'
    except Exception as error:
        result.update(status='partial' if isinstance(error, TimeoutError) else 'failed',
                      error=type(error).__name__ + ': ' + str(error))
        (folder / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    finally:
        write(folder / 'result.json', result)
    return result


def coordinate_replay(root, peers, allocation, deadline):
    if not all((peer / 'compiled.json').exists() for peer in peers):
        return
    devices = [read(peer / 'compiled.json')['physical_pci'] for peer in peers]
    require(len(set(devices)) == 2, 'The two CUDA children selected the same physical device')
    start = root / 'parallel_replay_start.json'
    approval = root / 'parallel_replay_approved.json'
    if (peers[0] / 'replay_serial.json').exists() and not start.exists():
        write(start, dict(actual_input_batch=2, physical_devices=devices))
    if approval.exists() or not all((peer / 'replay_parallel.json').exists() for peer in peers):
        return
    reference = load_archive(peers[0] / 'replay_serial/activity.npz')
    proofs, intervals = {}, []
    for gpu, peer in enumerate(peers):
        candidate = load_archive(peer / 'replay_parallel/activity.npz')
        validate_counts(candidate, 4)
        require(np.array_equal(reference['input_evidence'], candidate['input_evidence'])
                and np.array_equal(reference['gain_hz'], candidate['gain_hz']), 'Replay schedules differ')
        proofs[str(gpu)] = native_equal(reference, candidate)
        intervals.append(read(peer / 'replay_parallel.json'))
    require(all(proof['passed'] for proof in proofs.values()), 'Concurrent physical CUDA trajectories changed')
    require(max(row['native_start'] for row in intervals) < min(row['native_end'] for row in intervals),
            'Physical devices did not actually overlap')
    remaining = max(len(indices) + 1 for indices in allocation['batches_by_gpu'].values())
    forecast = remaining * max(row['wall_seconds'] for row in intervals) * 1.15
    if forecast > deadline - time.monotonic():
        raise TimeoutError('Measured replay forecast exceeds the remaining native work window')
    write(approval, dict(status='verified', checks=proofs, actual_input_batch=2, physical_devices=devices,
                         replay_paths_not_counted_as_extra_repetitions=True, forecast_remaining_seconds=forecast))


def run_stage(job, inputs, output, deadline, validation_dir):
    from decision.runner import _stop, gpu_preflight

    code = Path(__file__).resolve().parents[2]
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(root)
    plan = job['native_plan']
    cfg = WangConfig(4, batch_size=20, seed=SEED, stim_on_ms=50., stim_off_ms=1050.)
    started, work_deadline = time.monotonic(), deadline - 300
    workers, streams = [], []
    result = dict(schema='human_pilot_native_result_v1', status='starting', stage=DATA, batches=[],
                  planned_batches=len(plan['batches']), native_plan_sha256=plan['plan_sha256'],
                  evidence_capsule_sha256=job['evidence_capsule']['manifest_sha256'],
                  constrained_evidence_sha256=job['constrained_evidence']['manifest_sha256'],
                  human_rows_used=False, full_neurons_per_replica=2000, snn_training=False)
    report = dict(schema='goal37_K4_constrained_connector_gpu_report_v1', status='starting', job=job,
                  config=cfg.to_dict(), native_execution=BACKEND, circuit_variant=CIRCUIT_VARIANT,
                  physical_parameters=physical_parameters().to_dict(), snn_training=False, recurrent_fitting=False,
                  human_fitting=False, human_data_uploaded=False, human_TRAIN_connector=True, cpu_fallback=False)
    try:
        allocation = preflight_job(job, code)
        validation_dir = Path(validation_dir).resolve(strict=True)
        require(validation_dir == code / 'validation_evidence/protected_kinetics', 'Pinned protected CPU fixture required')
        write(root / 'native_plan.json', plan)
        write(root / 'parallel_dispatch.json', allocation)
        write(root / 'result.json', result)
        capsule = load_capsule(job, code)
        for batch in plan['batches']:
            batch_input(capsule, batch, cfg)
        report['gpu_preflight'] = gpu_preflight()
        require(len(report['gpu_preflight']['gpu'].strip().splitlines()) >= 2, 'Two real CUDA devices required')
        peers = [root / 'parallel_workers' / f'gpu{gpu}' for gpu in (0, 1)]
        for gpu in (0, 1):
            payload = root / f'parallel_payload{gpu}.json'
            write(payload, dict(job=job, config=asdict(cfg), gpu=gpu, root=str(root), code=str(code),
                                validation_dir=str(validation_dir), work_deadline=work_deadline))
            stream = (root / f'parallel_gpu{gpu}.log').open('w', encoding='utf-8')
            streams.append(stream)
            environment = worker_environment(gpu, Path('/kaggle/temp') / (job['job'] + '-' + str(os.getpid())) / f'gpu{gpu}')
            environment['PYTHONPATH'] = str(code)
            workers.append(subprocess.Popen([sys.executable, '-u', '-m', __name__, '--payload', str(payload)],
                                            env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=True))

        last = 0.
        while any(worker.poll() is None for worker in workers):
            now = time.monotonic()
            if now >= work_deadline:
                raise TimeoutError('Native work window ended; reserving time to save published artifacts')
            if any(worker.poll() not in (None, 0) for worker in workers):
                raise RuntimeError('A physical CUDA worker failed; preserve its logs and published work')
            coordinate_replay(root, peers, allocation, work_deadline)
            records = [read(peer / 'result.json') if (peer / 'result.json').exists() else
                       dict(gpu=gpu, assigned_batches=allocation['batches_by_gpu'][str(gpu)], batches=[])
                       for gpu, peer in enumerate(peers)]
            done = merge_worker_results(plan, records)
            if done != result['batches']:
                result['batches'] = done
                write(root / 'result.json', result)
            if now - last >= 10:
                phase = 'parallel_gpu_validation_and_compile'
                if (root / 'parallel_replay_approved.json').exists():
                    phase = DATA if all((p / 'nominal_gate.json').exists() for p in peers) else 'protected_native_replay'
                progress(root, phase, condition='K4 fixed connector paired R0 on two physical devices',
                         batches_done=len(done), batches_total=len(plan['batches']),
                         remaining_work_seconds=max(0, work_deadline - now))
                last = now
            time.sleep(.25)
        if any(worker.returncode for worker in workers):
            raise RuntimeError('A physical CUDA worker exited unsuccessfully')
        records = [read(peer / 'result.json') for peer in peers]
        done = merge_worker_results(plan, records, complete=True)
        ineligible = records[0]['scientific_nominal_ineligible']
        paths = sum(row['n'] for row in done if row['phase'] == DATA)
        require(paths == (0 if ineligible else 200), 'Complete exact paired support required')
        result.update(status='complete', batches=done, trial_count=sum(row['n'] for row in done),
                      scientific_nominal_ineligible=ineligible, actual_native_image_paths=paths)
        write(root / 'parallel_execution.json', dict(
            schema=BACKEND, status='complete', dispatch=allocation, workers=records,
            replay_proof_sha256=sha(root / 'parallel_replay_approved.json'),
            masked_replay_proof_sha256={str(i): sha(peer / 'replay_masked/protected_anchor_verification.json')
                                       for i, peer in enumerate(peers)},
            actual_extra_replay_paths_used_as_data=0))
        report.update(status='complete', worker_exit_code=0,
                      scientific_status='native_control_infeasible' if ineligible else 'native_paths_complete',
                      gpu_validation=read(root / 'gpu_validation/report.json'))
    except Exception as error:
        status = 'partial' if isinstance(error, TimeoutError) else 'failed'
        report.update(status=status, error=type(error).__name__ + ': ' + str(error))
        result.update(status=status, error=report['error'])
        (root / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    finally:
        for worker in workers:
            if worker.poll() is None:
                _stop(worker)
        for stream in streams:
            stream.close()
        write(root / 'result.json', result)
        report.update(result=result, wall_seconds=time.monotonic() - started,
                      artifacts={path.relative_to(root).as_posix(): dict(bytes=path.stat().st_size, sha256=sha(path))
                                 for path in root.rglob('*') if path.is_file() and path != root / 'report.json'})
        write(root / 'report.json', report)
    return report


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--payload', type=Path, required=True)
    args = parser.parse_args()
    value = child(read(args.payload))
    raise SystemExit(0 if value['status'] == 'complete' else 2)
