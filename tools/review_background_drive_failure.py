"""Preserve and diagnose a failed native run without fitting or retrying it.

All published payloads, both devices' CPU/CUDA fixtures, native replays and
available controls are checked. Partial paths never become a complete bank.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha, write
from behavioral.research.background_drive_validation import check_background_arrays
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal
from decision.readout import causal_rates
from decision.runner import _array_payload
from decision.validation import compare_snapshots

RUNTIME = 'behavioral/research/background_drive_gpu.py'
OLD = '        check=native_equal(old,raw)\n'
NEW = '        from decision.runner import _array_payload\n        check=native_equal(old,_array_payload(raw))\n'


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def arrays(path):
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key] for key in value.files}


def nested(flat):
    """Reconstruct the native collect container from its exact saved arrays."""
    value = {n: v for n, v in flat.items() if not n.startswith(('raster_', 'input_', 'gain_'))}
    for prefix in ('raster', 'raster_i'):
        value[prefix] = {n: flat[prefix + '_' + n]
                         for n in ('indices', 'times_ms', 'trial_ids', 'pool_ids')}
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def review(jobs_path, state_path, output):
    jobs_path, state_path, output = map(lambda p: Path(p).resolve(), (jobs_path, state_path, output))
    require(not output.exists(), 'Keep every failure review separately')
    jobs, state = read(jobs_path), read(state_path)
    require(len(jobs['jobs']) == 2, 'Exact two-job block required')
    run = state_path.parent
    controller = read(run / 'parameter_controller.json')
    require(controller['status'] == 'stopped_with_issue'
            and not controller['parameter_selection_started']
            and not controller['held_evaluation_started'], 'No local fit may be hidden by this review')
    records = []
    output.mkdir(parents=True)
    write(output / 'terminal_deployment.json', state)
    for job in jobs['jobs']:
        saved = state['jobs'][job['job']]
        require(saved['ref'] == job['kernel_slug'] and saved['version_number'] == 1
                and saved['status'] == 'ERROR', 'Both exact versions must be terminal ERROR')
        inv_path = run / 'artifact_inventory' / (job['job'] + '.json')
        inventory = read(inv_path)
        require(inventory['backup_complete'] and inventory['session_status'] == 'ERROR'
                and inventory['ref'] == saved['ref'] and inventory['version_number'] == 1,
                'Complete exact-version preservation required')
        files = {f['name']: f for f in inventory['files'] if f.get('currently_published')}
        require(len(files) == inventory['currently_published_files'], 'Published inventory differs')
        for name, file in files.items():
            require(file['backup_status'] in ('verified', 'downloaded')
                    and sha(file['local_path']) == file['sha256'], 'Payload bytes differ: ' + name)
        weights = inventory['input_weights']
        require(weights['backup_complete'], 'Frozen checkpoint backup incomplete')
        for file in weights['files']:
            require(file['backup_status'] == 'verified' and sha(file['local_path']) == file['sha256'],
                    'Frozen checkpoint bytes differ')
        path = lambda name: Path(files[name]['local_path'])
        load = lambda name: read(path(name))
        load_arrays = lambda name: arrays(path(name))
        code = 'wang_code/' + job['bundle_sha256'][:16] + '/'
        require(sha(job['bundle_path']) == job['bundle_sha256'], 'Submitted ZIP changed')
        with zipfile.ZipFile(job['bundle_path']) as archive:
            source = json.loads(archive.read('source_manifest.json'))
            for name, digest in source['files'].items():
                require(sha(path(code + name)) == digest, 'Published source differs: ' + name)
            original = archive.read(RUNTIME).decode('utf-8')
            require(original.count(OLD) == 1, 'Failure is not the registered container mismatch')
            require((ROOT / RUNTIME).read_text(encoding='utf-8') == original.replace(OLD, NEW),
                    'Repair must change only serialization before the effect comparator')
            cpu = json.loads(archive.read('validation_evidence/tunable/report.json'))
        for name, digest in source['retained_neuronal_sha256'].items():
            require(source['files'][name] == digest and sha(path(code + name)) == digest,
                    'Neuron equations/fixtures changed: ' + name)
            if name.startswith('decision/'):
                require(sha(ROOT / name) == digest, 'Current neuronal interpretation changed: ' + name)
        for name, digest in source['retained_evidence_sha256'].items():
            require(sha(path(code + name)) == digest, 'Frozen vision/connector inputs changed')
        k = int(job['tasks'][0][0]); plan = job['native_plan']; proofs = {}
        for gpu in (0, 1):
            prefix = 'human_outputs/gpu_validation/' if gpu == 0 else 'human_outputs/parallel_workers/gpu1/gpu_validation/'
            gate = load(prefix + 'report.json')
            require(gate['passed'] and gate['source_hashes'] == cpu['source_hashes']
                    and gate['batch_size'] == 2 and gate['full_neurons_per_replica'] == 2000,
                    'Original full-neuron device fixture differs')
            checks = {}
            for name in ('default', 'mixed_ab', 'mixed_ba', 'excitation_only', 'membrane_only'):
                spec = cpu['cases'][str(k)]['files'][name + '.npz']
                fixture = path(code + 'validation_evidence/tunable/' + spec['path'])
                require(sha(fixture) == spec['sha256'], 'CPU fixture changed')
                checks[name] = compare_snapshots(arrays(fixture), load_arrays(prefix + name + '.npz'))
                require(checks[name]['passed'] and gate['cases'][name]['passed'], 'Actual CPU/CUDA parity failed')
            proofs[str(gpu)] = checks
        reference = load_arrays(code + job['baseline_anchor']['relative_path'])
        serial = load_arrays('human_outputs/parallel_workers/gpu0/replay_serial/activity.npz')
        require(native_equal(reference, serial)['passed']
                and np.array_equal(reference['input_evidence'], serial['input_evidence'])
                and np.array_equal(reference['gain_hz'], serial['gain_hz']), 'Old native reference replay differs')
        replay = {}
        for gpu in (0, 1):
            parallel = load_arrays(f'human_outputs/parallel_workers/gpu{gpu}/replay_parallel/activity.npz')
            replay[str(gpu)] = native_equal(serial, parallel)
            require(replay[str(gpu)]['passed'] and np.array_equal(serial['input_evidence'], parallel['input_evidence']),
                    'Concurrent-device replay changed the native response')
        controls = []; completed_images = 0
        for batch in plan['batches']:
            prefix = f"human_outputs/batches/batch_{batch['index']:04d}/"
            if prefix + 'activity.npz' not in files or prefix + 'background_arguments.npz' not in files:
                continue
            raw = load_arrays(prefix + 'activity.npz')
            require(raw['pool_counts'].shape == (20, k, 30000)
                    and np.allclose(raw['time_ms'], np.arange(30000)*.1, rtol=0, atol=1e-8), 'Native geometry differs')
            check_background_arrays(load_arrays(prefix + 'background_arguments.npz'), k,
                                    batch['setting']['background_drive']['scale'])
            if batch['phase'] in ('background_control', 'rotating_control'):
                rates = causal_rates(raw['pool_counts'])
                current = apply_policy(rates, raw['time_ms'], job['decision_readout'], window_ms=batch['setting']['window_ms'])
                stored = load_arrays(prefix + 'selected_readout.npz')
                require(all(np.allclose(v, stored[n], equal_nan=True) for n, v in current.items()), 'Saved control readout differs')
                record = dict(batch=batch['index'], phase=batch['phase'], candidate=batch['setting']['id'])
                if batch['phase'] == 'background_control':
                    record.update(crossings=int(np.count_nonzero(~current['timeout'])), n=20,
                                  eligible=bool(np.count_nonzero(~current['timeout']) <= 1))
                else:
                    record.update(preferred_response(batch['items'], current['choice'], k))
                controls.append(record)
            if batch['phase'] == 'background_drive_noisy_R1' and prefix + 'batch.json' in files:
                meta = load(prefix + 'batch.json')
                require(all(sha(path(prefix + name)) == spec['sha256'] for name, spec in meta['artifacts'].items()),
                        'Partial image artifact binding differs')
                completed_images += sum(item is not None for item in batch['items'])
        effect_batch = next(b for b in plan['batches'] if b['phase'] == 'parameter_effect_anchor')
        effect = load_arrays(f"human_outputs/batches/batch_{effect_batch['index']:04d}/activity.npz")
        require(np.array_equal(reference['input_evidence'], effect['input_evidence'])
                and np.array_equal(reference['gain_hz'], effect['gain_hz']), 'Effect anchor changed sensory input')
        actual = nested(effect)
        try:
            native_equal(reference, actual)
        except KeyError as exc:
            require(exc.args == ('raster_indices',), 'Unexpected native-container failure')
        else:
            raise ValueError('Original native-container failure not reproduced')
        fixed = native_equal(reference, _array_payload(actual))
        independently_saved = native_equal(reference, effect)
        require(fixed == independently_saved and not fixed['checks']['pool_counts'] and fixed['checks']['time_ms'],
                'Repair no longer measures the saved native parameter response')
        failure = path('human_outputs/parallel_workers/gpu1/failure.txt')
        require("KeyError: 'raster_indices'" in failure.read_text(encoding='utf-8'), 'Worker failed for another reason')
        remote = load('remote_job_manifest.json')
        require(remote['status'] == 'failed' and remote['worker_exit_code'] == 2, 'Terminal remote record differs')
        records.append(dict(job=job['job'], task=job['tasks'][0], account=job['account'], ref=job['kernel_slug'], version=1,
            published_files=len(files), published_bytes=sum(f['size_bytes'] for f in files.values()),
            inventory=binding(inv_path), bundle_sha256=job['bundle_sha256'], old_executor_sha256=source['files'][RUNTIME],
            repaired_executor_sha256=sha(ROOT/RUNTIME), worker_wall_seconds=remote['notebook_wall_seconds'],
            submitted_at=saved['submitted_at'], terminal_confirmed_at=controller['updated_at'],
            CUDA_fixtures=proofs, exact_concurrent_replay=replay, controls=controls,
            available_completed_image_paths=completed_images, parameter_effect=independently_saved,
            real_container_failure_reproduced=True, real_saved_payload_repair_verified=True,
            source_repair_is_serialization_only=True, failure=binding(failure),
            human_fit_started=False, complete_bank=False, human_fit_accepted=False))
    prior = ROOT.parent/'work/pooled_human_fit_20261101/account_costs_after_input_reliability_01.json'
    costs = deepcopy(read(prior))
    for record in records:
        account = costs['accounts'][record['account']]
        require(not any(a['ref'] == record['ref'] and a.get('version') == 1 for a in account['attempts']), 'Attempt already charged')
        charge = (datetime.fromisoformat(record['terminal_confirmed_at']) - datetime.fromisoformat(record['submitted_at'])).total_seconds()
        require(charge >= record['worker_wall_seconds'], 'Conservative charge smaller than actual worker')
        account['attempts'].append(dict(ref=record['ref'], version=1, status='ERROR', wall_seconds=charge,
            actual_worker_wall_seconds=record['worker_wall_seconds'], budget_round=jobs['run_id'], assigned_physical_GPU_devices=2,
            interpretation='Submission to first controller-confirmed terminal/backup snapshot; upper bound, not exact quota usage.',
            terminal_state=binding(output/'terminal_deployment.json')))
        account['used_seconds'] += charge; account['remaining_seconds'] = None
    costs.update(recorded_at=datetime.now(timezone.utc).isoformat(), prior_snapshot=binding(prior), latest_run=jobs['run_id'],
                 source='Both failed exact-v1 native background attempts retained; no cost reset')
    write(output/'account_costs.json', costs)
    result = dict(schema='native_background_serialization_failure_review_v1', status='reviewed_technical_failure_repair_verified_not_resubmitted',
        reviewed_at=datetime.now(timezone.utc).isoformat(), jobs_manifest=binding(jobs_path), terminal_state=binding(output/'terminal_deployment.json'),
        published_payloads_rehashed=True, published_files=sum(r['published_files'] for r in records), jobs=records,
        retained_cost_snapshot=binding(output/'account_costs.json'), local_budget_unchanged=True,
        retained_local_fit_seconds=read(ROOT.parent/'work/pooled_human_fit_20261101/input_reliability_fit_01/outer_ledger.json')['retained_local_fit_seconds'],
        new_fits=0, no_retry_submitted=True, new_neural_simulations=0, full_native_validation=False,
        incomplete_bank_not_sent_to_human_fitting=True, human_fit_accepted=False, goal_complete=False,
        source_sha256=sha(__file__))
    write(output/'review.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); r = review(a.jobs, a.state, a.output)
    print(json.dumps({n: r[n] for n in ('status', 'published_files', 'new_fits', 'no_retry_submitted')}))
