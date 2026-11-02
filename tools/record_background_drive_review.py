"""Seal the exact repaired background comparison, without fitting or simulation.

Read and hash every published payload independently of the downloader. Retain
all historical charges, including the unsuccessful original implementation.
"""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261101'
RUN = '20261031t201300z-background-repair-20261102t053440z'
WORK = ROOT.parent / 'work/kaggle_parallel_vision' / RUN


def native(path):
    value = str(Path(path).resolve())
    return '\\\\?\\' + value if os.name == 'nt' and not value.startswith('\\\\?\\') else value


def sha(path):
    h = hashlib.sha256()
    with open(native(path), 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with open(native(path), encoding='utf-8') as stream:
        return json.load(stream)


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(native(path), 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    output = WORK / 'scientific_review_01.json'
    cost_path = BASE / 'account_costs_after_background_drive_01.json'
    record_path = ROOT / 'research/BACKGROUND_DRIVE_REVIEW_20261102.json'
    for path in (output, record_path):
        if path.exists():
            raise FileExistsError('Preserve the sealed review: ' + str(path))
    now = datetime.now(timezone.utc).isoformat()
    manifest = ROOT / 'dist/kaggle_parallel_vision' / RUN / 'jobs_manifest.json'
    terminal = WORK / 'terminal_deployment_01.json'
    bank_path = WORK / 'verified_01/comparison.json'
    report_path = BASE / 'background_drive_comparison_01/comparison.json'
    ledger_path = BASE / 'background_drive_fit_01/outer_ledger.json'
    registration_path = ROOT / 'research/BACKGROUND_DRIVE_LOCAL_SELECTION_20261102.json'
    bank, report, ledger, registration = map(read, (bank_path, report_path, ledger_path, registration_path))
    state = read(terminal)
    assert bank['status'] == 'verified'
    assert bank['all_background_and_preferred_controls_pass']
    assert bank['jobs_manifest_sha256'] == sha(manifest)
    assert bank['deployment_sha256'] == sha(terminal)
    assert report['status'] == ledger['status'] == 'complete'
    assert registration['native_bank'] == binding(bank_path)
    for name, digest in registration['source_files'].items():
        assert sha(ROOT / name) == digest, name
    for key in ('independent_selection_review', 'independent_TRAIN_review', 'independent_arithmetic_review'):
        assert report[key]['status'] == 'verified', key
    assert report['independent_selection_review']['contexts'] == 20
    assert report['independent_TRAIN_review']['scores_replayed'] == 120
    assert report['reference_observers_reused_byte_exactly'] == 40
    assert report['new_observation_fits'] == 0
    assert not any(report[key] for key in ('human_fit_accepted', 'goal_complete', 'raw_human_values_changed', 'final_R10_confirmation'))
    records = []
    for job in bank['jobs']:
        saved = next(v for v in state['jobs'].values() if v['ref'] == job['ref'])
        assert saved['status'] == 'COMPLETE' and saved['version_number'] == job['version'] == 1
        path = WORK / 'artifact_inventory' / (saved['job'] + '.json')
        assert sha(path) == job['inventory_sha256']
        inventory = read(path)
        assert inventory['backup_complete'] and not inventory['errors']
        assert inventory['ref'] == saved['ref'] and inventory['version_number'] == 1
        files = [f for f in inventory['files'] if f.get('currently_published')]
        assert len(files) == inventory['currently_published_files'] == inventory['downloaded_files']
        for item in files:
            assert item['backup_status'] in ('verified', 'downloaded')
            assert sha(item['local_path']) == item['sha256'], item['name']
            assert Path(native(item['local_path'])).stat().st_size == item['size_bytes']
        weights = inventory['input_weights']
        assert weights['backup_complete']
        for item in weights['files']:
            assert item['backup_status'] == 'verified'
            assert sha(item['local_path']) == item['sha256']
        published_report = next(f for f in files if f['name'] == 'human_outputs/report.json')
        worker = read(published_report['local_path'])
        wall = (datetime.fromisoformat(saved['checked_at']) - datetime.fromisoformat(saved['submitted_at'])).total_seconds()
        records.append(dict(job=saved['job'], task=job['task'], account=saved['account'], ref=saved['ref'],
            version=1, status='COMPLETE', files=len(files), bytes=sum(f['size_bytes'] for f in files),
            inventory=binding(path), frozen_input_checkpoint_hashes=[f['sha256'] for f in weights['files']],
            submission_to_terminal_snapshot_seconds=wall, actual_worker_wall_seconds=worker['wall_seconds'],
            published_report=binding(published_report['local_path'])))
    assert sum(r['files'] for r in records) == 1310
    assert sum(c['native_paths'] for c in bank['candidates']) == 2520
    previous = ROOT.parent / 'work/kaggle_parallel_vision/20261031t201300z-background-20261102t050209z/failure_review_01/account_costs.json'
    costs = copy.deepcopy(read(previous))
    for row in records:
        account = costs['accounts'][row['account']]
        assert not any(a['ref'] == row['ref'] and a.get('version') == 1 for a in account['attempts'])
        account['attempts'].append(dict(ref=row['ref'], version=1, status='COMPLETE',
            wall_seconds=row['submission_to_terminal_snapshot_seconds'],
            actual_worker_wall_seconds=row['actual_worker_wall_seconds'],
            submission_to_terminal_snapshot_seconds=row['submission_to_terminal_snapshot_seconds'],
            conservative_full_budget=False, budget_round=RUN, assigned_physical_GPU_devices=2,
            interpretation='Conservative submission-to-terminal upper bound; not an exact Kaggle GPU quota charge.',
            terminal_state=binding(terminal), published_report=row['published_report']))
        account['used_seconds'] += row['submission_to_terminal_snapshot_seconds']
        account['remaining_seconds'] = None
    costs.update(recorded_at=now, prior_snapshot=binding(previous), latest_run=RUN,
        source='Both exact-v1 terminal snapshots and independently rehashed worker reports; all previous failures and charges retained.')
    tasks = {}
    for task, entry in report['tasks'].items():
        assert entry['selected_settings_by_grouping'] == {'source': {'unchanged': 5}, 'subject': {'unchanged': 5}}
        result = read(BASE / f'background_drive_fit_01/{task}/result.json')
        assert all(context['selection']['selected'] == 'unchanged' for context in result['contexts'])
        assert all(context['reference_case']['status'] == 'converged' for context in result['contexts'])
        tasks[task] = dict(human_rows=entry['human_rows'], native_repeats_per_new_setting=1,
            selected_settings_by_grouping=entry['selected_settings_by_grouping'],
            source_metrics=entry['source']['selected']['parametric']['metrics']['weighted'],
            separate_acceptance=entry['source']['selected']['parametric']['separate_acceptance'],
            source_comparison=entry['source']['comparison']['parametric'],
            invalid_calibrations=0, new_observation_fits=0,
            branch_expansion=False, human_fit_accepted=False)
    if cost_path.exists():
        # Resume sealing after an interrupted report write without charging twice.
        existing = read(cost_path)
        assert existing['accounts'] == costs['accounts']
        assert existing['prior_snapshot'] == costs['prior_snapshot']
        assert existing['latest_run'] == costs['latest_run']
    else:
        save_new(cost_path, costs)
    plots = BASE / 'background_drive_plots_01'
    review = dict(schema='background_drive_scientific_review_v1', recorded_at=now,
        status='reviewed_not_accepted_background_branch_closed',
        native_bank=binding(bank_path), human_comparison=binding(report_path), local_fit_ledger=binding(ledger_path),
        local_registration=binding(registration_path), retained_local_fit_seconds=ledger['retained_local_fit_seconds'],
        final_calibration_reserve_seconds_per_task=35., preservation=records,
        all_published_payload_hashes_rechecked=True, all_frozen_input_weights_hashes_rechecked=True,
        published_files=1310, published_bytes=sum(r['bytes'] for r in records), actual_new_native_paths=2520,
        conditions=4, all_conditions_full_noisy_R1=True, independent_selection_contexts=20, TRAIN_scores_replayed=120,
        reference_observers_reused_byte_exactly=40, new_observation_fits=0, tasks=tasks,
        retained_cost_snapshot=binding(cost_path),
        figures={name: binding(plots / name) for name in ('psychometric_chronometric_confidence.png', 'confusion_matrices.png')},
        figure_visual_review='Both figures inspected: readable axes, all curves included, R1 and empirical-observation caveats explicit.',
        findings=[
            'Both native background coefficients pass actual CPU/CUDA, batch isolation, unchanged image replay and no/preferred-input control gates.',
            'Neither .975 nor 1.025 passes the prespecified ownTRAIN choice-stability selection; all20 contexts retain reference.',
            'Joint improvement is zero for both tasks and both confidence calibration arms. This is a negative scientific result, not a technical failure.',
            'Choice and accuracy fail original human-human acceptance. Mean DT/RT/parametric confidence remain within coarse human-human bounds but do not beat fair no-image controls.',
            'Stop this background branch. Do not widen its grid or spend R10 confirmation on an unselected setting.',
            'Original fullR10 and best reviewed three-class shared-variability results remain unchanged; goal not achieved.'
        ],
        no_new_fits_by_this_tool=True, no_new_neural_runs_by_this_tool=True, new_SNN_training=False,
        raw_human_data_uploaded=False, human_fit_accepted=False, goal_complete=False, source_sha256=sha(__file__))
    save_new(output, review)
    save_new(record_path, review)
    print(json.dumps(dict(status=review['status'], published_files=1310, actual_native_paths=2520,
        review=str(output), retained=review['retained_local_fit_seconds'])))


if __name__ == '__main__':
    main()
