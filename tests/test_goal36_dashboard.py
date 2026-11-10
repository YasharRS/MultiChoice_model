import hashlib
import json

from rich.console import Console

from tools import research_dashboard as ui
from tools import watch_research as watch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def goal36(tmp_path):
    root = tmp_path / 'repo'
    round_id = 'research-round'

    def bank(lane, accounts):
        run = f'goal36-{lane}'
        stage = 'column_joint_cuda_reference_smoke' if lane == 'smoke' else 'precontrast_column_joint_native_optimization'
        jobs = [dict(job=f'point-{index}', account=account, kernel_slug=f'{account}/{run}-{index}',
                     n_choices=3, gpu_required=True, run_id=run) for index, account in enumerate(accounts)]
        manifest = write(root / 'dist/kaggle_parallel_vision' / run / 'jobs_manifest.json', dict(
            schema='parallel_vision_jobs_v1', round_id=round_id, run_id=run, stage=stage, jobs=jobs))
        folder = root.parent / 'work/kaggle_parallel_vision' / run
        state = write(folder / 'deployment.json', dict(run_id=run, jobs={
            j['job']: dict(ref=j['kernel_slug'], version_number=1 if lane == 'smoke' else None,
                           status='QUEUED' if lane == 'smoke' else 'PREPARED_NOT_SUBMITTED') for j in jobs}))
        return jobs, manifest, state['path'], folder

    smoke, smoke_jobs, smoke_state, _ = bank('smoke', ['yasharrs'])
    _, matched_jobs, matched_state, matched_folder = bank('matched', ['yasharrs', 'yasharrshahir'])
    _, joint_jobs, joint_state, _ = bank('joint', [
        'yasharrs', 'yasharrshahir', 'yshahir', 'aahm18766', 'ibrainbytes', 'barekati77'])
    execution = write(root / 'research/GOAL36_EXECUTION_20261110_02.json', dict(
        schema='goal36_execution_20261110_v1', app_goal_status='active',
        smoke=dict(jobs=smoke_jobs, deployment=smoke_state, ref=smoke[0]['kernel_slug'], version=1),
        matched=dict(manifest=matched_jobs, preparation=write(matched_folder / 'preparation.json',
                                                              dict(state=matched_state)))))
    write(root / 'research/GOAL36_JOINT_SCREEN_EXECUTION_20261110.json', dict(
        schema='goal36_offline_joint_execution_v1', original_execution=execution,
        jobs_manifest=joint_jobs, state=joint_state))
    return root, round_id, smoke[0]['kernel_slug']


def test_default_goal36_tracks_smoke_and_both_prepared_banks(tmp_path, monkeypatch):
    root, round_id, smoke = goal36(tmp_path)
    calls = []

    def poll(job, saved, _lines):
        calls.append((job['kernel_slug'], saved['version_number']))
        return dict(job=job['job'], account=job['account'], version=saved['version_number'],
                    status=saved['status'], lines=[], url='https://www.kaggle.com/code/' + job['kernel_slug'])

    monkeypatch.setattr(watch, 'poll_one', poll)
    value = watch.dashboard_context(watch.snapshot(round_id, root), root)
    assert calls == [(smoke, 1)]
    assert value['active_goal_stage'] == 'Goal36 | CUDA smoke v1 QUEUED | Matched 2 prepared | Joint 6 prepared'
    assert len(ui.account_rows(value)) == 6
    cards = ui.current_rows(value)
    assert len(cards) == 9
    prepared = [row for row in cards if row['status'] == 'PREPARED_NOT_SUBMITTED']
    assert len(prepared) == 8
    assert all(row['version'] is None and not row['gpu_fresh'] and not row['url'] for row in prepared)
    assert value['context']['fit_report'] == {}

    console = Console(record=True, width=120, height=44)
    console.print(ui.build_dashboard(value, width=120, height=44, overview=True))
    rendered = console.export_text()
    assert 'CUDA smoke v1 QUEUED' in rendered
    assert 'Matched 2 prepared' in rendered and 'Joint 6 prepared' in rendered
    assert 'Human fit: NOT ACCEPTED' in rendered and 'Not submitted' in rendered


def test_goal36_never_reads_a_changed_manifest_or_other_round(tmp_path):
    root, round_id, _ = goal36(tmp_path)
    assert watch.goal36_entries('different-round', root) == []
    path = root / 'dist/kaggle_parallel_vision/goal36-joint/jobs_manifest.json'
    path.write_bytes(path.read_bytes() + b' ')
    entries = watch.goal36_entries(round_id, root)
    assert len(entries) == 3
    assert {entry['goal36_lane'] for entry in entries} == {'smoke', 'matched'}


def test_goal36_retry_uses_only_joint_registration_bound_to_current_smoke(tmp_path):
    root, round_id, _ = goal36(tmp_path)
    research = root / 'research'
    original = json.loads((research / 'GOAL36_EXECUTION_20261110_02.json').read_text())
    current = write(research / 'GOAL36_EXECUTION_20261110_03.json', dict(original, technical_retry=True))
    assert {e['goal36_lane'] for e in watch.goal36_entries(round_id, root)} == {'smoke', 'matched'}

    prior = json.loads((research / 'GOAL36_JOINT_SCREEN_EXECUTION_20261110.json').read_text())
    write(research / 'GOAL36_JOINT_SCREEN_EXECUTION_20261110_02.json', dict(prior, original_execution=current))
    assert len(watch.goal36_entries(round_id, root)) == 9
