import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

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
                     n_choices=3, gpu_required=True, run_id=run,
                     bundle_input=dict(ref=f'{account}/source-{index}',sha256=f'source-sha-{index}'))
                for index, account in enumerate(accounts)]
        manifest = write(root / 'dist/kaggle_parallel_vision' / run / 'jobs_manifest.json', dict(
            schema='parallel_vision_jobs_v1', round_id=round_id, run_id=run, stage=stage, jobs=jobs))
        folder = root.parent / 'work/kaggle_parallel_vision' / run
        now=datetime.now(timezone.utc)
        saved={j['job']: dict(ref=j['kernel_slug'], version_number=1 if lane == 'smoke' else None,
                             status='QUEUED' if lane == 'smoke' else 'PREPARED_NOT_SUBMITTED') for j in jobs}
        if lane=='smoke':
            saved[jobs[0]['job']].update(submitted_at=(now-timedelta(minutes=68)).isoformat(),checked_at=now.isoformat())
        state = write(folder / 'deployment.json', dict(run_id=run, jobs=saved))
        return jobs, manifest, state['path'], folder

    smoke, smoke_jobs, smoke_state, smoke_folder = bank('smoke', ['yasharrs'])
    _, matched_jobs, matched_state, matched_folder = bank('matched', ['yasharrs', 'yasharrshahir'])
    _, joint_jobs, joint_state, _ = bank('joint', [
        'yasharrs', 'yasharrshahir', 'yshahir', 'aahm18766', 'ibrainbytes', 'barekati77'])
    execution = write(root / 'research/GOAL36_EXECUTION_20261110_02.json', dict(
        schema='goal36_execution_20261110_v1', app_goal_status='active',
        smoke=dict(jobs=smoke_jobs, deployment=smoke_state, ref=smoke[0]['kernel_slug'], version=1,
                   server_submission=write(smoke_folder/'server_submission_validation_01.json',dict(version=1))),
        matched=dict(manifest=matched_jobs, preparation=write(matched_folder / 'preparation.json',
                                                              dict(state=matched_state)))))
    write(root / 'research/GOAL36_JOINT_SCREEN_EXECUTION_20261110.json', dict(
        schema='goal36_offline_joint_execution_v1', original_execution=execution,
        jobs_manifest=joint_jobs, state=joint_state))
    return root, round_id, smoke[0]['kernel_slug']


def prestage(root):
    registration=root/'research/GOAL36_JOINT_SCREEN_EXECUTION_20261110.json'
    spec=json.loads(registration.read_text())
    binding=dict(path=str(registration),sha256=hashlib.sha256(registration.read_bytes()).hexdigest())
    manifest=spec['jobs_manifest']
    work=Path(spec['state']).parent
    folder=work/'prestaged_goal36_sources_01'
    write(folder/'registration.json',dict(schema='goal36_six_private_source_prestage_v1',joint_execution=binding,
                                         jobs=manifest,raw_human_uploads=False,notebook_submissions=0))
    controller_jobs={}
    for job in json.loads(Path(manifest['path']).read_text())['jobs']:
        source=job['bundle_input']
        path=folder/'private_sources'/(job['job']+'.json')
        write(path,dict(ref=source['ref'],bundle_sha256=source['sha256'],version=1,is_private=True,
                        status='ready_private_v1',notebook_submitted=False))
        controller_jobs[job['job']]=dict(account=job['account'],ref=source['ref'],journal=str(path),status='ready_private_v1')
    write(folder/'source_upload_controller.json',dict(schema='column_joint_source_upload_v1',run_id=work.name,
          jobs_manifest=manifest['path'],jobs_manifest_sha256=manifest['sha256'],jobs=controller_jobs,notebook_submissions=0))
    write(work/'joint_dispatch_wait_01.json',dict(schema='finite_goal36_joint_dispatch_wait_v1',registration=binding,
          status='waiting_for_exact_dependency_reviews',updated_at=datetime.now(timezone.utc).isoformat(),
          poll_seconds=60,dispatch_attempted=False))
    return work,folder


def test_default_goal36_tracks_smoke_and_both_prepared_banks(tmp_path, monkeypatch):
    root, round_id, smoke = goal36(tmp_path)
    prestage(root)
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
    assert value['goal36_details']['private_sources'] == dict(ready=6,total=6)
    assert value['goal36_details']['waiter']['dispatch_attempted'] is False
    queued,=[row for row in cards if row['status']=='QUEUED']
    assert queued['goal36_queue_age']['seconds']==68*60

    console = Console(record=True, width=120, height=44)
    console.print(ui.build_dashboard(value, width=120, height=44, overview=True))
    rendered = console.export_text()
    assert 'CUDA smoke v1 QUEUED' in rendered
    assert 'Matched 2 prepared' in rendered and 'Joint 6 prepared' in rendered
    assert 'Human fit: NOT ACCEPTED' in rendered and 'Not submitted' in rendered
    assert 'In queue 1h 08m' in rendered
    assert 'Private sources staged 6/6' in rendered
    assert 'Joint waiter: waiting for independent reviews' in rendered


def test_goal36_displays_active_runtime_without_app_goal(tmp_path):
    root, round_id, _ = goal36(tmp_path)
    registration = root / 'research/GOAL36_EXECUTION_20261110_02.json'
    current = json.loads(registration.read_text())
    current.pop('app_goal_status')
    current['runtime_status'] = 'active'
    joint = root / 'research/GOAL36_JOINT_SCREEN_EXECUTION_20261110.json'
    joint_spec = json.loads(joint.read_text())
    updated = write(registration, current)
    entries = watch.goal36_entries(round_id, root)
    assert len(entries) == 3
    rows = [dict(account=e['job']['account'], status=e['saved']['status'],
                 goal36_lane=e['goal36_lane']) for e in entries]
    accounts = ui.account_rows(dict(rows=rows, goal36=True))
    assert tuple(row['account'] for row in accounts) == ui.GOAL36_ACCOUNTS
    assert [row['status'] for row in accounts[2:]] == ['IDLE'] * 4
    joint_spec['original_execution'] = updated
    write(joint, joint_spec)
    assert len(watch.goal36_entries(round_id, root)) == 9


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


def test_goal36_counts_only_matching_private_sources_and_waiter(tmp_path):
    root,round_id,_=goal36(tmp_path)
    work,folder=prestage(root)
    journal=folder/'private_sources/point-0.json'
    source=json.loads(journal.read_text())
    write(journal,dict(source,bundle_sha256='foreign'))
    waiter=work/'joint_dispatch_wait_01.json'
    data=json.loads(waiter.read_text())
    write(waiter,dict(data,registration=dict(data['registration'],sha256='foreign')))
    details=next(e['goal36_details'] for e in watch.goal36_entries(round_id,root) if 'goal36_details' in e)
    assert details=={'private_sources':dict(ready=5,total=6)}


def test_goal36_smoke_tracks_exact_worker_milestones_and_terminal_failure(tmp_path):
    root,round_id,smoke=goal36(tmp_path)
    entry=next(e for e in watch.goal36_entries(round_id,root) if e['goal36_lane']=='smoke')
    now=datetime.now(timezone.utc)
    row=dict(account='yasharrs',version=1,status='RUNNING',goal36_lane='smoke',
             url='https://www.kaggle.com/code/'+smoke)
    markers=[('WANG_SMOKE protected CPU/CUDA fixture on PCI 0000:00:04.0','fixture'),
             ('WANG_SMOKE compile original full Wang science graph','compile'),
             ('WANG_SMOKE replay baseline','baseline'),('WANG_SMOKE replay parent','parent')]
    assert ui.goal36_smoke_phase(watch.enrich(dict(row,lines=[]),entry,now))=='Waiting for a smoke worker milestone'
    for marker,stage in markers:
        current=watch.enrich(dict(row,lines=[marker]),entry,now)
        assert current['goal36_smoke_worker_phase']==stage
        assert ui.goal36_smoke_phase(current).startswith('Last log:')
    mixed=watch.enrich(dict(row,lines=[markers[-1][0],markers[0][0]]),entry,now)
    assert mixed['goal36_smoke_worker_phase']=='parent'
    wrong=watch.enrich(dict(row,version=2,lines=[markers[-1][0]]),entry,now)
    assert wrong['goal36_smoke_worker_phase'] is None
    failed=watch.enrich(dict(row,status='ERROR',lines=[markers[1][0]]),entry,now)
    assert ui.goal36_smoke_phase(failed)=='Smoke failed · last log: full Wang compilation started'
    finished=watch.enrich(dict(row,lines=['WANG_FINISHED '+json.dumps(dict(
        status='complete',new_human_fits=0,human_fit_accepted=False))]),entry,now)
    assert ui.goal36_smoke_phase(finished)=='Worker ended · independent review pending'


def test_goal36_smoke_accepts_only_bound_independent_terminal_review(tmp_path):
    root,round_id,smoke=goal36(tmp_path)
    entry=next(e for e in watch.goal36_entries(round_id,root) if e['goal36_lane']=='smoke')
    spec=entry['goal36_smoke_registration']
    folder=entry['state_path'].parent
    terminal=write(folder/'terminal_deployment_01.json',dict(ref=smoke,status='COMPLETE'))
    inventory=write(folder/'artifact_inventory'/f"{entry['job']['job']}.json",dict(backup_complete=True))
    write(folder/'smoke_controller.json',dict(schema='column_joint_cuda_smoke_controller_v1',
          ref=smoke,version=1,status='terminal_preserved',exact_status='COMPLETE',backup_complete=True,
          jobs_manifest_sha256=spec['jobs']['sha256'],server_audit_sha256=spec['server_submission']['sha256'],
          terminal_sha256=terminal['sha256']))
    write(folder/'independent_smoke_review_01.json',dict(schema='independent_Wang_CXX17_smoke_review_v1',
          ref=smoke,version=1,kaggle_status='COMPLETE',status='technical_smoke_verified',rollout_eligible=True,
          jobs=spec['jobs'],server=spec['server_submission'],new_candidate_measurements=0,Ax_observations=0,
          deployment=terminal,artifact_inventory=inventory))
    row=dict(status='COMPLETE',version=1,goal36_lane='smoke')
    row['goal36_smoke_review_verified']=watch.goal36_smoke_review_verified(row,entry)
    assert ui.goal36_smoke_phase(row)=='Independent CUDA smoke verified'
    assert not watch.goal36_smoke_review_verified(dict(row,status='RUNNING'),entry)
    Path(inventory['path']).write_text('{}')
    assert not watch.goal36_smoke_review_verified(row,entry)
