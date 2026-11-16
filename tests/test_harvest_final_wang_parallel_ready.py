from contextlib import contextmanager
from pathlib import Path

import pytest

from tools import harvest_final_wang_parallel_ready as harvester
from tools.propose_final_wang_fit import SCHEMA, bind, checked, read, save


def prepare_fake_wave(root):
    wave = root/'wave'
    prepared = wave/'prepared'
    prepared.mkdir(parents=True)
    objective = save(root/'objective.json', {})
    rows = [dict(request_id=f'request_{i}', task='4class', account=f'account_{i}',
                 repeat_ids=[0], parameters={'w_plus': i}) for i in range(2)]
    history = dict(schema=SCHEMA, objective_registration=objective, tasks={'4class': {
        'pending': [row['parameters'] for row in rows], 'measurements': [], 'reservations': [],
    }})
    pending = save(prepared/'pending_history.json', history)
    feedback = save(root/'prior_feedback.json', dict(
        status='R1_feedback_reviewed', archive_replay=False, task='4class', objective=objective, history_after=pending))
    requests = save(prepared/'requests.json', dict(schema='final_wang_native_requests_v1',
        provenance=dict(task='4class', wave=2, inputs=pending), requests=rows))
    entries, jobs = [], []
    for request in rows:
        work = root/request['request_id']
        work.mkdir()
        job = dict(job=request['request_id'], task='4class', request_id=request['request_id'],
                   account=request['account'], expected_version_number=1, new_native_image_paths=720,
                   kernel_slug=f"{request['account']}/{request['request_id']}")
        manifest = save(work/'jobs_manifest.json', dict(jobs=[job]))
        split = save(work/'request.json', dict(requests=[request], full_wave=requests))
        state = save(work/'deployment.json', {})
        preparation = save(work/'preparation.json', dict(requests=split, jobs_manifest=manifest, state=state))
        entries.append(dict(request_id=request['request_id'], account=request['account'], preparation=preparation))
        jobs.append((work, job, preparation, manifest))
    dispatch = prepared/'dispatch_index.json'
    save(dispatch, dict(status='cold_preflight_passed_waiting_dispatch', task='4class',
        feedback=feedback, requests=requests, pending_history=pending, preparations=entries))
    return dispatch, jobs


def preserve(job_spec):
    work, job, preparation, manifest = job_spec
    ref = job['kernel_slug']
    terminal = save(work/'terminal_deployment_01.json', dict(jobs={job['job']: dict(
        ref=ref, version_number=1, status='COMPLETE')}))
    official = save(work/'server_submission_validation_01.json', dict(status='verified', jobs_manifest_sha256=manifest['sha256'],
        jobs=[dict(ref=ref, version=1, is_private=True, enable_gpu=True)]))
    inventory = save(work/'inventory.json', dict(backup_complete=True, session_status='COMPLETE'))
    return save(work/'final_wang_controller.json', dict(status='native_artifacts_preserved',
        exact_status='COMPLETE', attempts=[dict(status='terminal')], preparation=preparation, jobs_manifest=manifest,
        ref=ref, version=1, terminal=terminal, official_server_audit=official, inventory=inventory))


def make_bank(job_spec, directory):
    work, job, preparation, _ = job_spec
    path = work/directory
    path.mkdir()
    controller = bind(work/'final_wang_controller.json')
    record = checked(controller)
    return save(path/'bank.json', dict(
        schema=harvester.BANK_SCHEMA, task='4class', ref=job['kernel_slug'], job=job['job'], request_id=job['request_id'],
        version=1, preparation=preparation, controller=controller, terminal=record['terminal'],
        official_submission=record['official_server_audit'], inventory=record['inventory'], repeats_per_image=1,
        native_controls_eligible=True, native_data_paths=720, endpoints=save(path/'endpoints.json', {}), status='verified'))


def local_steps(jobs, calls):
    def run(output, name, python, module, *args):
        calls.append(module)
        args = list(map(str, args))
        target = Path(args[args.index('--output')+1])
        if module == 'tools.collect_final_wang_candidates':
            job_spec = next(spec for spec in jobs if spec[0] == target.parent)
            make_bank(job_spec, target.name)
        else:
            assert module == 'tools.control_final_wang_feedback'
            assert '--account' not in args
            history_path = Path(args[args.index('--history')+1])
            history = read(history_path)
            state = history['tasks']['4class']
            paths = [Path(args[i+1]) for i in range(len(args)) if args[i] == '--bank']
            for bank in paths:
                request_index = int(read(bank)['request_id'][-1])
                point = {'w_plus': request_index}
                state['pending'].remove(point)
                state['reservations'].append(point)
            target.mkdir()
            save(target/'feedback.json', dict(task='4class', history_before=bind(history_path),
                                            history_after=save(target/'updated_history.json', history)))
    return run


def test_existing_bank_then_incremental_ready_result(tmp_path, monkeypatch):
    dispatch, jobs = prepare_fake_wave(tmp_path)
    preserve(jobs[0])
    bank = make_bank(jobs[0], 'independent_01')
    calls = []
    monkeypatch.setattr(harvester, 'run_stage', local_steps(jobs, calls))

    first = checked(harvester.harvest(dispatch, tmp_path/'guide', tmp_path/'python', tmp_path/'first',
                                     banks=[Path(bank['path'])]))
    assert first['status'] == 'partial_parallel_feedback'
    assert first['banks'] == [bank] and first['unresolved'] == [dict(request_id='request_1', phase='awaiting_controller')]
    assert calls == ['tools.control_final_wang_feedback']

    preserve(jobs[1])
    history = Path(checked(first['feedback'])['history_after']['path'])
    second = checked(harvester.harvest(dispatch, tmp_path/'guide', tmp_path/'python', tmp_path/'second', history))
    assert second['status'] == 'parallel_R1_feedback_preserved'
    assert second['previously_resolved'] == ['request_0']
    assert second['banks'][0]['path'] == str(jobs[1][0]/'verified_01'/'bank.json')
    assert calls == ['tools.control_final_wang_feedback', 'tools.collect_final_wang_candidates',
                     'tools.control_final_wang_feedback']

    final_history = Path(checked(second['feedback'])['history_after']['path'])
    third = checked(harvester.harvest(dispatch, tmp_path/'guide', tmp_path/'python', tmp_path/'third', final_history))
    assert third['status'] == 'already_reconciled' and len(calls) == 3


def test_busy_original_supervisor_blocks_collection(tmp_path, monkeypatch):
    dispatch, _ = prepare_fake_wave(tmp_path)
    output = tmp_path/'harvest'

    @contextmanager
    def busy(path):
        assert path == dispatch.parent.parent
        raise RuntimeError('Another process is using this deployment state')
        yield

    monkeypatch.setattr(harvester, 'state_lock', busy)
    with pytest.raises(RuntimeError, match='Another process'):
        harvester.harvest(dispatch, tmp_path/'guide', tmp_path/'python', output)
    assert not output.exists()


def test_existing_endpoint_hash_mismatch_keeps_original_point_pending(tmp_path, monkeypatch):
    dispatch, jobs = prepare_fake_wave(tmp_path)
    preserve(jobs[0])
    bank = make_bank(jobs[0], 'verified_01')
    Path(checked(bank)['endpoints']['path']).write_text('different', encoding='utf-8')
    calls = []
    monkeypatch.setattr(harvester, 'run_stage', local_steps(jobs, calls))
    result = checked(harvester.harvest(dispatch, tmp_path/'guide', tmp_path/'python', tmp_path/'harvest'))
    assert result['status'] == 'no_new_preserved_parallel_results'
    assert 'endpoints changed' in result['unresolved'][0]['error']
    assert result['unresolved'][0]['phase'] == 'needs_local_review'
    assert not calls
