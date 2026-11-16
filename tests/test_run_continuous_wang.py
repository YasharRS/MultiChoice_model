from contextlib import nullcontext
from pathlib import Path

import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import run_continuous_wang as controller
from tools.propose_final_wang_fit import SCHEMA, bind, checked, save


@pytest.fixture
def search(tmp_path, monkeypatch):
    root = tmp_path / 'runs'
    root.mkdir()
    monkeypatch.setattr(controller, 'RUNS', root)
    monkeypatch.setattr(controller, 'ALLOCATION_LOCK', root / 'account')
    monkeypatch.setattr(controller, 'available_accounts', lambda accounts, **kw: accounts)
    objective = save(tmp_path / 'objective.json', {})
    variability = save(tmp_path / 'variability.json', dict(registration=objective))
    initial = save(tmp_path / 'bootstrap.json', dict(
        schema=SCHEMA, objective_registration=objective, repeat_variability=variability,
        tasks={task: dict(measurements=[], pending=[], reservations=[]) for task in controller.TASKS}))
    output = tmp_path / 'controller'
    output.mkdir()
    return Path(initial['path']), output


def test_six_preparations_reserved_once_and_seen_as_pending(search, monkeypatch):
    initial, output = search
    observed = []

    def acquire(command, **kw):
        _, _, _, history_path, task, account, path, iteration = command
        history = checked(bind(history_path))
        observed.append((task, account, len(history['tasks'][task]['pending'])))
        parameter = SynapticCircuit(w_plus=1.56 + float(iteration) / 100).to_dict()
        save(path, dict(provenance=dict(inputs=bind(history_path)),
                        requests=[dict(task=task, account=account, profile=controller.ACCOUNTS[account],
                                       parameters=parameter, repeat_ids=[0], request_id=task + iteration)]))

        class Result:
            returncode = 0
        return Result()

    def prepare(job):
        job['status'] = 'prepared_not_submitted'

    monkeypatch.setattr(controller.subprocess, 'run', acquire)
    monkeypatch.setattr(controller, 'prepare_job', prepare)
    monkeypatch.setattr(controller, '_result', lambda *args: pytest.fail('Prepare dispatched native work'))
    kwargs = dict(accounts=controller.DEFAULT_ACCOUNTS, api_python='api', numerical='local', optimizer='opt',
                  prepare_local=True)
    first = controller.step(initial, output, **kwargs)
    second = controller.step(initial, output, **kwargs)

    assert first == second
    assert [seen[2] for seen in observed] == [0, 0, 1, 1, 2, 2]
    assert all(first['tasks'][task]['pending_R1_count'] == 3 for task in controller.TASKS)
    assert len({entry['run'] for entry in controller.read(output / 'state.json')['jobs']}) == 6


@pytest.mark.parametrize(('scientific', 'status', 'expected_nominal'), [
    ('native_control_infeasible', 'verified', False),
    ('native_objective_unavailable', 'verified_terminal_technical_failure', None),
    ('native_paths_complete', 'verified', True),
])
def test_real_control_labels_are_separate_from_costs(search, monkeypatch, scientific, status, expected_nominal):
    initial, output = search
    state = controller.initialize(initial, output)
    event = output / 'event'
    event.mkdir()
    physical = SynapticCircuit(w_plus=1.72).to_dict()
    history = checked(state['history'])
    history['tasks']['3class']['pending'] = [physical]
    state['history'] = save(event / 'pending.json', history)
    job = dict(event=str(event), task='3class', parameters=physical)
    passed = scientific == 'native_paths_complete'
    bank = save(event / 'bank.json', dict(status=status, scientific_status=scientific,
                                          native_controls_eligible=passed, nominal_controls={'test': 1}))

    def receive(history_path, task, inputs, banks, guide, destination, wave, accounts):
        destination.mkdir()
        updated = checked(bind(history_path))
        updated['tasks'][task]['pending'] = []
        measured = save(destination / 'updated.json', updated)
        score = save(destination / 'score.json', dict(bank=bank, J=.6)) if passed else None
        return save(destination / 'feedback.json', dict(
            history_before=bind(history_path), history_after=measured, task=task,
            newly_received_real_costs=[score] if score else [],
            unusable_results=[] if score else [dict(bank=bank)]))

    monkeypatch.setattr(controller, 'receive', receive)
    controller.receive_bank(state, job, bank)
    observations = checked(state['history'])['tasks']['3class'].get('nominal_observations', [])
    assert [row['passed'] for row in observations] == ([] if expected_nominal is None else [expected_nominal])
    assert bool(job['score']) == passed
    assert job['status'] == ('R1_cost_received' if passed else
                             'native_controls_infeasible' if expected_nominal is False else
                             'native_objective_unavailable')


def test_no_relaunch_after_an_ambiguous_submission(search, monkeypatch):
    _, output = search
    task, account = '3class', 'yasharrs'
    job = dict(task=task, account=account, parameters={}, preparation={'path': 'example'}, event=str(output))

    class Shard:
        work = output / 'job'
        receipt = work / 'controller.json'
        state = work / 'deployment.json'
        job = dict(job='mock', kernel_slug='yasharrs/mock')

        @staticmethod
        def saved():
            return dict(ref='yasharrs/mock', version_number=None, status='PREPARED_NOT_SUBMITTED')

    save(output / 'job-run.json', {'preparation': job['preparation']})
    monkeypatch.setattr(controller, '_attempt', lambda *args: (job, Shard()))
    monkeypatch.setattr(controller, 'state_lock', lambda path: nullcontext())
    monkeypatch.setattr(controller, '_result', lambda *args: pytest.fail('Attempted to submit unknown version again'))
    controller.observe({}, job, api_python='api', numerical='local', launch=True)
    assert job['status'] == 'needs_local_review'
