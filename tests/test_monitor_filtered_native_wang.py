from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import tools
from tools import monitor_filtered_native_wang as monitor


BASE = Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_approved_c119e37')


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def watch_fixture(tmp_path, monkeypatch):
    deployments = []
    for task in ('3class', '4class'):
        deployment = tmp_path/task/'deployment.json'
        put(deployment, dict(task=task))
        deployments.append(deployment)
    lock_calls, events = [], []
    @contextmanager
    def lock(path):
        lock_calls.append(path)
        yield
    fake = SimpleNamespace(state_lock=lock)
    monkeypatch.setitem(sys.modules, 'tools.kaggle_parallel_vision', fake)
    monkeypatch.setattr(tools, 'kaggle_parallel_vision', fake, raising=False)
    monkeypatch.setattr(monitor.time, 'sleep', lambda seconds: None)
    args = SimpleNamespace(output=tmp_path/'controller', prepared=tmp_path/'prepared.json',
                           deployment=deployments, base_repo=BASE, api_python=Path(sys.executable),
                           numerical_python=Path(sys.executable), poll_seconds=30, max_polls=2)
    observations = {'3class': [('COMPLETE', True)], '4class': [('COMPLETE', True)]}
    def execute(command, cwd, log, *, timeout):
        command = [str(x) for x in command]
        if 'observe' in command:
            assert command[1:4] == ['-B', '-m', 'tools.deploy_wang_accuracy_dt']
            deployment = Path(command[-1])
            task = monitor.read(deployment)['task']
            status, complete = observations[task].pop(0)
            put(deployment.parent/'watch.json', dict(ref=f'owner/{task}', version=1, status=status,
                checked_at='2026-11-18T00:00:00Z', inventory=str(deployment.parent/'inventory.json'),
                available_files=20, downloaded_files=20 if complete else 10, backup_complete=complete))
            events.append((task, 'observe', status, complete))
        elif '--collect' in command:
            task = monitor.read(Path(command[command.index('--collect')+1]))['task']
            output = Path(command[command.index('--output')+1])
            put(output/'verified_bank.json', dict(mock=True))
            events.append((task, 'collect'))
        else:
            # Exercise the actual published advancement CLI flag contract.
            assert '--bank' in command and '--collection' not in command
            bank = Path(command[command.index('--bank')+1])
            assert bank.name == 'verified_bank.json' and bank.is_file()
            task = bank.parent.parent.name
            put(Path(command[command.index('--output')+1])/'advance.json', dict(mock=True))
            events.append((task, 'advance'))
    monkeypatch.setattr(monitor, 'execute', execute)
    return args, observations, events, lock_calls


def test_completed_round_uses_exact_observer_collector_and_bank_cli_under_one_lock(watch_fixture):
    args, _, events, locks = watch_fixture
    result = monitor.run(args)
    assert result['status'] == 'native_round_scored' and not result['accepted']
    assert result['submissions_performed'] == 0
    assert len(locks) == 1 and locks[0] == args.output/'controller'
    assert [e[1] for e in events] == ['observe', 'collect', 'advance']*2
    assert any(path.endswith('filtered_wang_target.py') for path in result['sources'])
    assert any(path.endswith('targeted_wang_search.py') for path in result['sources'])
    assert all(row['version'] == 1 and row['stage'] == 'scored' for row in result['tasks'].values())


def test_failed_job_keeps_backing_up_and_does_not_abandon_other_task(watch_fixture):
    args, observations, events, _ = watch_fixture
    observations['3class'] = [('ERROR', False), ('ERROR', True)]
    result = monitor.run(args)
    assert result['status'] == 'action_required'
    assert result['tasks']['3class']['stage'] == 'terminal_failure_preserved_requires_cause_review'
    assert result['tasks']['3class']['backup_complete']
    assert result['tasks']['4class']['stage'] == 'scored'
    assert [e[1] for e in events if e[0] == '3class'] == ['observe', 'observe']
    assert [e[1] for e in events if e[0] == '4class'] == ['observe', 'collect', 'advance']


def test_partial_review_is_preserved_and_never_overwritten(watch_fixture):
    args, _, events, _ = watch_fixture
    partial = args.output/'3class/native_review_01'
    put(partial/'failure.json', dict(cause='retained failure evidence'))
    with pytest.raises(RuntimeError, match='incomplete review is preserved'):
        monitor.run(args)
    assert monitor.read(partial/'failure.json')['cause'] == 'retained failure evidence'
    assert not (partial/'verified_bank.json').exists()
    assert [e[1] for e in events] == ['observe']


def test_source_change_stops_before_any_second_poll_action(watch_fixture, monkeypatch):
    args, observations, events, _ = watch_fixture
    observations.update({'3class': [('RUNNING', False)], '4class': [('RUNNING', False)]})
    def source_changes_after_poll(seconds):
        monkeypatch.setattr(monitor, 'sha', lambda path: 'changed-source')
    monkeypatch.setattr(monitor.time, 'sleep', source_changes_after_poll)
    with pytest.raises(RuntimeError, match='bound local observer/reviewer source changed'):
        monitor.run(args)
    assert len(events) == 2 and all(event[1] == 'observe' for event in events)
