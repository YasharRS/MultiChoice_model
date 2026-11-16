"""Verify independent delivery and SEM gates without launching a Wang worker."""

import numpy as np
import pytest

from tools import finalize_continuous_wang as delivery
from tools.propose_final_wang_fit import save


def empty_controller(tmp_path, *, status='active'):
    objective = save(tmp_path/'objective.json', {})
    history = save(tmp_path/'history.json', dict(objective_registration=objective, tasks={
        task: {'measurements': []} for task in delivery.TASKS}))
    return save(tmp_path/'state.json', dict(schema=delivery.STATE, status=status, jobs=[], confirmation={},
                                            history=history, bootstrap=history))


def test_no_accepted_bank_produces_no_plots_or_output(tmp_path):
    state = empty_controller(tmp_path)
    output = tmp_path/'delivery'
    readiness = delivery.finalize(state['path'], output)
    assert readiness['status'] == 'awaiting_accepted_R10'
    assert readiness['awaiting_tasks'] == ['3class', '4class']
    assert not readiness['scientific_acceptance']
    assert not output.exists()


def test_individual_publication_and_draining_are_distinct_from_global_acceptance(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, 'accepted_task', lambda task, status, history: {'verified': True})
    state = empty_controller(tmp_path, status='fit_accepted_draining')
    readiness = delivery.finalize(state['path'])
    assert readiness['status'] == 'accepted_tasks_ready'
    assert readiness['controller_status'] == 'fit_accepted_draining'
    assert list(readiness['accepted_tasks']) == ['3class', '4class']
    assert readiness['scientific_acceptance'] is False


def test_a_dashboard_flag_is_not_a_sealed_r10_score(tmp_path):
    proof = save(tmp_path/'score.json', {})
    with pytest.raises(ValueError, match='sealed confirmation evidence'):
        delivery.accepted_task('3class', dict(scientific_acceptance=True, score=proof), dict(
            objective_registration=proof, tasks={'3class': {'measurements': []}}))


def test_sem_uses_sample_variance_and_does_not_assign_zero_to_missing_blocks():
    matrix = np.array([[1., 2., np.nan], [3., np.nan, np.nan], [5., np.nan, np.nan]])
    uncertainty, count = delivery.block_sem(matrix)
    np.testing.assert_equal(count, [3, 1, 0])
    assert uncertainty[0] == pytest.approx(2. / np.sqrt(3.))
    assert np.isnan(uncertainty[1:]).all()
