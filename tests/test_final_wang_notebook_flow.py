"""Exercise notebook handoffs and resume without a GPU or a Kaggle connection."""

from tools import final_wang_notebook as driver
from tools import final_wang_notebook_R1 as search
from tools import final_wang_notebook_confirm as confirmation
from tools.propose_final_wang_fit import bind, read, save


def test_run_persists_expansion_then_r10_and_resumes(monkeypatch, tmp_path):
    config_path = tmp_path/'config.json'
    config = dict(task='3class', existing_r3_indices=[],
                  interpreters={'api': 'api.exe', 'numerical': 'numerical.exe'})
    receipt = save(config_path, config)
    output = tmp_path/'results'
    first_feedback = save(tmp_path/'initial.json', {'measured': 'R1'})
    expanded_feedback = save(tmp_path/'expanded.json', {'measured': 'additional R1'})
    qualification = save(tmp_path/'paired_r3.json', {'eligible': True})
    measured_R10 = {'status': 'confirmation_complete', 'scientific_acceptance': False}
    stages = []

    def r1(*args, **kwargs):
        expansion = kwargs['expanded_review']
        stages.append(('search', expansion))
        return dict(status='ready_for_confirmation', feedback=expanded_feedback if expansion else first_feedback)

    def confirm(*args, **kwargs):
        stages.append(('confirm', kwargs['expanded_finished']))
        expected = [first_feedback, expanded_feedback] if kwargs['expanded_finished'] else [first_feedback]
        assert kwargs['r1_feedback'] == expected
        if kwargs['expanded_finished']:
            return measured_R10
        return dict(status='expanded_R1_requested', expanded_review=qualification)

    def finish(config, output, measured, *, diagnose):
        assert diagnose and measured == measured_R10
        stages.append(('report', True))
        return {'scientific_acceptance': False}

    monkeypatch.setattr(driver, 'validate', lambda path: (receipt, config, output))
    monkeypatch.setattr(search, 'step', r1)
    monkeypatch.setattr(confirmation, 'step', confirm)
    monkeypatch.setattr(driver, 'finalize', finish)
    assert driver.run(config_path) == {'scientific_acceptance': False}
    assert stages == [('search', None), ('confirm', False), ('search', qualification), ('confirm', True), ('report', True)]
    status = read(output/'status.json')
    assert status['stage_view']['phase'] == 'r10_evaluated'
    assert status['initial_R1']['feedback'] == first_feedback
    assert status['expanded_R1']['feedback'] == expanded_feedback
    assert status['config'] == bind(config_path)
    stages.clear()
    assert driver.run(config_path) == {'scientific_acceptance': False}
    assert stages == [('report', True)]
