"""A new confirmation phase cannot hide failed cost or overlap old versions."""
import pytest
from tools import build_repeated_wang_job as builder


def test_old_failed_and_successful_costs_remain_attached_to_their_exact_phases(monkeypatch):
    calls=[]
    def previous(round_id,account):
        calls.append((round_id,account))
        attempts=[dict(ref=account+'/'+round_id,version=1,status='ERROR',wall_seconds=3600.,conservative_full_budget=True)]
        return 3600.,attempts
    monkeypatch.setattr(builder,'previous_costs',previous)
    result=builder.carried_round_costs('new','base','yshahir',['earlierb','earliera'])
    assert calls==[('earliera','yshahir'),('earlierb','yshahir')]
    assert sum(v['gpu_wall_seconds'] for v in result.values())==7200
    assert result['earliera']['attempts'][0]['status']=='ERROR'
    assert result['earliera']['historical_round_within_four_hour_cap']


@pytest.mark.parametrize('rounds',[['new'],['base'],['a','a'],['../escape'],['']])
def test_ambiguous_or_repeated_budget_names_are_rejected_before_any_account_work(monkeypatch,rounds):
    monkeypatch.setattr(builder,'previous_costs',lambda *a:pytest.fail('Invalid phase must not be inspected'))
    with pytest.raises(ValueError,match='Distinct additional'):
        builder.carried_round_costs('new','base','yshahir',rounds)


def test_running_or_unpreserved_prior_work_cannot_be_hidden_by_a_new_phase(monkeypatch):
    def active(*a):raise ValueError('Previous round job is still active or has unknown identity')
    monkeypatch.setattr(builder,'previous_costs',active)
    with pytest.raises(ValueError,match='still active'):
        builder.carried_round_costs('new','base','yshahir',['previous'])


def test_a_version_already_counted_in_current_or_base_phase_cannot_be_counted_again(monkeypatch):
    attempt=dict(ref='yshahir/exact-version',version=1)
    monkeypatch.setattr(builder,'previous_costs',lambda *a:(10.,[attempt]))
    with pytest.raises(ValueError,match='counted in two'):
        builder.carried_round_costs('new','base','yshahir',['previous'],[attempt])


def test_an_old_budget_overrun_is_reported_instead_of_removed_from_history(monkeypatch):
    monkeypatch.setattr(builder,'previous_costs',lambda *a:(14500.,[]))
    result=builder.carried_round_costs('new','base','yshahir',['previous'])
    assert result['previous']['gpu_wall_seconds']==14500 and not result['previous']['historical_round_within_four_hour_cap']
