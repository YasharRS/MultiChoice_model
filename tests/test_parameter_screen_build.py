import pytest
from tools import build_wang_parameter_screen as builder


def test_native_screen_reserves_setup_and_final_save_without_renewing_account_cap():
    assert builder.screen_budget(0.,64)==(3600,2798.)
    assert builder.screen_budget(11602.,64)==(2798,2798.)
    for used in (11602.1,14400.,float('nan'),-1.):
        with pytest.raises(ValueError):builder.screen_budget(used,64)


def test_failed_attempts_and_related_phases_are_retained_once(monkeypatch):
    def previous(round_id,account):
        assert account=='yshahir'
        return 100.,[dict(ref=round_id+'/failed',version=1,status='ERROR',wall_seconds=100.)]
    monkeypatch.setattr(builder,'previous_costs',previous)
    base=dict(round_id='older',source_round_id='oldest',additional_previous_scientific_rounds={'oldest':{},'older':{}})
    used,attempts,history=builder.costs('current','yshahir',base)
    assert used==100 and len(attempts)==1 and set(history)=={'older','oldest'}
    assert sum(h['gpu_wall_seconds'] for h in history.values())==200.
    monkeypatch.setattr(builder,'previous_costs',lambda *args:(100.,[dict(ref='duplicate',version=1)]))
    with pytest.raises(ValueError,match='two budget phases'):builder.costs('current','yshahir',base)
