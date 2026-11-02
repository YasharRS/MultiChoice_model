from tools.sync_native_precision_execution import stage_label
from tools.watch_research import local_label


def test_current_stage_label_does_not_reuse_the_closed_gain_control_banner():
    current=stage_label('precision_native_submitted')
    assert 'R3' in current and 'running' in current and 'human fit not accepted' in current
    assert 'matchedgain support' not in current and 'precision next' not in current
    pending=stage_label('precision_TRAIN_review_requires_independent_metric_audit')
    assert 'audit pending' in pending and 'not finalR10' in pending


def test_terminal_old_fit_cannot_advertise_an_active_remaining_budget():
    text=local_label(dict(status='complete',phase='complete',remaining_seconds=1989,progress_age_seconds=200000))
    assert '1989s left' not in text and 'saved 200000s ago' in text
    assert 'last recorded budget 20s left' in local_label(dict(status='progress_recorded',remaining_seconds=20))
