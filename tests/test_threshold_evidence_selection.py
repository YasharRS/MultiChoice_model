"""Diagnostic TEST labels/scores cannot choose a threshold connector."""
import pytest
from tools.prepare_threshold_evidence import choose_clean_cv


def test_test_diagnostics_do_not_change_clean_train_selection():
    report=dict(status='complete',test_data_used_for_selection=False,candidates=[
        dict(threshold=.5,status='converged',eligible_clean_train_gate=True,best=dict(balanced_accuracy=.8,alpha=100.)),
        dict(threshold=2.,status='converged',eligible_clean_train_gate=True,best=dict(balanced_accuracy=.7,alpha=1.))])
    assert choose_clean_cv(report)['threshold']==.5
    report['candidates'][1]['test_accuracy']=1.;report['candidates'][0]['test_accuracy']=0.
    assert choose_clean_cv(report)['threshold']==.5
    report['status']='partial_budget'
    with pytest.raises(ValueError):choose_clean_cv(report)
