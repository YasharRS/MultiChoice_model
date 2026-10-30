"""A later confidence signal cannot change a saved choice or its neural time."""
import numpy as np
import pytest
from behavioral.research.confidence_dynamics import margins


def test_delayed_chosen_pool_support_keeps_original_decision_and_flags_end_reads():
    rates=np.zeros((1,3,1000));clock=np.arange(1000)*.1;rates[0,:,600]=[12,3,1];rates[0,:,999]=[0,20,3]
    row=dict(choice=0,slot=0,L_s=.01,gap_hz=9.)
    assert margins(rates,clock,[row],0)[0]['gap_hz']==9.
    late=margins(rates,clock,[row],50)[0]
    assert late['gap_hz']==0 and late['truncated'] and late['effective_delay_ms']==pytest.approx(39.9)
    assert row==dict(choice=0,slot=0,L_s=.01,gap_hz=9.)
    missing=margins(rates,clock,[dict(choice=-1,slot=0,L_s=None,gap_hz=None)],100)[0]
    assert missing['gap_hz'] is None and missing['chosen_rate_hz'] is None
    with pytest.raises(ValueError,match='original rate gap'):margins(rates,clock,[dict(row,gap_hz=8.)],0)


def test_confidence_optimizer_keeps_all_four_time_parameters_fixed(monkeypatch):
    from tools import study_confidence_delay as module
    import time
    target=np.array([-2.,2.,.4]);baseline=dict(theta=[-.2,.4,.5,.3,0.,1.,.8])
    def objective(_target,_native,calibration):return dict(confidence_quantile=float(np.sum((np.array(calibration['theta'])[4:]-target)**2)))
    monkeypatch.setattr(module,'score',objective)
    fitted=module.calibrate(None,None,baseline,'parametric',time.monotonic()+20)
    assert fitted['status']=='converged' and fitted['theta'][:4]==baseline['theta'][:4]
    np.testing.assert_allclose(fitted['theta'][4:],target,atol=1e-3)
