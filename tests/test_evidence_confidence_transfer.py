import numpy as np
from tools.audit_evidence_confidence_transfer import input_features


def test_diagnostic_features_do_not_invent_activity_or_reorder_time():
    zero=input_features(np.zeros((30,3)))
    assert zero['total_input']==zero['relative_margin']==0 and zero['activity_time_centroid'] is None
    early=np.zeros((30,3));early[0,1]=2.;late=np.zeros_like(early);late[-1,1]=2.
    a,b=map(input_features,(early,late))
    assert a['integrated_margin']==b['integrated_margin']==2
    assert a['early_margin']==b['late_margin']==2
    assert a['activity_time_centroid']==0 and b['activity_time_centroid']==29
