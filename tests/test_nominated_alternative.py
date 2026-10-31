from copy import deepcopy
import pytest
from tools.lock_nominated_alternative import nominee


def test_diagnostic_nominee_must_be_refined_and_physically_distinct():
    def record(name,physical,error):
        return dict(id=name,view=0,status='converged',confidence='parametric',aggregate={'total':error},
            view_spec=dict(physical_candidate=physical,setting=dict(gain=8.,window_ms=1000.,evidence_case='global-shared'),
                dwell_ms=0.,margin_hz=0.,threshold_hz=20.))
    selection=dict(selected_id='reference',refined=[record('reference','same',.17),record('other-view','same',.1),record('alternative','different',.18)])
    assert nominee(selection)['id']=='alternative' and selection['selected_id']=='reference'
    broken=deepcopy(selection);broken['refined'][-1]['status']='nonconverged'
    with pytest.raises(ValueError,match='distinct physical'):nominee(broken)
