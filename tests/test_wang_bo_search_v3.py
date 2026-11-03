from copy import deepcopy
import pytest
from behavioral.research.wang_bo_search_v3 import propose,validate_measured_history
from behavioral.research.wang_bo_search_v2 import propose as initial_propose
from test_wang_bo_search_v2 import history

def test_history_extension_preserves_the_exact_acquisition_on_original_data():
    old=initial_propose(history(),'3class','source_0',pool_power=6)
    new=propose(history(),'3class','source_0',pool_power=6)
    assert old==new

def test_only_actual_measurement_owned_by_this_context_can_extend_history():
    rows=history();point=deepcopy(rows[0]);point.update(id='bo-v29-3class-source_0-f1',proposal_origin='source_0',adaptive_owner='source_0',native_observation_verified=True,unit_point=[.4,.4,.4,.4])
    validate_measured_history(rows+[point],'3class','source_0')
    for change in [dict(native_observation_verified=False),dict(adaptive_owner='subject_0'),dict(proposal_origin='common_outcome_independent_initial'),dict(id='bo-v29-3class-subject_0-f1')]:
        bad=dict(point,**change)
        with pytest.raises(ValueError):validate_measured_history(rows+[bad],'3class','source_0')
    with pytest.raises(ValueError):propose(rows+[point,point],'3class','source_0',pool_power=6)
