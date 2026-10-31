from copy import deepcopy
import pytest
from decision.extended import ExtendedCircuit
from tools.prepare_existing_reference_subset import same_physical,policy


def test_aliases_are_not_equivalence_without_matching_physics_and_actual_mapping():
    a=dict(id='historical-name',evidence_case='old-case',gain=8.,contrast=1.,window_ms=1000.,mapping_sha256='hash',circuit=ExtendedCircuit().to_dict())
    b={**a,'id':'new-name','evidence_case':'new-case'}
    assert same_physical(a,b)
    for key,value in [('gain',16.),('mapping_sha256','different'),('window_ms',250.)]:
        assert not same_physical(a,{**b,key:value})
    changed=deepcopy(b);changed['circuit']['tau_nmda_ms']=125.
    assert not same_physical(a,changed)
    old={'threshold_hz':20.,'gate_fraction':.75}
    assert policy(old)==policy({**old,'rule':'legacy_threshold_gate','margin_hz':None,'dwell_ms':0.})
    with pytest.raises(ValueError):policy({**old,'rule':'sustained_same_winner','dwell_ms':50.,'margin_hz':0.})
