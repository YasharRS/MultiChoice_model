"""Control silence cannot be accepted by fitting a behavioral reporting layer."""
import numpy as np
from behavioral.research.control_eligibility import preferred_response
from tools.fit_intrinsic_humans import default_case


def test_preferred_control_requires_actual_choices_in_every_population():
    items=[dict(control='preferred',preferred=c) for c in range(4) for _ in range(4)]
    good=preferred_response(items,np.array([r['preferred'] for r in items]),4)
    assert good['eligible'] and good['preferred_accuracy']==1.
    assert not preferred_response(items,np.full(16,-1),4)['eligible']
    assert not preferred_response(items,np.zeros(16,dtype=int),4)['eligible']


def test_joint_reference_profiles_readout_but_never_relabels_a_new_circuit_as_original():
    gated=dict(setting=dict(id='original-circuit-gate075',physical_candidate_id='original-circuit'))
    assert not default_case(gated) and default_case(gated,True)
    assert not default_case(dict(setting=dict(id='joint-00-gate075',physical_candidate_id='joint-00')),True)
