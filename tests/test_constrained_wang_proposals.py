import numpy as np
import pytest
from tools.propose_constrained_wang import propose_points,unit
from decision.extended import ExtendedCircuit
from behavioral.research.extended_plan import PARAMETER_ORDER
from behavioral.research.intrinsic_control_grid import make_plan
from tests.test_repeated_wang_plan import Capsule
from tools.collect_robust_wang import reconstruct_plan


def test_sparse_surrogate_cannot_renew_cap_or_omit_negative_native_controls():
    with pytest.raises(ValueError,match='phase cap'):propose_points({},[],[np.zeros(6)]*16)
    with pytest.raises(ValueError,match='failed native constraints'):
        propose_points({'one':(np.zeros(6),True)},[],[np.zeros(6)]*15)


def test_control_controller_keeps_registered_readout_family_and_default():
    from tools.finish_intrinsic_control_stage import derivation_flags
    assert derivation_flags({})==[]
    assert derivation_flags({'readout_thresholds_hz':[10.,15.,20.,25.,30.,35.,40.]})==['--threshold-sensitivity']
    with pytest.raises(ValueError,match='registered'):derivation_flags({'readout_thresholds_hz':[1.]})


def test_joint_proposals_keep_actual_parameter_dimensions_and_full_control_paths():
    a=unit(ExtendedCircuit().to_dict());b=unit(ExtendedCircuit(tau_nmda_ms=150.,w_plus=1.5).to_dict())
    controls={'a':(a,True),'b':(b,True),'bad':(np.zeros(6),False)}
    previous=[a,b,*np.random.default_rng(0).uniform(0,1,(13,6))]
    proposed,_=propose_points(controls,[dict(unit_point=a.tolist(),loss=.27),dict(unit_point=b.tolist(),loss=.26)],previous)
    assert len(proposed)==9
    assert all(min(np.linalg.norm(unit(c['circuit'])-p) for p in previous)>=.04 for c in proposed)
    assert all(len({c['circuit'][name] for c in proposed})>1 for name in PARAMETER_ORDER)
    values=[dict(id='reference'+str(i),circuit=c) for i,c in enumerate((ExtendedCircuit().to_dict(),ExtendedCircuit(tau_nmda_ms=150.,w_plus=1.5).to_dict(),ExtendedCircuit(tau_nmda_ms=150.).to_dict()))]+proposed
    settings=[dict(c,evidence_case='locked',gain=8.,contrast=1.,window_ms=1000.) for c in values]
    plan=make_plan(Capsule(4),'4class',settings)
    assert len(plan['batches'])==24 and plan['coverage']['native_control_paths']==480
    assert plan['coverage']['image_trials']==0 and not plan['full_human_fit_acceptance_met']
    assert reconstruct_plan(dict(native_plan=plan,tasks=['4class']),Capsule(4))==plan
