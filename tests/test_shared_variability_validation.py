from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.sensory_variability import transform
from behavioral.research.shared_variability_validation import evidence,validate_rows
from behavioral.research.shared_variability_plan import make_plan,NATIVE_SEED
from behavioral.research.case_locked_readout import row_metadata
from tools.build_shared_variability_jobs import fitting_reservation
from tests.test_shared_variability_native import inputs


@pytest.mark.parametrize('k',[3,4])
@pytest.mark.parametrize('amplitude',[.1,1.,1.5])
def test_independent_quadrature_and_inverse_distribution_replay(k,amplitude):
    classes=('cow','dog','horse') if k==3 else ('car','cow','cup','pear')
    rng=np.random.default_rng(33);raw=np.maximum(rng.normal(.5,.8,(30,k)),0);raw[5:7]=0
    item=dict(source_id=classes[0]+'/source01',noise_level=.86,repeat=0)
    for condition in ('unchanged','mean_matched','bounded_normal_per_bin','bounded_normal_per_trial'):
        spec=dict(condition=condition,relative_sigma=amplitude,seed=20261102)
        independent=evidence(raw,spec,item,f'{k}class',classes)
        actual,audit=transform(raw,condition,task=f'{k}class',class_order=classes,
            gain_hz=40.,relative_sigma=amplitude,seed=20261102,**item)
        np.testing.assert_allclose(independent,actual,atol=2e-13,rtol=1e-12)
        assert not independent[5:7].any()


def test_actual_native_paths_cannot_duplicate_or_move_to_another_replica():
    cap,candidate,specs=inputs();plan=make_plan(cap,'3class',candidate,specs[:1])
    policy=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    rows=[]
    for b in plan['batches'][3:]:
        for slot,i in enumerate(b['items']):
            if i is not None:rows.append(dict(i,phase=b['phase'],batch=b['index'],slot=slot,
                setting=b['setting'],candidate=b['setting']['id'],threshold_hz=20.,readout_gate_fraction=.25,
                native_seed=NATIVE_SEED,**row_metadata(policy),
                physical_native_path=dict(ref='account/pilot',version=1,batch=b['index'],slot=slot,seed=NATIVE_SEED)))
    assert validate_rows(rows,plan,policy)['native_data_paths']==540
    with pytest.raises(ValueError):validate_rows(rows+rows[:1],plan,policy)
    wrong=deepcopy(rows);wrong[0]['physical_native_path']['slot']=(wrong[0]['slot']+1)%20
    with pytest.raises(ValueError):validate_rows(wrong,plan,policy)
    with pytest.raises(ValueError):validate_rows(rows[:-1],plan,policy)


def test_full_bounded_fitting_and_final_confirmation_reserve_cannot_exceed_prior_budget():
    prior=dict(status='complete',independent_arithmetic_review=dict(status='verified'),
        retained_local_fit_seconds=dict(**{'3class':192.828,'4class':195.817}))
    p=fitting_reservation(prior)
    assert p['total_reserved_seconds_per_task']==180.
    prior['retained_local_fit_seconds']['3class']=179.
    with pytest.raises(ValueError):fitting_reservation(prior)
