from copy import deepcopy
import pytest
from tools.propose_reviewed_W0_GP import bottleneck_clearance


def evidence():
    parameter={'w_plus':1.63}
    point=dict(parameters=parameter,repeat_ids=[0],point_guard_noninferiority=False)
    state=dict(plateau_rounds=2,records=[point]+[
        dict(parameters={'w_plus':1.4+i*.01},repeat_ids=[0]) for i in range(6)])
    envelope=dict(kind='paired_intrinsic_R3_confirmation',points=[dict(parameters=parameter)])
    actual=dict(status='passed',all_five_point_guards_passed=False,
        failed_guards=['choice_jsd','max_response_bias'],plateau_rounds=2,
        guard_deltas={'max_response_bias':.015})
    diagnostic=dict(required_bottleneck_review=True,changed_images=28,new_fit=False,new_neural_run=False)
    noise=dict(new_GP_R1_guard_comparison=[dict(guard='max_response_bias',
        new_GP_R1_delta=.015,delta_over_max_old_paired_SD=6.)])
    return state,envelope,actual,diagnostic,noise


def test_only_reviewed_non_noise_negative_can_be_deferred():
    args=evidence()
    assert bottleneck_clearance(*args) is args[0]['records'][0]
    assert args[0]['plateau_rounds']==2
    for change in ('qualified','already_confirmed','missing_diagnostic','noise','lost_point','reset'):
        a=deepcopy(args)
        if change=='qualified':a[0]['records'][0]['point_guard_noninferiority']=True
        elif change=='already_confirmed':a[0]['records'].append(dict(a[0]['records'][0],repeat_ids=[0,1,2]))
        elif change=='missing_diagnostic':a[3]['required_bottleneck_review']=False
        elif change=='noise':a[4]['new_GP_R1_guard_comparison'][0]['delta_over_max_old_paired_SD']=.5
        elif change=='lost_point':a[0]['records'].pop()
        elif change=='reset':a[0]['plateau_rounds']=0
        with pytest.raises(ValueError):bottleneck_clearance(*a)
