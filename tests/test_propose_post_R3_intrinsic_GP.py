from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from tools import propose_post_R3_intrinsic_GP as p

def old_axis():
    point=dict(parameters={"w_plus":1.6,"inhibition_scale":1.05})
    state=dict(records=[dict(point,repeat_ids=[0],point_guard_noninferiority=False)],plateau_rounds=1)
    envelope=dict(kind="paired_intrinsic_R3_confirmation",points=[point])
    return state,envelope,[dict(eligible_for_final_R10_review=False)]*3

def test_defer_only_unqualified_unconfirmed_axis_after_actual_reviews():
    s,e,reviews=old_axis()
    assert p.deferred_axis(s,e,reviews) is s["records"][0]
    for field,value in [("point_guard_noninferiority",True),("repeat_ids",[0,1,2])]:
        bad=deepcopy(s);bad["records"][0][field]=value
        with pytest.raises(ValueError):p.deferred_axis(bad,e,reviews)
    with pytest.raises(ValueError):p.deferred_axis(s,e,reviews[:1])
    with pytest.raises(ValueError):p.deferred_axis(s,e,[dict(eligible_for_final_R10_review=True)]*2)
    s["plateau_rounds"]=2
    with pytest.raises(ValueError):p.deferred_axis(s,e,reviews)

def test_actual_evidence_costs_and_stopping_state_cannot_be_rewritten():
    keys=("schema","task","scope","bridge_lock","selected_head_sha256","target_sha256",
          "registry_sha256","records","rounds","trust_radius","plateau_rounds","bridge_cost_ancestry")
    before={key:{"original":key} for key in keys}
    after=dict(deepcopy(before),next_request={"path":"new_prospective_only"},accepted=False,final_identity_locked=False)
    p.history_preserved(before,after)
    for key in keys:
        bad=deepcopy(after);bad[key]={"changed":True}
        with pytest.raises(ValueError,match="Actual history changed"):p.history_preserved(before,bad)
    for key in ("accepted","final_identity_locked"):
        bad=deepcopy(after);bad[key]=True
        with pytest.raises(ValueError):p.history_preserved(before,bad)

def test_posterior_recorder_preserves_return_values_and_restores_functions():
    mean=np.arange(12,dtype=float).reshape(2,6);cov=np.ones((6,2,2))
    posterior_value=(mean,cov,[2.]*6)
    EI=np.array([.1]);prob=np.array([.25]);acquisition_value=(EI,prob)
    bayes=SimpleNamespace(_posterior=lambda *a,**k:posterior_value,_noisy_improvement=lambda *a,**k:acquisition_value)
    original=(bayes._posterior,bayes._noisy_improvement);cache={}
    with pytest.raises(RuntimeError):
        with p.capture_posterior(bayes,cache):
            assert bayes._posterior(np.zeros((1,4)),np.zeros((1,6)),np.ones((1,6)),np.zeros((2,4)),1.) is posterior_value
            assert bayes._noisy_improvement(mean,cov,1,0,256,20261118) is acquisition_value
            raise RuntimeError("fixture exit")
    assert (bayes._posterior,bayes._noisy_improvement)==original
    np.testing.assert_array_equal(cache["posterior_mean"],mean)
    np.testing.assert_array_equal(cache["constrained_noisy_EI"],EI)
    assert not np.shares_memory(cache["posterior_mean"],mean)
    assert not np.shares_memory(cache["constrained_noisy_EI"],EI)
