import torch
from tools.propose_native_feasible_ax import eligible_pool,supported_scipy_optimizer,acquisition_groups
import pytest


def test_slot_roles_preserve_legacy_policy_and_keep_exploration_explicit():
    legacy=dict(local_radii=[.12,.08,.04],native_probability_floor=.8)
    assert acquisition_groups(legacy)==[dict(slots=3,radii=[.12,.08,.04],native_probability_floor=.8,role='local')]
    groups=[dict(slots=2,radii=[.12],native_probability_floor=.8,role='local'),
            dict(slots=1,radii=[.5],native_probability_floor=.5,role='full_registered_domain')]
    assert acquisition_groups(dict(slot_groups=groups))==groups
    with pytest.raises(ValueError,match='three bounded'):
        acquisition_groups(dict(slot_groups=[dict(slots=3,radii=[.6],native_probability_floor=.8,role='bad')]))


def test_only_qualified_diverse_computational_candidates_are_available():
    measured=torch.tensor([[.5]*6],dtype=torch.float64)
    pool=torch.tensor([[.5]*6,[.6]*6,[.55]*6,[.4]*6],dtype=torch.float64)
    probabilities=torch.tensor([.99,.7,.9,.95])
    assert eligible_pool(pool,measured,[],probabilities,.8,.05).tolist()==[False,False,True,True]
    assert eligible_pool(pool,measured,[pool[2]],probabilities,.8,.05).tolist()==[False,False,False,True]


def test_global_slot_must_actually_leave_the_registered_local_box():
    center=torch.full((1,6),.5,dtype=torch.float64)
    pool=torch.tensor([[.6]*6,[.7]*6,[.9]*6],dtype=torch.float64)
    p=torch.tensor([.99,.8,.4])
    assert eligible_pool(pool,center,[],p,.5,.05,.18).tolist()==[False,True,False]


def test_real_batched_GP_dispatch_supports_timeout_and_single_closure():
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    torch.set_num_threads(1);torch.manual_seed(0)
    X=torch.rand(6,6,dtype=torch.float64)
    Y=torch.cat([X[:,:4],torch.zeros(6,2,dtype=torch.float64)],dim=1)
    model=SingleTaskGP(X,Y,outcome_transform=Standardize(m=6))
    mll=ExactMarginalLogLikelihood(model.likelihood,model)
    fit_gpytorch_mll(mll,optimizer=supported_scipy_optimizer,max_attempts=1,
        optimizer_kwargs={'options':{'maxiter':500},'timeout_sec':30})
    assert torch.isfinite(model.likelihood.noise).all()
