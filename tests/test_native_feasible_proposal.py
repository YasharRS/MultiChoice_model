import torch
from tools.propose_native_feasible_ax import eligible_pool,supported_scipy_optimizer


def test_only_qualified_diverse_computational_candidates_are_available():
    measured=torch.tensor([[.5]*6],dtype=torch.float64)
    pool=torch.tensor([[.5]*6,[.6]*6,[.55]*6,[.4]*6],dtype=torch.float64)
    probabilities=torch.tensor([.99,.7,.9,.95])
    assert eligible_pool(pool,measured,[],probabilities,.8,.05).tolist()==[False,False,True,True]
    assert eligible_pool(pool,measured,[pool[2]],probabilities,.8,.05).tolist()==[False,False,False,True]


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
