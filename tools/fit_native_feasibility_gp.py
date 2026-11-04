"""Fit an auxiliary BoTorch native-control surrogate, not a human-fit score.

All observations are replayed native controls. Predictions include inferred
observation noise and remain uncertain approximations, never native results.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import bind,bound,read,sha


def training_rows(data,task,expected):
    rows=[r for r in data['records'] if r['task']==task]
    if (type(expected) is not int or expected<6 or len(rows)!=expected
            or len({r['parameter_key'] for r in rows})!=expected):
        raise ValueError('Registered number of distinct measured native points required')
    return rows


def fit(registration,task,output):
    from behavioral.research.goal33_ax_search import environment
    environment()
    import torch
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.optim.fit import fit_gpytorch_mll_scipy
    cpu,tick=time.process_time(),time.monotonic()
    reg=read(registration)
    if reg['schema']!='registered_native_feasibility_surrogate_v1':raise ValueError('Registration required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered source changed')
    data=bound(reg['data']);requests=bound(reg['unsubmitted_requests']) if reg.get('unsubmitted_requests') else None
    if data['status']!='verified':raise ValueError('Independent raw-control replay required')
    rows=training_rows(data,task,reg.get('expected_points_per_task',6))
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve previous model attempts')
    output.mkdir(parents=True)
    torch.manual_seed(reg['seed']);torch.set_num_threads(1)
    X=torch.tensor([r['unit_point'] for r in rows],dtype=torch.float64)
    Y=torch.tensor([[r['native_control_margin']] for r in rows],dtype=torch.float64)
    model=SingleTaskGP(X,Y,outcome_transform=Standardize(m=1))
    mll=ExactMarginalLogLikelihood(model.likelihood,model)
    starting_mll=float(mll(model(*model.train_inputs),model.train_targets).detach())
    attempts=[]
    def optimizer(mll,**kwargs):
        v=fit_gpytorch_mll_scipy(mll,**kwargs)
        attempts.append(dict(status=v.status.name,steps=v.step,fval=v.fval,runtime=v.runtime,message=v.message))
        (output/'optimizer_attempts.json').write_text(json.dumps(attempts,indent=2)+'\n',encoding='utf-8')
        return v
    # No fixed zero SEM or invented behavioral J is supplied.
    try:
        fit_gpytorch_mll(mll,optimizer=optimizer,max_attempts=2,
            optimizer_kwargs={'options':{'maxiter':reg['maxiter']},'timeout_sec':reg['watchdog_seconds']})
        model.train()
        final_mll=float(mll(model(*model.train_inputs),model.train_targets).detach())
        if not attempts or attempts[-1]['status']!='SUCCESS' or not torch.isfinite(torch.tensor(final_mll)) or final_mll<starting_mll-1e-9:
            raise ValueError('Auxiliary GP did not converge without worsening marginal likelihood')
    except Exception as exc:
        (output/'failure.json').write_text(json.dumps(dict(status='invalid_GP_fit',error=type(exc).__name__,
            attempts=attempts,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick),indent=2)+'\n')
        raise
    pending=requests['tasks'][task]['candidates'] if requests else []
    points=[dict(parameter_key=r['parameter_key'],unit_point=r['unit_point'],scope='measured_native',
                 actual_native_eligible=r['control_eligible']) for r in rows]
    points.extend(dict(parameter_key=r['parameter_key'],unit_point=r['unit_point'],scope='unsubmitted_candidate',
                       actual_native_eligible=None) for r in pending)
    model.eval()
    with torch.no_grad():
        post=model.posterior(torch.tensor([r['unit_point'] for r in points],dtype=torch.float64),observation_noise=True)
        mean=post.mean[:,0];sd=post.variance[:,0].clamp_min(1e-15).sqrt()
        p=torch.distributions.Normal(torch.tensor(0.),torch.tensor(1.)).cdf(-mean/sd)
    if not torch.isfinite(mean).all() or not torch.isfinite(sd).all():raise ValueError('Nonfinite auxiliary GP')
    for i,r in enumerate(points):r.update(predicted_control_margin=float(mean[i]),predictive_sd=float(sd[i]),
        approximate_probability_native_eligible=float(p[i]),surrogate_prediction_only=True)
    weights=output/'GP_state.pt';torch.save(model.state_dict(),weights)
    result=dict(schema='auxiliary_native_control_GP_v1',status='fitted_not_a_native_validation',task=task,
        registration=bind(registration),training_data=reg['data'],native_training_points=len(rows),
        native_failed_points_included=sum(not r['control_eligible'] for r in rows),
        behavioral_J_used=False,failed_points_assigned_J=False,learned_noise=model.likelihood.noise.detach().tolist(),
        starting_marginal_log_likelihood=starting_mll,final_marginal_log_likelihood=final_mll,optimizer_attempts=attempts,
        predictions=points,weights=bind(weights),actual_new_neural_paths=0,new_remote_submissions=0,
        model_role='Auxiliary acquisition constraint; final actual native gates unchanged. Full J/choice acquisition integration still required.',
        approximate_Gaussian_margin_likelihood_not_calibrated_success_probability=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registration',type=Path,required=True);p.add_argument('--task',choices=('3class','4class'),required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();v=fit(a.registration,a.task,a.output)
    print(json.dumps({k:v[k] for k in ('status','task','native_training_points','native_failed_points_included','actual_process_seconds')}))
