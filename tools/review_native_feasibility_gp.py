"""Independently replay the saved native-control GP; never refit it."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import bind,bound,read


def review(fit_path,output):
    cpu,tick=time.process_time(),time.monotonic()
    from behavioral.research.goal33_ax_search import environment
    environment()
    import torch
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    torch.set_num_threads(1)
    fit=read(fit_path);reg=bound(fit['registration']);data=bound(fit['training_data'])
    if (fit['status']!='fitted_not_a_native_validation' or fit['behavioral_J_used']
            or fit['failed_points_assigned_J'] or fit['training_data']!=reg['data']
            or fit['optimizer_attempts'][-1]['status']!='SUCCESS'):
        raise ValueError('Only genuine converged partial-control GP fits may be reviewed')
    rows=[r for r in data['records'] if r['task']==fit['task']]
    if len(rows)!=fit['native_training_points']:raise ValueError('Actual native training support changed')
    X=torch.tensor([r['unit_point'] for r in rows],dtype=torch.float64)
    Y=torch.tensor([[r['native_control_margin']] for r in rows],dtype=torch.float64)
    model=SingleTaskGP(X,Y,outcome_transform=Standardize(m=1))
    weights=fit['weights'];bound_weights=Path(weights['path'])
    from behavioral.research.goal32_native_objective import sha
    if sha(bound_weights)!=weights['sha256']:raise ValueError('Saved GP weights changed')
    model.load_state_dict(torch.load(bound_weights,weights_only=True));model.train()
    mll=ExactMarginalLogLikelihood(model.likelihood,model)
    final=float(mll(model(*model.train_inputs),model.train_targets).detach())
    if (not torch.isfinite(torch.tensor(final)) or abs(final-fit['final_marginal_log_likelihood'])>1e-9
            or final<fit['starting_marginal_log_likelihood']-1e-9):
        raise ValueError('GP likelihood is nonfinite, worsened or differs from the saved fit')
    points=fit['predictions'];model.eval()
    with torch.no_grad():
        posterior=model.posterior(torch.tensor([r['unit_point'] for r in points],dtype=torch.float64),observation_noise=True)
        mean=posterior.mean[:,0];sd=posterior.variance[:,0].clamp_min(1e-15).sqrt()
        probability=torch.distributions.Normal(0.,1.).cdf(-mean/sd)
    largest=0.
    for i,row in enumerate(points):
        for name,actual in [('predicted_control_margin',mean[i]),('predictive_sd',sd[i]),
                            ('approximate_probability_native_eligible',probability[i])]:
            error=abs(float(actual)-row[name]);largest=max(largest,error)
            if not torch.isfinite(actual) or error>1e-10:raise ValueError('Saved native GP predictions differ')
    if Path(output).exists():raise FileExistsError('Preserve each independent GP review')
    result=dict(status='independently_replayed_native_control_GP',fit=bind(fit_path),
        native_training_points=len(rows),native_failed_points_included=sum(not r['control_eligible'] for r in rows),
        replayed_predictions=len(points),maximum_absolute_prediction_difference=largest,
        new_fits=0,new_native_paths=0,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,acceptance_changed=False,human_fit_accepted=False,goal_complete=False)
    Path(output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();v=review(a.fit,a.output)
    print(json.dumps(v))
