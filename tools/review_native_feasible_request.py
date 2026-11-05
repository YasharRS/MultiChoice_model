"""Reload actual Ax/GP snapshots and audit pending requests without fitting."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from behavioral.research.goal32_native_objective import bound,bind,read
from behavioral.research import native_constrained_ax as partial,goal33_ax_search as old
from tools.propose_native_feasible_ax import acquisition_groups
from tools.kaggle_parallel_vision import write_json


def review(registration,proposal_root,template,output,review_output):
    if Path(output).exists() or Path(review_output).exists():raise FileExistsError('Preserve old requests and reviews')
    tick,cpu=time.monotonic(),time.process_time();torch.set_num_threads(1)
    reg=read(registration);data=bound(reg['data']);groups=acquisition_groups(reg);task_reviews={};proposals={}
    for task in ('3class','4class'):
        p=Path(proposal_root)/task/'proposal.json';proposal=read(p);state=bound(proposal['ax_state_binding'])
        parent=bound(reg['previous_states'][task]);partial.validate(state);partial.audit_snapshot(state)
        if proposal['search_registration']!=bind(registration) or state['parent_state']!=reg['previous_states'][task]:
            raise ValueError('Proposal has a different search/parent binding')
        if state['identity']!=parent['identity'] or [v for v in state['records'] if v['status']!='pending']!=parent['records']:
            raise ValueError('Actual prior measurements were altered')
        if (proposal['optimizer_attempts'][-1]['status']!='SUCCESS'
                or proposal['final_mll']<proposal['starting_mll']-1e-9):raise ValueError('Surrogate did not converge')
        points=[r for r in data['records'] if r['task']==task];finite=[r for r in points if r['J'] is not None]
        X=torch.tensor([r['unit_point'] for r in finite],dtype=torch.float64)
        Y=torch.tensor([[r['J']]+[r['choice_deltas'][n] for n in old.CONSTRAINTS] for r in finite],dtype=torch.float64)
        human=SingleTaskGP(X,Y,outcome_transform=Standardize(m=6));weights=proposal['human_GP_weights'];bound_weights(weights)
        human.load_state_dict(torch.load(weights['path'],weights_only=True));human.train()
        mll=ExactMarginalLogLikelihood(human.likelihood,human)
        actual_mll=float(mll(human(*human.train_inputs),human.train_targets).sum().detach())
        if abs(actual_mll-proposal['final_mll'])>1e-9:raise ValueError('Saved human GP likelihood did not replay')
        allX=torch.tensor([r['unit_point'] for r in points],dtype=torch.float64)
        allY=torch.tensor([[r['native_control_margin']] for r in points],dtype=torch.float64)
        native=SingleTaskGP(allX,allY,outcome_transform=Standardize(m=1));fit=bound(reg['native_GP'][task]);bound_weights(fit['weights'])
        native.load_state_dict(torch.load(fit['weights']['path'],weights_only=True));native.eval()
        candidates=proposal['candidates'];C=torch.tensor([r['unit_point'] for r in candidates],dtype=torch.float64)
        if C.shape!=(3,6) or not torch.isfinite(C).all() or torch.any((C<0)|(C>1)):raise ValueError('Original physical box exceeded')
        distances=torch.cdist(C,torch.cat((allX,C)))
        distances[:,-3:]+=torch.eye(3,dtype=torch.float64)*100
        if float(distances.min())<reg['minimum_unit_distance']-1e-12:raise ValueError('Duplicated/too-close actual or pending point')
        with torch.no_grad():
            posterior=native.posterior(C,observation_noise=True)
            probability=torch.distributions.Normal(0.,1.).cdf(-posterior.mean[:,0]/posterior.variance[:,0].clamp_min(1e-15).sqrt())
        policy=[g for g in groups for _ in range(g['slots'])]
        for i,(c,g) in enumerate(zip(candidates,policy)):
            if (c['objective'] is not None or c['status']!='pending' or not c['surrogate_prediction_only']
                    or not torch.isfinite(torch.tensor(c['surrogate_log_acquisition']))
                    or c['acquisition_role']!=g['role'] or c['local_radius'] not in g['radii']
                    or float((C[i]-.5).abs().max())<g.get('minimum_center_radius',0)-1e-12
                    or c['surrogate_native_feasibility_probability']<g['native_probability_floor']
                    or abs(float(probability[i])-c['surrogate_native_feasibility_probability'])>1e-10):
                raise ValueError('Prospective slot role or native predictive screen changed')
        task_reviews[task]=dict(proposal=bind(p),previous_state=reg['previous_states'][task],actual_points_preserved=len(points),
            actual_J_points=len(finite),pending_trials=[c['trial_index'] for c in candidates],minimum_pending_distance=float(distances.min()),
            saved_human_MLL_replay=actual_mll,native_probability_predictions=probability.tolist(),roles=[g['role'] for g in policy],
            native_predictions_are_not_actual_outcomes=True,all_recorded_acquisition_values_finite=True)
        proposals[task]=proposal
    request=read(template);request.update(tasks=proposals,engine_provenance=dict(method='partial_native_constrained_qLogNEI_with_explicit_local_and_global_slots',
        registration=bind(registration),actual_feedback=reg['prior_feedback'],independent_actual_score_review=reg['independent_actual_score_review'],task_reviews=task_reviews),new_native_jobs=0)
    write_json(Path(output),request)
    value=dict(status='verified',request=bind(output),tasks=task_reviews,source=bind(__file__),all_parent_measurements_preserved=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        known_warnings='Constant constraint outcomes and low-rank covariance sampling fallback/jitter remain in original proposal logs; no global optimum, native feasibility or improvement claim.',
        new_fits=0,new_submissions=0,held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    write_json(Path(review_output),value);return value


def bound_weights(spec):
    if bind(spec['path'])!=spec:raise ValueError('Saved GP weights changed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','proposal-root','template','output','review-output'):p.add_argument('--'+n,required=True,type=Path)
    a=p.parse_args();v=review(a.registration,a.proposal_root,a.template,a.output,a.review_output)
    print(json.dumps(dict(status=v['status'],tasks=list(v['tasks']),new_fits=0)))
