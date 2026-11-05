"""Ax trial management with partial-observation, native-constrained BoTorch BO.

No failed circuit gets a made-up J. Six human metrics use only valid-J points;
the native-control GP uses every replayed physical point. No held outcomes or
new simulations are read/created. Proposals are pending, never results.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse
from copy import deepcopy
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research import goal33_ax_search as old
from behavioral.research import native_constrained_ax as partial
from behavioral.research.goal32_native_objective import bound,read,bind,sha


def supported_scipy_optimizer(mll,**kwargs):
    from botorch.optim.fit import fit_gpytorch_mll_scipy
    from botorch.optim.closures.model_closures import get_loss_closure_with_grads
    parameters={n:p for n,p in mll.named_parameters() if p.requires_grad}
    # Dispatcher supplies closure=None; replace it rather than passing twice.
    kwargs.pop('closure',None)
    closure=get_loss_closure_with_grads(mll,parameters=parameters)
    return fit_gpytorch_mll_scipy(mll,parameters=parameters,closure=closure,**kwargs)


def eligible_pool(points, measured, selected, probabilities, floor, distance, minimum_center_radius=0.):
    import torch
    mask=probabilities>=floor
    prior=measured if not selected else torch.cat([measured,torch.stack(selected)])
    return (mask & (torch.cdist(points,prior).min(-1).values>=distance)
        & ((points-.5).abs().amax(-1)>=minimum_center_radius))


def acquisition_groups(reg):
    """Explicit slot roles; legacy registrations keep their exact local policy."""
    import math
    groups=reg.get('slot_groups')
    if groups is None:
        groups=[dict(slots=3,radii=reg['local_radii'],native_probability_floor=reg['native_probability_floor'],role='local')]
    if (not isinstance(groups,list) or sum(g.get('slots',0) for g in groups)!=3
            or any(type(g.get('slots')) is not int or g['slots']<=0
                or not g.get('role') or not g.get('radii')
                or not all(math.isfinite(r) and 0<r<=.5 for r in g['radii'])
                or not 0<=g.get('minimum_center_radius',0)<max(g['radii'])
                or not math.isfinite(g.get('native_probability_floor',float('nan')))
                or not 0<g['native_probability_floor']<=1 for g in groups)):
        raise ValueError('Exactly three bounded, prospectively declared acquisition slots required')
    return groups


def prior_reservations(state, reg, task):
    """Migrate legacy unsent reservations once; later forks require resolution."""
    pending=[r for r in state['records'] if r['status']=='pending']
    if state['schema']==old.SCHEMA:
        old.validate(state)
        previous_requests=bound(reg['unsubmitted_requests'])
        if {r['parameter_key'] for r in pending}!={r['parameter_key'] for r in previous_requests['tasks'][task]['candidates']}:
            raise ValueError('Reconcile all unsubmitted old reservations before proposing')
    else:
        partial.validate(state);partial.audit_snapshot(state)
        if pending:raise ValueError('Resolve actual pending native trials before another fork proposal')
        feedback=bound(reg['prior_feedback'])
        if (feedback['status']!='actual_results_imported_no_new_ask'
                or feedback['tasks'][task]['state']!=reg['previous_states'][task]
                or feedback['partial_native_data']!=reg['data']):
            raise ValueError('New proposals require exact completed feedback and matching partial data')
    return pending


def propose(registration,task,output):
    cpu,tick=time.process_time(),time.monotonic()
    reg=read(registration)
    if reg['schema']!='registered_native_constrained_Ax_proposal_v1':raise ValueError('Prospective search policy required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered implementation changed')
    environment=old.environment()
    import torch
    from botorch.models import SingleTaskGP,ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from botorch.optim.fit import fit_gpytorch_mll_scipy
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler
    torch.set_num_threads(1);torch.manual_seed(reg['seed'])
    data=bound(reg['data']);state=bound(reg['previous_states'][task])
    pending=prior_reservations(state,reg,task)
    if state['identity']['objective_sha256']!=reg['analysis_registration']['sha256']:
        raise ValueError('Behavioral objective identity changed')
    rows=[r for r in data['records'] if r['task']==task]
    if {r['parameter_key'] for r in rows}!={r['parameter_key'] for r in state['records'] if r['status']!='pending'}:
        raise ValueError('Every actual prior point must remain in the new search')
    records={r['parameter_key']:r for r in state['records'] if r['status']!='pending'}
    for row in rows:
        actual=records[row['parameter_key']]
        if (actual['measurement']!=row['actual_score'] or actual['unit_point']!=row['unit_point']
                or actual['objective']!=row['J']
                or (row['J'] is not None and actual['constraints']!=row['choice_deltas'])):
            raise ValueError('Partial observations differ from the actual Ax ledger receipts')
    good=[r for r in rows if r['J'] is not None]
    X=torch.tensor([r['unit_point'] for r in good],dtype=torch.float64)
    Y=torch.tensor([[r['J']]+[r['choice_deltas'][n] for n in old.CONSTRAINTS] for r in good],dtype=torch.float64)
    allX=torch.tensor([r['unit_point'] for r in rows],dtype=torch.float64)
    nativeY=torch.tensor([[r['native_control_margin']] for r in rows],dtype=torch.float64)
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve prior proposals and partial attempts')
    output.mkdir(parents=True)
    human=SingleTaskGP(X,Y,outcome_transform=Standardize(m=6))
    mll=ExactMarginalLogLikelihood(human.likelihood,human)
    start=float(mll(human(*human.train_inputs),human.train_targets).sum().detach())
    attempts=[]
    def optimizer(mll,**kwargs):
        # An explicit summed closure uses the ordinary SciPy implementation.
        # BoTorch's automatic batched-independent path ignores timeout_sec and
        # emits a warning that its fit dispatcher treats as a failed attempt.
        v=supported_scipy_optimizer(mll,**kwargs)
        attempts.append(dict(status=v.status.name,fval=v.fval,steps=v.step,runtime=v.runtime,message=v.message))
        (output/'optimizer_attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
        return v
    try:
        fit_gpytorch_mll(mll,optimizer=optimizer,max_attempts=2,
            optimizer_kwargs={'options':{'maxiter':reg.get('surrogate_maxiter_by_task',{}).get(task,reg.get('surrogate_maxiter',500))},'timeout_sec':120.})
        human.train();final=float(mll(human(*human.train_inputs),human.train_targets).sum().detach())
        if attempts[-1]['status']!='SUCCESS' or not torch.isfinite(torch.tensor(final)) or final<start-1e-9:
            raise ValueError('Behavioral surrogate did not converge without worsening its likelihood')
        native=SingleTaskGP(allX,nativeY,outcome_transform=Standardize(m=1))
        native_fit=bound(reg['native_GP'][task]);weight=native_fit['weights'];
        if (native_fit['training_data']!=reg['data'] or native_fit['native_training_points']!=len(rows)
                or native_fit['task']!=task):raise ValueError('Native GP trained on different observations')
        if sha(weight['path'])!=weight['sha256']:raise ValueError('Native GP weights changed')
        native.load_state_dict(torch.load(weight['path'],weights_only=True));native.eval();human.eval()
        model=ModelListGP(human,native);model.eval()
        selected=[];candidates=[];pools=[]
        target=0
        for group in acquisition_groups(reg):
            target+=group['slots'];floor=group['native_probability_floor']
            for radius in group['radii']:
                u=torch.quasirandom.SobolEngine(6,scramble=True,seed=reg['seed']+int(task[0])).draw(reg['pool_size']).double()
                pool=.5+(u-.5)*2*radius
                with torch.no_grad():
                    posterior=native.posterior(pool,observation_noise=True)
                    sd=posterior.variance[:,0].clamp_min(1e-15).sqrt()
                    probability=torch.distributions.Normal(0.,1.).cdf(-posterior.mean[:,0]/sd)
                pools.append(dict(radius=radius,role=group['role'],native_probability_floor=floor,
                    computational_points=len(pool),native_probability_qualified=int((probability>=floor).sum())))
                for slot in range(len(selected),target):
                    mask=eligible_pool(pool,allX,selected,probability,floor,reg['minimum_unit_distance'],group.get('minimum_center_radius',0.))
                    if not mask.any():break
                    options=pool[mask];p_options=probability[mask]
                    acquisition=qLogNoisyExpectedImprovement(model=model,X_baseline=X,
                        X_pending=torch.stack(selected) if selected else None,
                        sampler=SobolQMCNormalSampler(torch.Size([reg['MC_samples']]),seed=reg['seed']),
                        objective=GenericMCObjective(lambda samples,X=None:-samples[...,0]),
                        constraints=[lambda samples,i=i:samples[...,i] for i in range(1,7)],
                        prune_baseline=False)
                    with torch.no_grad():
                        values=torch.cat([acquisition(chunk[:,None,:]) for chunk in options.split(32)])
                    if not torch.isfinite(values).all():raise ValueError('Nonfinite acquisition values')
                    index=int(values.argmax());point=options[index].clone();selected.append(point)
                    candidates.append(dict(unit_point=point.tolist(),method='Ax_BoTorch_qLogNEI_partial_native_constraint',
                        surrogate_log_acquisition=float(values[index]),surrogate_native_feasibility_probability=float(p_options[index]),
                        local_radius=radius,acquisition_role=group['role'],proposal_native_probability_floor=floor,
                        minimum_center_radius=group.get('minimum_center_radius',0.),
                        objective=None,status='pending',surrogate_prediction_only=True))
                if len(selected)==target:break
            if len(selected)!=target:raise ValueError('Registered slot role has no qualified diverse candidate')
        if len(selected)!=3:raise ValueError('No three diverse qualified proposals; review without any remote submission')
        client=old._restore(state)
        withdrawn=deepcopy(state.get('withdrawn_unsubmitted_trials',[]))
        for row in pending:
            client.abandon_trial(row['trial_index'],reason='Unsubmitted request superseded by registered native-feasibility-aware search')
            withdrawn.append(dict(row,withdrawn_without_neural_execution=True))
        new=deepcopy(state);new['records']=[r for r in new['records'] if r['status']!='pending']
        for row in candidates:
            parameter=old._physical(row['unit_point']);_,trial=client.attach_trial(parameters=parameter)
            key=old.key(task,'source_0',row['unit_point'])
            row.update(trial_index=trial,parameter_key=key,evaluation_key=old.fingerprint(dict(identity_sha256=state['identity_sha256'],parameter_key=key)))
            new['records'].append(deepcopy(row))
        new.update(schema='goal33_native_feasibility_constrained_Ax_state_v1',ax_snapshot=client.to_json_snapshot(),
            search_registration=bind(registration),withdrawn_unsubmitted_trials=withdrawn,parent_state=reg['previous_states'][task])
        partial.validate(new)
        weights=output/'human_GP_state.pt';torch.save(human.state_dict(),weights)
        state_path=output/'state.json';state_path.write_text(json.dumps(new,indent=2,allow_nan=False)+'\n')
        history=output/'history.json';history.write_text(json.dumps(dict(identity=new['identity'],identity_sha256=new['identity_sha256'],records=new['records']),indent=2,allow_nan=False)+'\n')
        result=dict(status='pending_actual_native_measurements',task=task,context='source_0',identity=new['identity'],
            identity_sha256=new['identity_sha256'],ax_state_binding=bind(state_path),history_binding=bind(history),
            candidates=candidates,search_registration=bind(registration),
            partial_training_support=dict(J_and_human_constraints=len(good),native_control=len(rows)),
            failed_J_imputed=False,inferred_noise_not_zero=True,observed_J_only_baseline=True,
            optimizer_attempts=attempts,starting_mll=start,final_mll=final,computational_candidate_pools=pools,
            environment=environment,human_GP_weights=bind(weights),withdrawn_unsubmitted_trials=withdrawn,
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            actual_new_neural_paths=0,new_native_jobs=0,goal_complete=False)
        (output/'proposal.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return result
    except Exception as exc:
        (output/'failure.json').write_text(json.dumps(dict(status='invalid_proposal_not_submitted',error=repr(exc),
            attempts=attempts,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick),indent=2)+'\n')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=propose(a.registration,a.task,a.output)
    print(json.dumps({k:v[k] for k in ('status','task','partial_training_support','actual_process_seconds')}))
