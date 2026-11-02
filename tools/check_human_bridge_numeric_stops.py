"""Two preregistered same-objective tolerance controls; no new model promotion.

Failed original iterates were not saved; cold-start from their exact original
Ridge warm heads, retain every old failure and independently replay any result.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,json,sys,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.optimize import minimize
from behavioral.pilot.common import read,sha,write
from behavioral.research.human_spike_likelihood import loss_gradient
from tools.review_human_spike_likelihood import independent_objective


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve numerical controls; no unchanged retry')
    reg=read(registration);plan=read(reg['worker_plan']['path'])
    if sha(reg['worker_plan']['path'])!=reg['worker_plan']['sha256']:raise ValueError('Bound plan changed')
    output.mkdir(parents=True);f=plan['features']
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);prior=np.load(f['prior']['path'],allow_pickle=False)
    lengths=np.array(f['lengths_s']);records=[];started=time.monotonic()
    for spec in reg['cells']:
        ctx=next(c for c in plan['contexts'] if c['name']==spec['context'])
        if any(sha(ctx[key]['path'])!=ctx[key]['sha256'] for key in ('targets','warm_model')):raise ValueError('OwnTRAIN or warm head changed')
        with np.load(ctx['targets']['path'],allow_pickle=False) as z:counts=z['inner_train'][spec['inner_fold']].copy()
        with np.load(ctx['warm_model']['path'],allow_pickle=False) as z:warm=z['inner_weights'][spec['inner_fold'],2].copy()
        ids=np.flatnonzero(counts.sum(1)>0);x=np.asarray(phi[ids]);c=counts[ids]/counts.sum()
        first,_=loss_gradient(warm,x,c,prior,.01,lengths);tick=time.monotonic();calls=0
        def objective(flat):
            nonlocal calls
            if time.monotonic()-tick>30:raise TimeoutError('30second tolerance-control watchdog')
            calls+=1;v,g=loss_gradient(flat,x,c,prior,.01,lengths);return v,g.ravel()
        record=dict(context=spec['context'],inner_fold=spec['inner_fold'],alpha=.01,
            original_failure=spec,held_evaluation_performed=False)
        try:
            result=minimize(objective,warm.ravel(),jac=True,method='L-BFGS-B',options=reg['optimizer_options'])
            w=result.x.reshape(prior.shape);v,g=loss_gradient(w,x,c,prior,.01,lengths);norm=float(np.abs(g).max())
            valid=bool(result.success and np.isfinite(w).all() and np.isfinite(v) and v<=first+1e-12 and norm<=1e-4)
            replay,gradient,_=independent_objective(w,phi,counts,prior,.01,lengths)
            np.testing.assert_allclose([v,norm],[replay,gradient],atol=1e-10,rtol=1e-8)
            record.update(status='converged' if valid else 'invalid_nonconverged_or_worse',solver_success=bool(result.success),
                loss=v,initial_loss=first,gradient_inf=norm,message=str(result.message),iterations=int(result.nit),
                independent_objective_replay=True)
            path=output/(spec['context']+'_inner'+str(spec['inner_fold'])+'_weight.npy');np.save(path,w)
            record['weights']=dict(path=str(path),sha256=sha(path),valid_fitted_model=valid)
        except TimeoutError as exc:record.update(status='deadline',error=str(exc))
        record.update(process_seconds=time.monotonic()-tick,evaluations=calls)
        records.append(record);write(output/'progress.json',dict(status='running',records=records))
        print(json.dumps({k:record[k] for k in ('context','inner_fold','status','process_seconds')}),flush=True)
    old=read(reg['original_ledger']['path'])
    total=sum(r['process_seconds'] for r in records)
    report=dict(schema='human_bridge_same_objective_numeric_controls_v1',status='complete',registration_sha256=sha(registration),
        records=records,new_process_seconds={'3class':0.,'4class':total},prior_ledger=reg['original_ledger'],
        all_prior_costs_retained=True,local_numerical_cap_seconds_per_task=None,
        acceptance_gradient_inf=1e-4,source_gate_passed=False,maximum_possible_source_gates_after_repair=1,
        required_source_gates=3,final_context_heads_fit=False,native_promotion_allowed=False,
        no_change_to_completed_producer_results=True,held_evaluation_performed=False,
        conclusion='Numerical tolerance control cannot qualify the four-class pipeline; remaining valid contexts fail the scientific improvement gate.',
        wall_seconds=time.monotonic()-started,human_fit_accepted=False,goal_complete=False,source_sha256=sha(__file__))
    write(output/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],new_process_seconds=r['new_process_seconds'],native_promotion_allowed=False)))
