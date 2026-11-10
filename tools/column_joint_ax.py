"""Persisted 4D/5D native-score Ax ask/tell; no remote access or human rows."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.research.column_joint import order,parameters
from tools.kaggle_parallel_vision import write_json,state_lock

GUARDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')


def client_for(k):
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.generation_strategy.generation_node import GenerationStep
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    strategy=GenerationStrategy(nodes=[GenerationStep(generator=Generators.BOTORCH_MODULAR,num_trials=-1,
        generator_kwargs={'botorch_acqf_class':qLogNoisyExpectedImprovement},should_deduplicate=True,
        generator_gen_kwargs={'model_gen_options':{'optimizer_kwargs':dict(num_restarts=5,raw_samples=128,options=dict(maxiter=150))}})])
    client=AxClient(generation_strategy=strategy,random_seed=20261106,verbose_logging=False,enforce_sequential_optimization=False)
    bounds=[[-.09531017980432493,.09531017980432493]]*(k-1)+[[-1.,1.],list((.125,.5) if k==3 else (.5,1.25))]
    expression=' + '.join(f'u{i}' for i in range(k-1))
    client.create_experiment(parameters=[dict(name=n,type='range',value_type='float',bounds=b) for n,b in zip(order(k),bounds)],
        parameter_constraints=[expression+' <= 0.09531017980432493',expression+' >= -0.09531017980432493'],
        objectives={'J':ObjectiveProperties(minimize=True)},outcome_constraints=[g+' <= 0' for g in GUARDS],
        immutable_search_space_and_opt_config=True)
    return client


def run(state_path,action,count=6,scores=()):
    from ax.service.ax_client import AxClient
    from ax.adapter.registry import Generators
    p=Path(state_path)
    with state_lock(p):
        state=json.loads(p.read_text()) if p.exists() else None
        if action=='init':
            if state is not None:raise FileExistsError('Never reset a search history')
            k=3 if '3class' in str(p) else 4
            client=client_for(k)
            state=dict(schema='native_precontrast_column_joint_Ax_v1',task=f'{k}class',context='source_0',records=[],sobol_position=0,
                noise_policy='unknown_R1_SEM_is_None_not_zero',contract=str((p.parent.parent.parent/'registration.json').resolve()))
        else:
            client=AxClient.from_json_snapshot(state['ax_snapshot'],verbose_logging=False)
            for row in state['records']:
                if row['status']=='measured':client.experiment.trials[row['trial_index']].update_trial_data(raw_data={n:(v,None) for n,v in row['data'].items()})
        k=int(state['task'][0])
        if action=='tell':
            for path in scores:
                measured=json.loads(Path(path).read_text())
                if measured['actual_native_objective'] is not True or measured['held_human_outcomes_read']:
                    raise ValueError('Only measured ownTRAIN native scores can be told')
                row=next(r for r in state['records'] if r['evaluation_key']==measured['evaluation_key'])
                if row['status']=='measured':continue
                if measured['status']=='invalid_objective':
                    client.log_trial_failure(trial_index=row['trial_index']);row['status']='invalid_objective'
                else:
                    data=dict(J=measured['J_reg'],**measured['constraint_deltas'])
                    if not all(np.isfinite(v) for v in data.values()):raise ValueError('No fabricated failed score')
                    client.complete_trial(trial_index=row['trial_index'],raw_data={n:(float(v),None) for n,v in data.items()})
                    row.update(status='measured',data=data,measurement=str(Path(path).resolve()))
        if action=='ask':
            measured=[r for r in state['records'] if r['status']=='measured']
            ready=len(measured)>=k+1
            if ready:
                arr=np.array([[r['parameters'][n] for n in order(k)] for r in measured])
                ready=np.linalg.matrix_rank(arr-arr[0])==k+1
            for _ in range(count):
                if ready:
                    raw,index=client.get_next_trial();method='Ax_BoTorch_constrained_qLogNEI'
                else:
                    sampler=Generators.SOBOL(experiment=client.experiment,seed=20261106,init_position=state['sobol_position'])
                    raw=sampler.gen(1).arms[0].parameters;state['sobol_position']+=1
                    _,index=client.attach_trial(parameters=raw);method='Ax_Sobol_native_initialization'
                point,_=parameters(raw,k);key=fingerprint(dict(task=state['task'],context=state['context'],point=point,contract=state['contract']))
                if any(r['evaluation_key']==key for r in state['records']):raise ValueError('Duplicate pending native point')
                state['records'].append(dict(trial_index=index,parameters=point,evaluation_key=key,status='pending',method=method))
                state['ax_snapshot']=client.to_json_snapshot();write_json(p,state)
        state['ax_snapshot']=client.to_json_snapshot();write_json(p,state)
    return state


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('init','ask','tell'));a.add_argument('--state',required=True)
    a.add_argument('--count',type=int,default=6);a.add_argument('--scores',nargs='*',default=[]);x=a.parse_args()
    d=run(x.state,x.action,x.count,x.scores)
    print(json.dumps(dict(task=d['task'],records=len(d['records']),pending=sum(r['status']=='pending' for r in d['records']))))
