"""Fresh three-dimensional Ax state for one fixed supervised transfer family.

Only an explicitly certified equivalent identity baseline may reuse an old
measurement. Other legacy points are never imported. R1 SEM stays unknown.
"""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
from behavioral.pilot.common import fingerprint
from behavioral.research.goal33_ax_search import environment,bind,_score_data
from behavioral.research.class_shared_coupling_plan import key as native_key
from bridge.class_shared_coupling_capsule import mapping_identity,parameters,ORDER

BOUNDS=np.array([[0.,1.],[.5,1.25],[-.5,.5]])
IDENTITY=dict(mix=0.,gain=1.,temporal_tilt=0.)
SCHEMA='goal33_class_shared_persisted_Ax_v33'
CONFIG=dict(seed=0,minimum_model_observations=4,minimum_unit_distance=.05,
    acquisition_num_restarts=5,acquisition_raw_samples=128,acquisition_maxiter=100,
    noise_policy='unknown_R1_SEM_inferred_not_zero',maximum_parallel_candidates=3)


def point(template,value):
    p=parameters(value);m=deepcopy(template);m['parameters']=p;m['mapping_sha256']=mapping_identity(m)
    return native_key(SimpleNamespace(manifest=m)),m['mapping_sha256']


def unit(value):
    p=parameters(value)
    return ((np.array([p[n] for n in ORDER])-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])).tolist()


def _client(config):
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.generation_strategy.generation_node import GenerationStep
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from behavioral.research.population_gain_fit import GUARDS
    strategy=GenerationStrategy(nodes=[GenerationStep(generator=Generators.BOTORCH_MODULAR,num_trials=-1,
        generator_kwargs={'botorch_acqf_class':qLogNoisyExpectedImprovement},
        generator_gen_kwargs={'model_gen_options':{'optimizer_kwargs':dict(
            num_restarts=config['acquisition_num_restarts'],raw_samples=config['acquisition_raw_samples'],
            options=dict(maxiter=config['acquisition_maxiter']))}},should_deduplicate=True)])
    client=AxClient(generation_strategy=strategy,random_seed=config['seed'],verbose_logging=False,
                    enforce_sequential_optimization=False)
    client.create_experiment(parameters=[dict(name=n,type='range',value_type='float',bounds=[float(x) for x in b])
        for n,b in zip(ORDER,BOUNDS)],objectives={'J':ObjectiveProperties(minimize=True)},
        outcome_constraints=[name+' <= 0' for name in GUARDS],immutable_search_space_and_opt_config=True)
    return client


def _restore(state):
    from ax.service.ax_client import AxClient
    client=AxClient.from_json_snapshot(deepcopy(state['ax_snapshot']),verbose_logging=False)
    # Ax1.3.1 encodes DataFrames through pandas' ten-decimal JSON default.
    # Reattach only the SAME actually observed rows from our exact ledger via
    # the public API. No new observation, variance, fit or fantasy is created.
    for r in state['records']:
        if r['status'] not in ('valid','measured_infeasible'):continue
        values=dict(J=r['objective'],**r['constraints'])
        data={n:(float(v),r['data_SEM'][n]) for n,v in values.items()}
        client.experiment.trials[r['trial_index']].update_trial_data(raw_data=data)
    return client


def finish(state,client,parent=None):
    state['ax_snapshot']=client.to_json_snapshot();state['ax_snapshot_sha256']=fingerprint(state['ax_snapshot'])
    state['parent_snapshot_sha256']=None if parent is None else fingerprint(parent)
    validate(state);return state


def validate(state):
    contract={n:state[n] for n in ('task','context','template','registration','config')}
    if (state['schema']!=SCHEMA or state['identity_sha256']!=fingerprint(contract)
            or state['task'] not in ('3class','4class') or state['context']!='source_0'
            or state['config']!=CONFIG or state['template']['task']!=state['task']
            or state['template']['parameters']!=IDENTITY
            or state['ax_snapshot_sha256']!=fingerprint(state['ax_snapshot'])):
        raise ValueError('New fixed transfer-family/Ax snapshot identity changed')
    seen=set();trials=set()
    for r in state['records']:
        key,mapping=point(state['template'],r['parameters'])
        if (r['parameter_key']!=key or r['effective_mapping_sha256']!=mapping
                or r['unit_point']!=unit(r['parameters']) or key in seen or r['trial_index'] in trials
                or r['status'] not in ('pending','valid','measured_infeasible','invalid_objective','native_control_infeasible','technical_failure')):
            raise ValueError('Duplicate or foreign transfer point')
        seen.add(key);trials.add(r['trial_index'])
        if r['status'] in ('valid','measured_infeasible'):
            from behavioral.research.population_gain_fit import GUARDS
            if (not np.isfinite(r['objective']) or r['objective']<0 or set(r['constraints'])!=set(GUARDS)
                    or set(r['data_SEM'])!={'J',*GUARDS} or any(v is not None for v in r['data_SEM'].values())
                    or not np.isfinite(list(r['constraints'].values())).all()):
                raise ValueError('Actual finite metrics and unknown R1 SEM required')
    return contract


def rank(rows):
    values=[r['unit_point'] for r in rows if r['status'] in ('valid','measured_infeasible','pending')]
    return int(np.linalg.matrix_rank(np.array(values)-np.array(unit(IDENTITY)),tol=1e-8)) if values else 0


def bootstrap(task,template,registration,certificate,baseline):
    """One actual cached identity only, under a separately replayed certificate."""
    environment()
    if (baseline['status']!='valid' or baseline['task']!=task or baseline['context']!='source_0'
            or not baseline['actual_native_objective'] or baseline['held_human_outcomes_read']
            or not baseline['native_controls_eligible'] or not baseline['independent_observer_replay_passed']
            or not baseline['all_required_mean_groups_predicted']):
        raise ValueError('Only a real valid ownTRAIN parent can supply identity data')
    if (certificate['status']!='independently_verified_equivalent_identity_baseline'
            or certificate['template_sha256']!=fingerprint(template)
            or certificate['registration']!=registration or certificate['task']!=task
            or certificate['original_TRAIN_signature']!=template['TRAIN_signature']
            or baseline['actual_output_head_sha256']!=template['parent']['mapping_sha256']
            or baseline['noise_variance'] is not None
            or bind(certificate['parent_measurement']['path'])!=certificate['parent_measurement']
            or json.loads(Path(certificate['parent_measurement']['path']).read_text(encoding='utf-8-sig'))!=baseline):
        raise ValueError('Explicit input/physics/observer-equivalence certificate required')
    client=_client(CONFIG);_,trial=client.attach_trial(parameters=IDENTITY)
    data=_score_data(baseline)
    if data is None or any(v[0]>0 for n,v in data.items() if n!='J'):
        raise ValueError('Identity must be an actual feasible native measurement')
    client.complete_trial(trial_index=trial,raw_data=data)
    k,mapping=point(template,IDENTITY)
    contract=dict(task=task,context='source_0',template=deepcopy(template),registration=registration,config=deepcopy(CONFIG))
    s=dict(schema=SCHEMA,**contract,identity_sha256=fingerprint(contract),engine=environment(),
        records=[dict(trial_index=trial,parameters=deepcopy(IDENTITY),unit_point=unit(IDENTITY),parameter_key=k,
            effective_mapping_sha256=mapping,status='valid',objective=baseline['objective'],
            constraints=baseline['choice_guard_deltas'],data_SEM={n:v[1] for n,v in data.items()},
            measurement=certificate['parent_measurement'],kind='equivalent_cached_native_identity_not_a_new_simulation')],
        baseline_certificate=deepcopy(certificate),events=[dict(kind='reuse_equivalent_actual_native_identity',new_native_paths=0)],
        sobol_position=0,new_native_jobs=0,human_fit_accepted=False,goal_complete=False)
    return finish(s,client)


def ask(state,count=3,on_model=None,on_progress=None):
    validate(state);environment()
    if type(count) is not int or not 1<=count<=3 or any(r['status']=='pending' for r in state['records']):
        raise ValueError('Resolve all pending requests before another finite batch')
    if not any(r['parameters']==IDENTITY and r['status']=='valid' for r in state['records']):
        raise ValueError('A certified identity baseline is required')
    out=deepcopy(state);client=_restore(state);requests=[];rejected=[]
    completed=[r for r in state['records'] if r['status'] in ('valid','measured_infeasible')]
    model_ready=len(completed)>=CONFIG['minimum_model_observations'] and rank(completed)==3
    from ax.adapter.registry import Generators
    for slot in range(count):
        for attempt in range(64):
            if model_ready:
                raw,trial=client.get_next_trial();method='Ax_BoTorch_qLogNEI_actual_native_constraints'
            else:
                sampler=Generators.SOBOL(experiment=client.experiment,seed=CONFIG['seed'],init_position=out['sobol_position'])
                raw=sampler.gen(1).arms[0].parameters;out['sobol_position']+=1;trial=None
                method='Ax_Sobol_three_dimensional_independent_initialization'
            p=parameters(raw);u=unit(p);k,mapping=point(out['template'],p)
            distance=min(np.linalg.norm(np.asarray(u)-r['unit_point']) for r in out['records'])
            before=rank(out['records']);after=rank(out['records']+[dict(unit_point=u,status='pending')])
            reason='duplicate_or_near_existing' if distance<CONFIG['minimum_unit_distance'] else None
            if reason is None and not model_ready and before<3 and after<=before:reason='not_independent_direction'
            if reason:
                if trial is not None:client.abandon_trial(trial_index=trial,reason=reason)
                rejected.append(dict(parameters=p,reason=reason));continue
            if trial is None:_,trial=client.attach_trial(parameters=p)
            row=dict(trial_index=trial,parameters=p,unit_point=u,parameter_key=k,effective_mapping_sha256=mapping,
                evaluation_key=fingerprint(dict(identity_sha256=out['identity_sha256'],parameter_key=k)),status='pending',
                method=method,objective=None,rank_before=before,rank_after=after)
            out['records'].append(row)
            if on_model is not None and model_ready:row['GP_trace']=on_model(client,deepcopy(row))
            requests.append(deepcopy(row))
            if on_progress is not None:on_progress(finish(deepcopy(out),client,state),deepcopy(row))
            break
        else:raise RuntimeError('Finite candidate attempts exhausted; preserve state for review')
    out['events'].append(dict(kind='pending_actual_native_requests',model_ready=model_ready,rejected=rejected,
        completed_actual_objectives=len(completed),trial_indices=[r['trial_index'] for r in requests]))
    return finish(out,client,state),requests


def tell(state,score,measurement):
    validate(state);environment()
    if bind(measurement['path'])!=measurement or json.loads(Path(measurement['path']).read_text(encoding='utf-8-sig'))!=score:
        raise ValueError('Measurement must be preserved byte-exactly')
    if (score['schema']!='goal33_class_shared_actual_native_ownTRAIN_objective_v33'
            or score['task']!=state['task'] or score['context']!='source_0' or score['registration']!=state['registration']
            or not score['actual_native_objective'] or score['score_is_surrogate_prediction'] or score['held_human_outcomes_read']):
        raise ValueError('Old-family or surrogate measurements cannot enter this Ax history')
    out=deepcopy(state);matching=[r for r in out['records'] if r['parameter_key']==score['parameter_key']]
    if len(matching)!=1 or matching[0]['status']!='pending':raise ValueError('One unresolved actual request required')
    row=matching[0];data=_score_data(score)
    if data is not None:
        p=parameters(score['parameters']);k,mapping=point(state['template'],p)
        if (row['parameters']!=p or score['parameter_key']!=k or score['actual_output_head_sha256']!=mapping
                or score['noise_variance'] is not None or score['constraint_noise_variances'] is not None):
            raise ValueError('Effective native connection or unknown R1 variance differs')
    elif 'parameters' in score and parameters(score['parameters'])!=row['parameters']:
        raise ValueError('Failed attempt belongs to a different request')
    client=_restore(state)
    if data is not None:
        if (not score['native_controls_eligible'] or not score['independent_observer_replay_passed']
                or not score['all_required_mean_groups_predicted']):raise ValueError('Invalid native/observer result has no J')
        feasible=all(v<=0 for v in score['choice_guard_deltas'].values())
        if (score['status']=='valid')!=feasible:raise ValueError('Measured status disagrees with original constraints')
        client.complete_trial(trial_index=row['trial_index'],raw_data=data);status=score['status']
    else:
        status={'invalid':'invalid_objective','native_control_infeasible':'native_control_infeasible',
                'technical_failure':'technical_failure'}.get(score['status'])
        if status is None or score['objective'] is not None:raise ValueError('No fabricated failure J')
        client.abandon_trial(trial_index=row['trial_index'],reason=score.get('error',status))
    row.update(status=status,measurement=measurement,objective=None if data is None else score['objective'],
        constraints=None if data is None else score['choice_guard_deltas'],data_SEM=None if data is None else {n:v[1] for n,v in data.items()})
    out['events'].append(dict(kind='actual_native_tell',trial_index=row['trial_index'],measurement=measurement,status=status))
    return finish(out,client,state)
