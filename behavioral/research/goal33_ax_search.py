"""Persisted Ax/BoTorch ask/tell for one immutable Wang ownTRAIN identity.

Only verified native scores are observations. Completed but choice-infeasible
points keep their actual J and signed constraints. Invalid numerical fits and
scientific control failures get no invented objective or feasibility labels.
Unknown R1 uncertainty is SEM=None, so the GP estimates noise; it is not zero.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re

import numpy as np

from .joint_intrinsic_domain import ORDER, BOUNDS, circuit, key
from .goal32_gp_search import CONSTRAINTS

SCHEMA='goal33_persisted_Ax_BoTorch_state_v1'
IDENTITY_FIELDS=('task','context','head_sha256','objective_sha256','support_sha256')
PINS={'ax-platform':'1.3.1','botorch':'0.18.1','gpytorch':'1.15.2','linear_operator':'0.6.1'}
DEFAULT_CONFIG=dict(seed=0,minimum_model_observations=3,required_design_rank=6,
    initialization_local_radius=.18,minimum_unit_distance=.05,
    maximum_candidate_attempts=64,acquisition_num_restarts=5,acquisition_raw_samples=128,
    acquisition_maxiter=100,noise_policy='unknown_SEM_inferred_by_GP_not_zero',
    acquisition='qLogNoisyExpectedImprovement',maximum_parallel_candidates=3,
    exploratory_slots_per_batch_until_full_rank=1)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))


def identity_hash(identity):
    if (set(identity)!=set(IDENTITY_FIELDS) or identity['task'] not in ('3class','4class')
            or identity['context']!='source_0' or any(not re.fullmatch('[0-9a-f]{64}',identity[n])
                for n in IDENTITY_FIELDS[2:])):
        raise ValueError('One immutable task/context/head/objective/support identity required')
    return fingerprint(identity)


def environment():
    actual={name:importlib.metadata.version(name) for name in PINS}
    if actual!=PINS:raise ValueError('Use the pinned isolated Ax optimizer environment')
    import torch
    torch.set_num_threads(1)
    return dict(packages=actual,torch=torch.__version__,numpy=np.__version__,
        torch_path=str(Path(torch.__file__).resolve()),unknown_R1_SEM_is_zero=False)


def _client(config):
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_strategy import GenerationStrategy
    from ax.generation_strategy.generation_node import GenerationStep
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    strategy=GenerationStrategy(nodes=[GenerationStep(generator=Generators.BOTORCH_MODULAR,num_trials=-1,
        generator_kwargs={'botorch_acqf_class':qLogNoisyExpectedImprovement},
        generator_gen_kwargs={'model_gen_options':{'optimizer_kwargs':dict(
            num_restarts=config['acquisition_num_restarts'],raw_samples=config['acquisition_raw_samples'],
            options=dict(maxiter=config['acquisition_maxiter']))}},should_deduplicate=True)])
    client=AxClient(generation_strategy=strategy,random_seed=config['seed'],verbose_logging=False,
                    enforce_sequential_optimization=False)
    client.create_experiment(parameters=[dict(name=name,type='range',value_type='float',
        bounds=[float(a),float(b)]) for name,(a,b) in zip(ORDER,BOUNDS)],
        objectives={'J':ObjectiveProperties(minimize=True)},
        outcome_constraints=[name+' <= 0' for name in CONSTRAINTS],
        immutable_search_space_and_opt_config=True)
    return client


def _restore(state):
    from ax.service.ax_client import AxClient
    return AxClient.from_json_snapshot(deepcopy(state['ax_snapshot']),verbose_logging=False)


def new_state(identity,objective_signature_sha256,provenance,config=None):
    environment();identity_hash(identity)
    if not re.fullmatch('[0-9a-f]{64}',objective_signature_sha256):
        raise ValueError('Explicit compatible J/family/support/margin signature required')
    cfg=dict(DEFAULT_CONFIG,**(config or {}))
    if (set(cfg)!=set(DEFAULT_CONFIG) or cfg['noise_policy']!=DEFAULT_CONFIG['noise_policy']
            or cfg['required_design_rank']!=6 or cfg['minimum_model_observations']<3
            or not 0<cfg['initialization_local_radius']<=.5 or not 0<cfg['minimum_unit_distance']<.3):
        raise ValueError('Prospective bounded six-dimensional initialization/noise policy required')
    client=_client(cfg)
    return dict(schema=SCHEMA,identity=deepcopy(identity),identity_sha256=identity_hash(identity),
        objective_signature_sha256=objective_signature_sha256,config=cfg,
        contract_sha256=fingerprint(dict(identity=identity,objective_signature_sha256=objective_signature_sha256,config=cfg)),
        provenance=deepcopy(provenance),engine=environment(),records=[],events=[],sobol_position=0,
        ax_snapshot=client.to_json_snapshot(),parent_snapshot_sha256=None,
        new_native_jobs=0,human_fit_accepted=False,goal_complete=False)


def validate(state):
    if (state.get('schema')!=SCHEMA or state['identity_sha256']!=identity_hash(state['identity'])
            or state['contract_sha256']!=fingerprint(dict(identity=state['identity'],
                objective_signature_sha256=state['objective_signature_sha256'],config=state['config']))):
        raise ValueError('Optimizer identity/config/objective contract changed')
    seen=set();trials=set()
    for row in state['records']:
        if (row['parameter_key']!=key(state['identity']['task'],'source_0',row['unit_point'])
                or row['parameter_key'] in seen or row['trial_index'] in trials
                or row['status'] not in ('pending','valid','measured_infeasible','invalid_objective','native_control_infeasible','technical_failure')):
            raise ValueError('Duplicate/foreign optimizer point or trial')
        seen.add(row['parameter_key']);trials.add(row['trial_index'])
    return state['identity']


def _physical(unit):
    p=circuit(unit)
    return {name:float(getattr(p,name)) for name in ORDER}


def _unit(parameters):
    u=(np.array([parameters[n] for n in ORDER])-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0])
    circuit(u)
    return u.tolist()


def variance_to_sem(value):
    if value is None:return None
    if isinstance(value,bool) or not np.isfinite(value) or value<0:
        raise ValueError('Only actual finite nonnegative measured variances are accepted')
    return math.sqrt(value)


def _score_data(score):
    if score['status'] not in ('valid','measured_infeasible'):
        return None
    if (isinstance(score.get('objective'),bool) or score.get('objective') is None
            or not np.isfinite(score['objective']) or score['objective']<0
            or set(score.get('choice_guard_deltas',{}))!=set(CONSTRAINTS)
            or not all(np.isfinite(v) for v in score['choice_guard_deltas'].values())):
        raise ValueError('A measured point needs actual J plus every signed choice constraint')
    variances=score.get('constraint_noise_variances') or {n:None for n in CONSTRAINTS}
    if set(variances)!=set(CONSTRAINTS):raise ValueError('All constraint uncertainty fields required')
    return dict(J=(float(score['objective']),variance_to_sem(score.get('noise_variance'))),
        **{n:(float(score['choice_guard_deltas'][n]),variance_to_sem(variances[n])) for n in CONSTRAINTS})


def tell(state,score,measurement,*,allow_external=True):
    """Attach one preserved native score, or resolve the same pending trial."""
    identity=validate(state);environment()
    if (bind(measurement['path'])!=measurement
            or json.loads(Path(measurement['path']).read_text(encoding='utf-8-sig'))!=score):
        raise ValueError('The supplied score differs from its preserved byte-exact measurement')
    if (score['task']!=identity['task'] or score['context']!=identity['context']
            or score['registration']['sha256']!=identity['objective_sha256']
            or score.get('actual_native_objective') is not True
            or score.get('score_is_surrogate_prediction') is not False
            or score.get('held_human_outcomes_read') is not False
            or score.get('actual_output_head_sha256')!=identity['head_sha256']
            or score['parameter_key']!=key(identity['task'],'source_0',score['unit_point'])):
        raise ValueError('Only compatible actual ownTRAIN native measurements may enter Ax')
    data=_score_data(score)
    if data is not None and score.get('native_controls_eligible') is not True:
        raise ValueError('Failed native scientific controls cannot have a valid fitting objective')
    if data is not None and (score.get('independent_observer_replay_passed') is not True
                            or score.get('all_required_mean_groups_predicted') is not True):
        raise ValueError('Invalid/nonconverged observer fits are not objective measurements')
    out=deepcopy(state);client=_restore(state)
    matching=[r for r in out['records'] if r['parameter_key']==score['parameter_key']]
    if matching:
        old=matching[0]
        if old['status']!='pending':
            if old.get('measurement')==measurement:return out
            raise ValueError('A terminal point cannot be overwritten with another result')
        trial=old['trial_index']
    else:
        if not allow_external:raise ValueError('No corresponding pending Ax trial')
        _,trial=client.attach_trial(parameters=_physical(score['unit_point']))
        old=dict(trial_index=trial,unit_point=score['unit_point'],parameter_key=score['parameter_key'])
        out['records'].append(old)
    if data is not None:
        client.complete_trial(trial_index=trial,raw_data=data)
        feasible=all(v<=0 for v in score['choice_guard_deltas'].values())
        if (score['status']=='valid')!=feasible:
            raise ValueError('Feasible/constraint-violating measured status disagrees with signed deltas')
        status=score['status']
    else:
        if score.get('objective') is not None:
            raise ValueError('A failed objective/control must not supply a penalty J')
        status={'invalid':'invalid_objective','native_control_infeasible':'native_control_infeasible',
                'technical_failure':'technical_failure'}.get(score['status'])
        if status is None:raise ValueError('Explicit invalid scientific/technical status required')
        client.abandon_trial(trial_index=trial,reason=score.get('error',score.get('reason',status)))
    old.update(status=status,measurement=deepcopy(measurement),
        objective=None if data is None else score['objective'],
        constraints=None if data is None else deepcopy(score['choice_guard_deltas']),
        data_SEM=None if data is None else {n:v[1] for n,v in data.items()},
        unknown_R1_noise_was_not_set_to_zero=True)
    out['events'].append(dict(kind='actual_native_tell',trial_index=trial,measurement=deepcopy(measurement),status=status))
    out['parent_snapshot_sha256']=fingerprint(state);out['ax_snapshot']=client.to_json_snapshot()
    validate(out);return out


def design_rank(rows):
    x=np.array([r['unit_point'] for r in rows if r['status'] in ('valid','measured_infeasible','pending')])
    return 0 if not len(x) else int(np.linalg.matrix_rank(x-.5,tol=1e-8))


def ask(state,count=3):
    """Return pending reservations only; informative Ax Sobol then noisy BO."""
    identity=validate(state);environment()
    if not isinstance(count,int) or not 1<=count<=3:raise ValueError('One to three parallel task candidates required')
    if sum(r['status']=='pending' for r in state['records'])+count>state['config']['maximum_parallel_candidates']:
        raise ValueError('Resolve pending Ax trials before exceeding the three-account parallel allowance')
    center=[r for r in state['records'] if np.array_equal(r['unit_point'],[.5]*6)]
    if len(center)!=1 or center[0]['status']!='valid':
        raise ValueError('A real calibration-valid feasible center is required before asking')
    out=deepcopy(state);client=_restore(state);candidates=[];rejected=[]
    completed=[r for r in state['records'] if r['status'] in ('valid','measured_infeasible')]
    model_ready=len(completed)>=state['config']['minimum_model_observations']
    from ax.adapter.registry import Generators
    for slot in range(count):
        exploration=(not model_ready or (design_rank(out['records'])<6 and count>1
            and slot>=count-state['config']['exploratory_slots_per_batch_until_full_rank']))
        for attempt in range(state['config']['maximum_candidate_attempts']):
            if not exploration:
                parameters,trial=client.get_next_trial()
                unit=_unit(parameters);method='Ax_BoTorch_qLogNEI_constraints_pending'
            else:
                sobol=Generators.SOBOL(experiment=client.experiment,seed=state['config']['seed'],
                                      init_position=out['sobol_position'])
                raw=sobol.gen(1).arms[0].parameters
                out['sobol_position']+=1
                unit=(.5+(np.asarray(_unit(raw))-.5)*2*state['config']['initialization_local_radius']).tolist()
                trial=None;method='Ax_Sobol_informative_noncollinear_initialization'
            point_key=key(identity['task'],'source_0',unit)
            distance=min((float(np.linalg.norm(np.asarray(unit)-r['unit_point'])) for r in out['records']),default=float('inf'))
            rank_before=design_rank(out['records'])
            rank_after=design_rank(out['records']+[dict(unit_point=unit,status='pending')])
            reason='duplicate_or_near_existing_point' if distance<state['config']['minimum_unit_distance'] else None
            if reason is None and exploration and rank_before<6 and rank_after<=rank_before:
                reason='initialization_did_not_add_independent_direction'
            if reason:
                if trial is not None:client.abandon_trial(trial,reason=reason)
                rejected.append(dict(unit_point=unit,reason=reason,method=method));continue
            if trial is None:_,trial=client.attach_trial(parameters=_physical(unit))
            row=dict(trial_index=trial,unit_point=unit,parameter_key=point_key,
                evaluation_key=fingerprint(dict(identity_sha256=state['identity_sha256'],parameter_key=point_key)),
                status='pending',method=method,objective=None,rank_before=rank_before,rank_after=rank_after)
            out['records'].append(row);candidates.append(deepcopy(row));break
        else:raise RuntimeError('Finite Ax candidate attempts exhausted; preserve state and review')
    out['events'].append(dict(kind='ask_pending',trial_indices=[r['trial_index'] for r in candidates],
        rejected_proposals=rejected,model_ready=model_ready,actual_objectives_added=0))
    out['parent_snapshot_sha256']=fingerprint(state);out['ax_snapshot']=client.to_json_snapshot()
    validate(out)
    return out,dict(status='pending_actual_native_measurements',identity=deepcopy(identity),
        identity_sha256=state['identity_sha256'],candidates=candidates,
        engine='Ax1.3.1_BoTorch0.18.1',model_ready=model_ready,
        completed_actual_objectives=len(completed),completed_design_rank=design_rank(completed),
        reserved_design_rank=design_rank(out['records']),rejected_proposals=rejected,
        unknown_R1_SEM_inferred_not_zero=True,surrogate_values_are_not_results=True,
        new_native_jobs=0,human_fit_accepted=False,goal_complete=False)
