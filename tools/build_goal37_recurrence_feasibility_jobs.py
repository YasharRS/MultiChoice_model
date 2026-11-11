"""Prospective partial-observation policy adapter to the frozen native builder.

The proposal policy changes; the physical input, circuit execution, nominal and
behavioral guards, native collection and objective code do not. No old source
is patched, no old registration is impersonated, and missing J stays missing.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import fingerprint
from behavioral.research.recurrence_interaction_domain import HEADS,SUPPORT,anchor_signature,key,circuit
from tools import build_goal37_recurrence_jobs as native
from tools.protected_kinetic_api import bind,read,sha
from tools.kaggle_parallel_vision import write_json

SCIENTIFIC_FIELDS=('schema','context','goal','original_actual_objective','anchors','parameterization',
 'objective_signature_sha256','protocol','choice_guards','nonworse_tolerance','confidence_families',
 'objective_formula','attempt_watchdogs_seconds','max_nfev','max_fit_processes','threads_per_process',
 'worker_watchdog_seconds','technical_source_supersession')


def require(value,message):
    if not value:raise ValueError(message)


def bound(binding):
    require(isinstance(binding,dict) and set(binding)=={'path','sha256'},'Exact file binding required')
    require(bind(binding['path'])==binding,'Bound proposal dependency changed: '+Path(binding['path']).name)
    return read(binding['path'])


def nominal_margin(row,k):
    p=row['preferred_control'];background=row['background_crossings']
    require(type(background) is int and 0<=background<=20 and len(p['recall'])==k,'Actual nominal control geometry required')
    return max((background-1)/20.,.5-p['unique_fraction'],1/k-p['preferred_accuracy']+1e-12,1e-12-min(p['recall']))


def checked_policy(registration_path,requests_path):
    registration_path,requests_path=Path(registration_path).resolve(),Path(requests_path).resolve()
    reg=read(registration_path);policy=reg['proposal_policy']
    require(reg['schema']=='goal37_recurrence_interaction_registration_v1' and
        policy['schema']=='goal37_sparse_nominal_feasibility_policy_v1' and
        policy['max_remaining_points_per_task']==3 and policy['maximum_continuation_waves']==1 and
        policy['missing_behavioral_values_imputed'] is False,'Exactly one preregistered sparse continuation wave required')
    parent=bound(policy['parent_scientific_registration'])
    require(all(reg[n]==parent[n] for n in SCIENTIFIC_FIELDS),'Native model, objective or acceptance changed with proposal policy')
    require(len(parent['source_sha256'])==96 and all(reg['source_sha256'].get(n)==h==sha(ROOT/n)
        for n,h in parent['source_sha256'].items()),'Every old96 scientific/execution source must remain byte-exact')
    native.checked_registration(registration_path)
    data=bound(policy['native_data']);review=bound(policy['independent_wave_review'])
    require(data['schema']=='goal37_recurrence_actual_nominal_controls_v1' and data['status']=='verified_actual_native_controls'
        and data['parent_scientific_registration']==policy['parent_scientific_registration']
        and data['actual_control_replay_passed'] is True and data['held_human_outcomes_read'] is False
        and data['new_fits']==0 and data['new_simulations']==0,'Only actual independently replayed prior controls may train feasibility')
    require(isinstance(review.get('status'),str) and review['status'].startswith('verified')
        and review.get('held_human_outcomes_read',False) is False,'Prior wave must be independently sealed without held outcomes')
    require(set(policy['parent_states'])==set(data['tasks'])=={'3class','4class'},'Both original task identities require provenance')
    for task,taskdata in data['tasks'].items():
        parentstate=bound(policy['parent_states'][task])
        require(policy['parent_states'][task]==taskdata['parent_state'] and
            parentstate['identity_sha256']==taskdata['state_identity_sha256'],'Actual task-local parent state changed')
        old={r['trial_index']:r for r in parentstate['records']}
        require(len(taskdata['rows'])==4 and {r['trial_index'] for r in taskdata['rows']}==set(old)=={0,1,2,3},'Exactly center plus three actual first-wave points required')
        for row in taskdata['rows']:
            expected=old[row['trial_index']]
            require(all(row[n]==expected[n] for n in ('trial_index','parameter_key','unit_point','parameters','status','measurement','independent_review'))
                and row['actual_control_replay_passed'] is True and row['no_assumed_or_synthetic_margin'] is True,
                'An actual prior row cannot be replaced by an assumed nominal outcome')
            margin=nominal_margin(row,int(task[0]))
            require(row['nominal_margin']==margin and row['nominal_controls_eligible']==(margin<=0),
                'Continuous margin must encode the unchanged original nominal gate')
    requests=read(requests_path)
    require(requests['schema']=='goal37_recurrence_native_candidates_v1' and
        requests['registration']==requests['analysis_registration']==bind(registration_path) and
        requests['held_human_outcomes_read'] is False,'Exact prospective new registration/request identity required')
    count=native.checked_requests(requests)
    for task,group in requests['tasks'].items():
        expected=dict(task=task,context='source_0',head_sha256=HEADS[task],objective_sha256=sha(registration_path),
                      support_sha256=SUPPORT[task],anchor_sha256=anchor_signature(task))
        require(group['identity']==expected and group['identity_sha256']==fingerprint(expected),
            'A proposal cannot borrow another head, objective, support or anchor')
        state=bound(group['ax_state_binding']);history=bound(group['history_binding'])
        require(state['schema']=='goal37_recurrence_feasibility_Ax_state_v1' and
            history['schema']=='goal37_recurrence_feasibility_native_history_v1' and
            state['identity']==history['identity']==expected and
            state['identity_sha256']==history['identity_sha256']==group['identity_sha256'] and
            state['records']==history['records'],'New partial-observation state/history must remain explicit and task-local')
        for point in group['candidates']:
            matches=[r for r in state['records'] if r['trial_index']==point['trial_index']]
            require(len(matches)==1 and matches[0]==point and point['method']=='BoTorch_sparse_native_qLogNEI' and
                type(point['trial_index']) is int and 4<=point['trial_index']<=6 and
                point['status']=='pending' and point['objective'] is None and
                point['parameters']==circuit(task,point['unit_point']).to_dict() and
                point['parameter_key']==key(task,'source_0',point['unit_point']) and
                point['evaluation_key']==fingerprint(dict(identity_sha256=group['identity_sha256'],parameter_key=point['parameter_key'])),
                'Only three new exact pending full-native measurements are authorized per task')
    return dict(registration=bind(registration_path),requests=bind(requests_path),policy=policy,
        parent_scientific_registration=policy['parent_scientific_registration'],native_data=policy['native_data'],
        parent_states=policy['parent_states'],independent_wave_review=policy['independent_wave_review'],
        pending_native_jobs=count,old96_sources_unchanged=True,new_behavioral_values_imputed=False)


def prepare(requests_path,registration_path,run_id):
    cpu,wall=time.process_time(),time.monotonic()
    proof=checked_policy(registration_path,requests_path)
    # The frozen builder already accepts this unchanged physical/scientific
    # schema. Call it with the REAL new registration, never substitute the old.
    result=native.prepare(requests_path,registration_path,run_id)
    path=Path(result['state']['path']).parent/'proposal_policy_preparation_receipt.json'
    if path.exists():raise FileExistsError('Preserve immutable policy preparation proof')
    write_json(path,dict(schema='goal37_partial_observation_native_preparation_v1',
        status='prepared_not_submitted',recorded_at=datetime.now(timezone.utc).isoformat(),
        **proof,preparation=bind(path.parent/'preparation.json'),adapter=bind(__file__),
        frozen_builder=bind(native.__file__),scientific_native_schema_unchanged=True,
        old_sources_modified=False,source_uploads=0,notebook_submissions=0,held_human_outcomes_read=False,
        actual_process_seconds_including_frozen_builder=time.process_time()-cpu,
        not_additive_to_CPU_fixture_costs=True,wall_seconds=time.monotonic()-wall))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('requests','registration','run-id'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if args.check_only:print(json.dumps(checked_policy(args.registration,args.requests)))
    else:print(json.dumps(prepare(args.requests,args.registration,args.run_id)))
