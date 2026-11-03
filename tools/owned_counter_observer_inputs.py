"""Only independently replayed counter paths belonging to the ownTRAIN context."""
from pathlib import Path
from copy import deepcopy
from behavioral.pilot.common import read,sha
from tools.simple_race_observer_inputs import bind,bound,validate_rows,checked_inputs as initial_inputs
from tools.fit_pooled_observation import read_native

def checked_inputs(reg,task):
    oldreg=bound(reg['original_observer_registration']);protocol,ids,samples,initial=initial_inputs(oldreg,task)
    raw=bound(reg['adaptive_counter_bank']);review=bound(reg['adaptive_counter_review']);oldseal=bound(reg['initial_observer_TRAIN_review'])
    if (review['status']!='verified' or review['schema']!='independent_owned_counter_GP_bank_v29'
            or review['bank']!=reg['adaptive_counter_bank'] or review['held_outcomes_used']
            or review['physical_counter_paths_replayed']!=reg['actual_counter_paths'] or review['logical_context_path_views']!=12600
            or oldseal['observer_ledger']!=reg['initial_observer_ledger'] or oldseal['held_evaluation_performed']):raise ValueError('Actual counter/raw and original reporting TRAIN proofs required')
    meta=bound(next(v for v in raw['tasks'] if Path(v['path']).parent.name==task));physical={}
    for group in meta['groups']:
        if not any(c['task']==task and c['group']==group['id'] and c['endpoint']==group['endpoint'] and c['owners']==group['owners'] for c in review['checked']):raise ValueError('Counter physical model lacks scalar replay')
        if bind(group['endpoint']['path'])!=group['endpoint']:raise ValueError('Counter path bytes changed')
        rows=read_native(group['endpoint']['path']);validate_rows(rows,ids,samples,int(task[0]),dict(id=group['id'],setting=group['setting']),meta)
        physical[group['id']]=dict(group=group,rows=rows)
    return protocol,ids,samples,initial,physical

def owned(physical,task,context,proof):
    found=[(item,owner) for item in physical.values() for owner in item['group']['owners'] if owner['context']==context]
    if len(found)!=1:raise ValueError('Exactly one independently proposed counter per owncontext required')
    item,owner=found[0]
    if (owner['logical_candidate_id']!='race-v29-'+task+'-'+context+'-f1'
            or owner['original_ownTRAIN_signature']!=proof['original_ownTRAIN_signature']
            or owner['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature']):raise ValueError('Counter belongs to different original/pilot TRAIN scope')
    return owner['logical_candidate_id'],deepcopy(item)
