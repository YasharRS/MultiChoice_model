"""Nominate an actual promising R1 for confirmation, never for final acceptance.

This preserves the active Goal's existing R1->R3 rule: point-estimate guards
are reported, while actual paired R3 supplies the required uncertainty review.
Only the two prospectively registered, currently unscored experiments qualify.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

GUARDS=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
MINIMUM_IMPROVEMENT=1e-6
CURRENT_REFS={'3class':'yasharkhiabanian/t11-globalgain-0ae1e35a2d17',
              '4class':'yasharkhiabanian/w0-sensory-varfix-fe47294e7cb8'}


def require(test,message):
    if not test:raise ValueError(message)


def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(path):return json.loads(Path(path).read_bytes())


def checked(receipt):
    actual=pin(receipt['path'])
    require(all(actual[k]==v for k,v in receipt.items()),'Registered source or review file changed')
    return read(receipt['path'])


def decision(reference_J,candidate_J,deltas):
    require(all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in (reference_J,candidate_J)),
            'Finite actual nonnegative costs required')
    require(set(deltas)==set(GUARDS) and all(type(x) in (float,int) and math.isfinite(x) for x in deltas.values()),
            'All five separately measured finite point guard deltas are required')
    point_flags={name:deltas[name]<=1e-12 for name in GUARDS}
    improving=candidate_J<reference_J-MINIMUM_IMPROVEMENT
    return dict(action='prepare_paired_R3_confirmation' if improving else 'review_bottleneck_no_unchanged_R3',
        actual_R1_J_improved=improving,reference_J=reference_J,candidate_J=candidate_J,
        five_point_guard_deltas=deltas,five_point_guard_flags=point_flags,
        unresolved_point_guards=[name for name in GUARDS if not point_flags[name]],
        guard_uncertainty_review_required=True,neural_uncertainty_estimated_from_R1=False,
        actual_R3_required=True,all_final_R3_R10_HH_and_guard_requirements_unchanged=True,
        scientific_promotion_allowed=False,final_R10_nomination_allowed=False,accepted=False)


def route(registration,task,output):
    reg=read(registration)
    require(reg['schema']=='two_current_native_R1_confirmation_routing_registration_v1'
        and reg['new_GPU_submissions_allowed']==0 and reg['accepted'] is False,'Prospective two-job routing scope required')
    require(pin(__file__)['sha256']==reg['source']['sha256'],'Router differs from preregistered source')
    checked(reg['goal']);scope=reg['jobs'][task]
    require(task in CURRENT_REFS and scope['ref']==CURRENT_REFS[task],
            'Closed historical jobs cannot be reopened by this two-current-job router')
    state=read(scope['independent_controller'])
    require(state['status']=='actual_R1_result_independently_verified','Poll the existing independent review; no valid terminal result yet')
    report=checked(state['report'])
    require(report['status']=='passed' and report['source']==scope['reviewer'] and report['accepted'] is False,
            'One exact independently verified native R1 report is required')
    bank=checked(report['verified_bank']);doc=checked(bank['deployment'])
    require(doc['job']['kernel_slug']==scope['ref'] and doc['submission']['version_number']==1
        and report['images_per_arm']==scope['images'] and report['DATA_paths']==2*scope['images'],
        'Foreign job/version or incomplete all-image coverage')
    inventory=checked(bank['inventory'])
    require(inventory['session_status']=='COMPLETE' and inventory['backup_complete'] and not inventory['errors'],
            'Only a fully preserved terminal scientific experiment may be routed')
    if task=='3class':
        require(report['repeats']==[0] and report['full_raw_auditor_replayed_per_role'],'Actual K3 R1 raw review required')
        left,right=report['reference'],report['candidate']
        delta=report['comparisons']['paired_working_reference']['guard_deltas']
    else:
        require(task=='4class' and report['actual_repeats']==[0] and report['full_raw_auditor_replayed_in_RAM'],
                'Actual W0 R1 raw review required')
        left,right=report['independent_scores']['reference'],report['independent_scores']['candidate']
        delta=report['five_guard_deltas']
    result=decision(left['J'],right['J'],delta)
    result.update(schema='registered_actual_R1_confirmation_route_v1',registration=pin(registration),source=pin(__file__),
        task=task,exact_ref=scope['ref'],independent_report=state['report'],native_bank=report['verified_bank'],
        candidate_record_index=1,actual_repeats_for_confirmation=[0,1,2],
        prior_R0_available_not_automatically_relabelled_or_duplicated=True,
        source_and_exact_cache_validation_required_before_GPU_submission=True,
        current_point_screen_flags_preserved_without_relabeling=True,new_GPU_submissions=0)
    output=Path(output);require(not output.exists(),'Preserve an existing route; never overwrite it')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(route(a.registration,a.task,a.output)))
