"""Prepare/collect one new sensory-variance study; do not mutate PRIMARY4 history.

Preserve the reviewed native worker, source packaging, original technical
anchors, selected-reference raw replay and complete independent collector.
"""
import argparse,hashlib,json
from pathlib import Path
from tools import intrinsic_filtered_wang_gpu as frozen
from tools import w0_sensory_variance_contract as native
from tools import w0_sensory_variance_fixture as fixture

HERE=Path(__file__).resolve().parent
require=frozen.require
pin=frozen.pin
checked=frozen.checked
read=frozen.read
NEW_FILES=('w0_sensory_variance_contract.py','w0_sensory_variance_hosted_entry.py','w0_sensory_variance_gpu.py')

def context(prepared_path,next_path,registration_path,support):
    prepared_pin,next_pin,registration_pin=pin(prepared_path),pin(next_path),pin(registration_path)
    prepared,envelope,study=read(prepared_path),read(next_path),read(registration_path)
    require(study['schema']=='W0_sensory_variance_study_registration_v1' and study['accepted'] is False,
            'A prospective scientific registration, not a replacement measured history, is required')
    require(study['prepared']==prepared_pin and study['request']==next_pin,'Registered input/request changed')
    review=checked(study['proposal_review'])
    require(study['proposal_review']['sha256']==native.PROPOSAL_REVIEW_SHA256 and review['status']=='passed'
            and review['class_log_gains']==native.candidate_spec()['class_log_gains'], 'Independent sensory-variance proposal differs')
    require(envelope['schema']=='W0_sensory_variance_next_request_v1' and envelope['accepted'] is False
            and envelope['remote_submissions']==0 and envelope['actual_native_measurements_required'] is True,'One prospective feedback request required')
    require(prepared['schema']=='filtered_DT3_C1_native_fitting_run_v1' and prepared['raw_human_upload_allowed'] is False
            and prepared['accepted'] is False,'Original filtered full-cohort preparation required')
    task='4class';lock_pin=study['bridge_lock']
    bridge,selected_bank,selected=frozen.selected_reference(lock_pin,prepared_pin=prepared_pin,task=task)
    pins=prepared['tasks'][task];target,original_lock=checked(pins['target']),checked(pins['reference_lock'])
    require(bridge['target']==pins['target'] and bridge['reference_lock']==pins['reference_lock']
            and original_lock['DT_slope']==1. and original_lock['DT_offset_s']==.40484409904298024
            and original_lock['offset_frozen_for_all_candidates'] is True
            and not original_lock['fitted_DT_regression'] and not original_lock['fitted_probabilistic_choice_readout'], 'Original evidence/target and fixed clock changed')
    baseline=checked(original_lock['native_bank']);base=checked(baseline['registration'])['tasks'][task]
    request=envelope['native_request']
    require(request['registration']==baseline['registration'] and request['paired_plan_sha256']==baseline['paired_plan']['sha256']
            and request['filtered_target_sha256']==target['target_sha256'] and request['filtered_target_file_sha256']==pins['target']['sha256']
            and request['base_bridge_sha256']==bridge['base_bridge_sha256']==base['sensory']['mapping_sha256']
            and request['base_evidence_sha256']==bridge['base_evidence_sha256']==base['sensory']['evidence_sha256']
            and request['baseline_bank_sha256']==original_lock['native_bank']['sha256']
            and request['bridge_lock_sha256']==lock_pin['sha256'] and request['selected_head_sha256']==bridge['selected_head_sha256']
            and request['selected_reference_bank_sha256']==bridge['selected_reference_bank']['sha256'], 'Frozen sensory input, selected parent or original physical streams changed')
    native.validate_trials(request,bridge['current_intrinsic_parameters'],bridge['selected_class_gain_spec'],bridge['mode'])
    require(base['geometry']['total_neurons']==4000 and target['observations']==14324 and target['image_ids']==list(range(720)), 'Full W0 geometry/data coverage required')
    return dict(task=task,prepared=prepared_pin,next_request=next_pin,history=registration_pin,target=pins['target'],
        lock=original_lock,bridge_lock=lock_pin,bridge=bridge,selected_reference_bank=bridge['selected_reference_bank'],
        selected_record=selected,baseline=baseline,base=base,request=request,history_document=study)

def account_identity(account):
    require(account=='yasharkhiabanian','One actual runtime-verified isolated W0 owner is registered')
    return dict(account=account,profile=account,credential_store='os_keychain')

def no_cache(ctx,owner,banks,numerical,audit,support):
    require(not banks,'This new point uses fresh paired DATA, not a cross-family cache')
    return dict(parents=[],physical_prefixes=[]),[]

def storage_forecast(directory,active_deployments,**kwargs):
    value=frozen.storage_forecast(directory,())
    # Conservative full reserves for active jobs; no unverified dedup credit.
    extra=256*2**20*len(active_deployments)
    require(value['free_bytes']-extra-360*2**20>=512*2**20,'Combined active/new output forecast would consume the save reserve')
    value.update(active_remaining_forecast_bytes=extra,active_jobs=[pin(p) for p in active_deployments],
                 new_feedback_output_reserve_bytes=360*2**20,no_deduplication_assumed=True)
    return value

def prepare_function():
    parent,source=frozen.prepare_function()
    replacements={
      'overlays["tools/intrinsic_filtered_wang_native.py"] = (HERE/"intrinsic_filtered_wang_native.py").read_bytes()':
        'overlays["tools/intrinsic_filtered_wang_native.py"] = (HERE/"intrinsic_filtered_wang_native.py").read_bytes()\n    overlays["tools/w0_sensory_variance_contract.py"] = (HERE/"w0_sensory_variance_contract.py").read_bytes()',
      'overlays["tools/intrinsic_filtered_wang_hosted_entry.py"] = (HERE/"intrinsic_filtered_wang_hosted_entry.py").read_bytes()':
        'overlays["tools/intrinsic_filtered_wang_hosted_entry.py"] = (HERE/"intrinsic_filtered_wang_hosted_entry.py").read_bytes()\n    overlays["tools/w0_sensory_variance_hosted_entry.py"] = (HERE/"w0_sensory_variance_hosted_entry.py").read_bytes()',
      'from tools.intrinsic_filtered_wang_hosted_entry import run\\n':'from tools.w0_sensory_variance_hosted_entry import run\\n',
      '"-intrinsic-"':'"-sensory-var-"',
      'binding.update(bridge_lock_sha256=ctx["bridge_lock"]["sha256"], selected_head_sha256=ctx["bridge"]["selected_head_sha256"],':
        'binding.update(sensory_variance_proposal_review_sha256=native.PROPOSAL_REVIEW_SHA256, bridge_lock_sha256=ctx["bridge_lock"]["sha256"], selected_head_sha256=ctx["bridge"]["selected_head_sha256"],',
      'intrinsic_next_request=ctx["next_request"]':'sensory_variance_next_request=ctx["next_request"]',
      'schema="intrinsic_filtered_wang_local_preparation_v1"':'schema="W0_sensory_variance_local_preparation_v1"',
      'history=ctx["history"]':'sensory_variance_registration=ctx["history"]',
    }
    for old,new in replacements.items():
        require(source.count(old)==1,'Frozen builder boundary changed: '+old[:70]);source=source.replace(old,new)
    marker='    numerical = physics_hashes(overlays)'
    require(source.count(marker)==1,'Frozen fixture packaging boundary changed')
    source=source.replace(marker,'    overlays[\"decision/sized_kinetic_validation.py\"]=fixture.overlay(overlays[\"decision/sized_kinetic_validation.py\"].decode()).encode()\n    overlays[\"tools/w0_sensory_variance_fixture.py\"]=(HERE/\"w0_sensory_variance_fixture.py\").read_bytes()\n'+marker)
    namespace=dict(parent.__globals__,__file__=__file__,native=native,context=context,
                   account_identity=account_identity,select_cache=no_cache,storage_forecast=storage_forecast,fixture=fixture)
    exec(compile(source,__file__+':registered_feedback_prepare','exec'),namespace)
    return namespace['prepare'],source

def prepare(*args,**kwargs):
    for name,expected in frozen.FROZEN_ADAPTIVE.items():require(frozen.sha(HERE/name)==expected,'Frozen parent source changed')
    return prepare_function()[0](*args,**kwargs)

def check_package(sealed,uploaded,archive):
    cached=frozen.adaptive._check_collected_package(sealed,uploaded,archive)
    for name in ('intrinsic_filtered_wang_native.py','intrinsic_filtered_wang_hosted_entry.py',*NEW_FILES[:2]):
        require(uploaded['tools/'+name]==(HERE/name).read_bytes(),'Feedback worker differs from the bound source: '+name)
    require(uploaded['decision/sized_kinetic_validation.py']==fixture.overlay((HERE.parent/'decision/sized_kinetic_validation.py').read_text(encoding='utf8')).encode(),'Exact six-case physical fixture differs')
    require(uploaded['tools/w0_sensory_variance_fixture.py']==(HERE/'w0_sensory_variance_fixture.py').read_bytes(),'Variance fixture verifier source differs')
    binding=json.loads(uploaded['adaptive_execution_binding.json'])
    require(binding['schema']==native.BINDING_SCHEMA,'Wrong scientific execution binding')
    native.validate_trials(sealed['request'],binding['current_intrinsic_parameters'],binding['selected_class_gain_spec'],binding['reference_mode'])
    return cached

def replay_with_registered_fixture(sized,*args,**kwargs):
    previous=sized.verify_kinetic
    sized.verify_kinetic=fixture.verifier(sized)[0]
    try:return sized.audit_seed_replay(*args,**kwargs)
    finally:sized.verify_kinetic=previous


def collector_function():
    parent,source=frozen.collector_function()
    old='trial["class_gain_spec"] == bridge["selected_class_gain_spec"] and trial["repeat_ids"] == list(repeats)'
    require(source.count(old)==1,'Selected trial boundary changed')
    source=source.replace(old,'native.valid_trial(trial, bridge["current_intrinsic_parameters"]) and trial["repeat_ids"] == list(repeats)')
    require(source.count('intrinsic_next_request=sealed["intrinsic_next_request"]')==1,'Feedback ancestry boundary changed')
    source=source.replace('intrinsic_next_request=sealed["intrinsic_next_request"]','sensory_variance_next_request=sealed["sensory_variance_next_request"]')
    marker='approvals = sized.audit_seed_replay('
    require(source.count(marker)==1,'Frozen raw kinetic replay boundary changed')
    source=source.replace(marker,'approvals = replay_with_registered_fixture(sized, ')
    namespace=dict(parent.__globals__,__file__=__file__,native=native,_check_collected_package=check_package,replay_with_registered_fixture=replay_with_registered_fixture)
    exec(compile(source,__file__+':registered_feedback_collect','exec'),namespace)
    return namespace['collect'],source

def collect(*args):return collector_function()[0](*args)

def main():
    p=argparse.ArgumentParser()
    for name in ('base-repo','prepared','next-request','registration','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--active-deployment',type=Path,action='append',default=[])
    a=p.parse_args()
    print(json.dumps(prepare(a.base_repo,a.prepared,a.next_request,a.registration,a.output,'yasharkhiabanian',
                             parent_banks=(),active_deployments=a.active_deployment)))
if __name__=='__main__':main()
