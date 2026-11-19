"""Freeze one distinct W0 residual contrast and its reviewer before any new fit."""
import hashlib,importlib.util,json,ast
from datetime import datetime,timezone
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent';P=Path(__file__).resolve().parent
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(p):return json.loads(Path(p).read_bytes())
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def main():
    now=datetime.now(timezone.utc).isoformat();source=R/'tools/fit_shared_W0_cow_native_residual.py'
    spec=importlib.util.spec_from_file_location('_register_method_only',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    old=I/'W0_CarCow_rank_one_local_registration_01.json';inputs=read(old)['inputs']
    bank=read(inputs['native_bank']['path']);lock=read(bank['bridge_lock']['path']);target=read(lock['target']['path'])
    assert target['images']==720 and target['observations']==14324
    replay=read(inputs['replay']['path']);record=next(x for x in replay['tasks'] if x['task']=='4class')
    prior=[R/'research/W0_CARCOW_DIRECTION_REVIEW_20261118.json',R/'research/W0_CUPPEAR_DIRECTION_REVIEW_20261118.json',
        R/'research/W0_CONSERVED_CUPPEAR_REVIEW_20261119.json',R/'research/W0_SENSORY_VARIANCE_NATIVE_RESULT_20261119.json',
        I/'W0_CarCow_rank_one_local_registration_01.json',I/'W0_CupPear_rank_one_local_registration_02.json']
    scope=put(P/'scope_review_01.json',dict(schema='bounded_W0_CowRest_current_question_scope_v1',recorded_at=now,
        examined=[pin(x) for x in prior],new_contrast=[-1.,3.,-1.,-1.],
        distinction='Earlier current CarCow and CupPear used signed pair transfers and a prior cell mask. This uses full unmasked raw-native R3 Cow-versus-all-other contrast residual on every image. Not a rerun of their fixed directions.',
        motivation='Variance1.5 increased native Cow over-response and J; previous CupPear directions allowed earlier Cow overtaking. Test whether original frozen early features contain a shared, image-dependent correction of Cow excess.',
        source_features_and_parent_head_unchanged=True,scope_is_bounded=True,no_exhaustive_history_absence_claim=True,
        new_fits=0,new_native_runs=0,accepted=False))
    launcher=B/'work/K3_CowHorse_feature_01/run_registered_shared_direction_fit_01.py'
    review=I/'review_W0_CowRest_fit_01.py';life=I/'cpu_terminal_stage_lifecycle_02.py'
    paths=[source,launcher,review,life,I/'fit_W0_CarCow_direction_01.py',P/'test_residual_contract_01.py',P/'residual_contract_tests_01.log',
        *[Path(v['path']) for v in inputs.values()],Path(bank['bridge_lock']['path']),Path(lock['target']['path']),
        Path(bank['records'][0]['endpoints']['path']),Path(record['feature_array']['path']),Path(record['feature_plan']['path']),Path(record['head']['path']),
        R/'research/FILTERED_NATIVE_WANG_GOAL_20261118.json',R/'research/FILTERED_NATIVE_MODEL_SCOPE_AUTHORIZATION_20261118.json',Path(scope['path']),
        R/'research/reviews/var_dir_20261119_01/measured_costs.json']
    for path in [source,launcher,review]:ast.parse(path.read_text(encoding='utf8'))
    pins=list({str(path):pin(path) for path in paths}.values())
    reg=dict(schema='registered_single_W0_CowRest_shared_native_residual_fit_v1',registered_at=now,source=pin(source),launcher=pin(launcher),lifecycle=pin(life),
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        method=m.METHOD,inputs=inputs,math_helper=pin(I/'fit_W0_CarCow_direction_01.py'),pins=pins,
        output=str(O/'W0_CowRest_shared_direction_fit_01'),local_shared_direction_fit_only=True,worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,worker_watchdog_seconds=120,
        prospective_independent_reviewer=pin(review),reviewer_frozen_before_any_new_fit=True,registration_precedes_fitting=True,
        no_native_promotion_from_proxy_alone=True,accepted=False)
    receipt=put(P/'fit_registration_01.json',reg)
    proposal=put(R/'research/W0_COW_REST_FEATURE_DIRECTION_PROPOSAL_20261119.json',dict(
        schema='single_W0_CowRest_native_residual_direction_proposal_v1',recorded_at=now,scope_review=scope,registration=receipt,
        scope_authority=pin(R/'research/FILTERED_NATIVE_MODEL_SCOPE_AUTHORIZATION_20261118.json'),
        method=m.METHOD,all_images=720,human_rows=14324,actual_parent_R3_paths=2160,
        prior_closed_negatives_remain_closed=True,full_Wang_cost_only_after_actual_GPU=True,
        failed_gate_policy='Preserve all five systems and targets, no full-cohort refit or export. No post-hoc contrast/window/regularization grid.',
        pass_policy='Independently replay target/normal equations, then evaluate physical evidence action and opportunity without retuning. A subsequent unique native comparison is required.',
        new_fits=0,new_native_runs=0,accepted=False))
    print(json.dumps(dict(registration=receipt,proposal=proposal,source_syntax_valid=True,new_fits=0)))
if __name__=='__main__':main()
