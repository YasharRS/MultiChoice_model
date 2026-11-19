"""Bind unique backup, collection and independent review to the submitted pair."""
import ast,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def read(path):return json.loads(Path(path).read_bytes())
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    return pin(path)
def literal_reg_keys(path):
    tree=ast.parse(Path(path).read_text(encoding='utf8'))
    return sorted({n.slice.value for n in ast.walk(tree) if isinstance(n,ast.Subscript)
        and isinstance(n.value,ast.Name) and n.value.id=='reg'
        and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)})
def main():
    d=Path(read(O/'K3_CowHorse_feature_native_preparation_03/report.json')['deployment']['path'])
    doc=read(d);assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    att=read(d.with_name('official_start_attestation.json'))
    assert att['submitted_deployment']==pin(d) and att['is_private'] and att['enable_gpu'] and not att['enable_tpu']
    expected=put(O/'K3_CowHorse_feature_expected_request_01.json',dict(
        schema='registered_K3_CowHorse_pair_request_envelope_v1',native_request=doc['request'],accepted=False))
    pair=pin(O/'K3_CowHorse_pair_input_export_01/export_manifest.json')
    sourcepins=read(P/'native_source_bindings_03.json')['sources']
    paths=[d,d.with_name('local_preparation.json'),d.with_name('official_start_attestation.json'),
        P/'native_execution_study_03.json',P/'native_source_bindings_03.json',Path(expected['path']),
        O/'K3_CowHorse_feature_native_packet_review_01/report.json',P/'uploaded_physics_parameter_guard_equivalence_01.json',
        P/'native_study_01.json',Path(pair['path']),O/'K3_CowHorse_lossless_codec_review_02/report.json',
        O/'K3_CowHorse_shared_direction_independent_review_01/report.json',
        O/'K3_half_tau24_independent_review_02/report.json',R/'research/reviews/var_dir_20261119_01/measured_costs.json']
    bindings=list({v['path']:v for v in [*[pin(x) for x in paths],*sourcepins]}.values())
    reg=dict(schema='exact_shared_K3_cowhorse_pair_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(d),ref=doc['job']['kernel_slug'],finalizer=pin(R/'tools/finalize_shared_K3_cowhorse_pair.py'),
        observer=str(O/'K3_CowHorse_feature_observer_01/controller.json'),expected_request=expected,
        output=str(O/'K3_CowHorse_feature_finalizer_01'),bindings=bindings,repo=str(R),
        approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),
        lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),
        coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        half_support=pin(I/'half_rank_one_preparation_01/half_rank_one_support_01.py'),pair_input_manifest=pair,
        maximum_local_numerical_workers=2,threads_per_worker=1,
        additional_prior_cost_ledger=read(O/'K3_global_gain_independent_review_01/report.json')['cost_ledger'],
        prior_full_measured_stage_costs=pin(R/'research/reviews/var_dir_20261119_01/measured_costs.json'),
        parent_holds_no_numerical_slot=True,scoped_intervention='One new shared Cow-Horse feature-dependent head; both roles actual tau24/globalDATAgain1. Raw all540 pairedR1.',
        actual_uploaded_numeric_stage_worker_bytes_unchanged_beyond_model_dispatch_import=True,
        accepted=False,automatic_submissions=0)
    assert not(set(literal_reg_keys(R/'tools/finalize_shared_K3_cowhorse_pair.py'))-set(reg))
    finalpin=put(O/'K3_CowHorse_feature_finalization_plan_01.json',reg)
    plan=read(B/'work/K3_global_gain_01/prospective_independent_review_plan_02.json')
    plan.update(schema='K3_CowHorse_feature_prospective_independent_native_R1_review_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),source=pin(I/'review_actual_K3_CowHorse_feature_R1_01.py'),
        collector=pin(R/'tools/collect_shared_K3_cowhorse_pair.py'),exact_ref=doc['job']['kernel_slug'],
        submitted_deployment=pin(d),pair_input_manifest=pair,
        output=str(O/'K3_CowHorse_feature_independent_review_01'),original_finalization_plan=finalpin,
        full_two_distinct_heads_in_addition_to_canonical_base=True,pins=bindings+[finalpin])
    plan.pop('prior_local_schema_intake_failure',None)
    assert not(set(literal_reg_keys(I/'review_actual_K3_CowHorse_feature_R1_01.py'))-set(plan))
    prospective=put(P/'prospective_independent_review_plan_01.json',plan)
    controller=dict(schema='one_K3_CowHorse_feature_terminal_independent_review_controller_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),
        controller=pin(P/'finish_independent_actual_CowHorse_review_01.py'),
        registrar=pin(P/'freeze_terminal_CowHorse_review_01.py'),prospective_review_plan=prospective,
        output=str(O/'K3_CowHorse_feature_independent_controller_01'),
        original_finalizer_runtime=str(O/'K3_CowHorse_feature_finalizer_01/runtime.json'),
        terminal_review_registration=str(P/'terminal_independent_review_registration_01.json'),
        operational_wait_watchdog_seconds=43200,submissions_allowed=0,accepted=False)
    controllerpin=put(P/'independent_review_controller_registration_01.json',controller)
    put(P/'post_submission_metadata_AST_validation_01.json',dict(status='passed',
        finalizer_required_keys=literal_reg_keys(R/'tools/finalize_shared_K3_cowhorse_pair.py'),
        independent_reviewer_required_keys=literal_reg_keys(I/'review_actual_K3_CowHorse_feature_R1_01.py'),
        missing_metadata_keys=[],accepted=False))
    print(json.dumps(dict(finalization=finalpin,independent_controller=controllerpin,deployment=pin(d),submissions=0)))
if __name__=='__main__':main()
