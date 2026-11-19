"""Bind one exact submitted W0 head experiment to its complete result pipeline."""
import ast,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent';P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def required_keys(p):
    tree=ast.parse(Path(p).read_text(encoding='utf8'))
    return {n.slice.value for n in ast.walk(tree) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='reg' and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)}
def main():
    d=Path(read(O/'W0_CowRest_native_preparation_02/report.json')['deployment']['path']);doc=read(d)
    assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    att=read(d.with_name('official_start_attestation.json'));assert att['submitted_deployment']==pin(d) and att['is_private'] and att['enable_gpu'] and not att['enable_tpu']
    expected=put(O/'W0_CowRest_expected_request_01.json',dict(schema='registered_W0_CowRest_native_request_envelope_v1',native_request=doc['request'],accepted=False))
    paths=[d,d.with_name('local_preparation.json'),d.with_name('official_start_attestation.json'),
        P/'native_source_bindings_01.json',P/'native_study_02.json',O/'W0_CowRest_native_packet_review_01/report.json',
        O/'W0_CowRest_native_input_export_01/export_manifest.json',O/'W0_CowRest_shared_direction_independent_review_01/report.json',
        O/'W0_CowRest_input_action_review_01/report.json',Path(expected['path'])]
    bindings=list({v['path']:v for v in [*map(pin,paths),*read(P/'native_source_bindings_01.json')['sources']]}.values())
    finalizer=R/'tools/finalize_shared_W0_CowRest_wang.py'
    reg=dict(schema='exact_shared_W0_CowRest_wang_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(d),ref=doc['job']['kernel_slug'],finalizer=pin(finalizer),observer=str(O/'W0_CowRest_observer_01/controller.json'),
        expected_request=expected,output=str(O/'W0_CowRest_finalizer_01'),bindings=bindings,repo=str(R),
        approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),
        lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        maximum_local_numerical_workers=2,threads_per_worker=1,parent_holds_no_numerical_slot=True,accepted=False,automatic_submissions=0)
    assert not required_keys(finalizer)-set(reg)
    finalpin=put(O/'W0_CowRest_finalization_plan_01.json',reg)
    reviewer=I/'review_actual_W0_CowRest_native_R1_01.py'
    plan=dict(schema='prospective_W0_CowRest_independent_native_R1_review_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        source=pin(reviewer),collector=pin(R/'tools/collect_shared_W0_CowRest_wang.py'),exact_ref=doc['job']['kernel_slug'],
        submitted_deployment=pin(d),output=str(O/'W0_CowRest_native_independent_review_01'),finalizer_output=reg['output'],
        original_finalization_plan=finalpin,scalar_helper=pin(I/'review_actual_W0_jointLP02_intrinsic_R3_02.py'),
        launcher=pin(I/'run_registered_readonly_diagnostic_01.py'),lifecycle=reg['lifecycle'],
        numerical_python=reg['numerical_python'],approved_repo=reg['approved_repo'],coordination_root=reg['coordination_root'],
        local_readonly_diagnostic_only=True,worker_acquires_numerical_slot=True,maximum_global_single_thread_workers=2,
        threads_per_worker=1,worker_watchdog_seconds=180,pins=bindings+[finalpin],accepted=False)
    assert not required_keys(reviewer)-set(plan)
    prospective=put(P/'prospective_independent_review_plan_01.json',plan)
    controller=dict(schema='one_W0_CowRest_terminal_independent_review_controller_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        controller=pin(P/'finish_independent_actual_W0_CowRest_review_01.py'),registrar=pin(P/'freeze_terminal_W0_CowRest_review_01.py'),
        prospective_review_plan=prospective,output=str(O/'W0_CowRest_independent_controller_01'),
        original_finalizer_runtime=str(O/'W0_CowRest_finalizer_01/runtime.json'),terminal_review_registration=str(P/'terminal_independent_review_registration_01.json'),
        operational_wait_watchdog_seconds=43200,submissions_allowed=0,accepted=False)
    controllerpin=put(P/'independent_review_controller_registration_01.json',controller)
    put(P/'terminal_metadata_AST_validation_01.json',dict(status='passed',required_finalizer_keys=sorted(required_keys(finalizer)),required_reviewer_keys=sorted(required_keys(reviewer)),missing_keys=[],accepted=False))
    print(json.dumps(dict(finalizer=finalpin,independent_controller=controllerpin,deployment=pin(d))))
if __name__=='__main__':main()
