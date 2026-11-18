"""Bind one exact submitted free-owner run to one backup and one CPU collector."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
D=B/'work/W0_native_feedback_R1_owner03/mehrdaddolatabadi/w0-feedback-29c00ce7f5d8/deployment.json'
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    doc=read(D);assert doc['status']=='exact_private_v1' and doc['submission']['version_number']==1
    original=R/'tools/watch_w0_native_feedback.py';source=original.read_text()
    assert source.count('job["account"] != "aahm18766"')==1
    source=source.replace('job["account"] != "aahm18766"','job["account"] != "mehrdaddolatabadi"')
    watcher=R/'tools/watch_w0_native_feedback_free_owner03.py';compile(source,str(watcher),'exec')
    with watcher.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    study=P/'native_study_registration_03.json'
    files=[D,D.with_name('local_preparation.json'),D.with_name('official_start_attestation.json'),
        O/'W0_native_feedback_request_01.json',study,
        O/'W0_native_feedback_independent_review_01/report.json',O/'W0_native_feedback_new_owner_packet_review_02/report.json',
        I/'cpu_terminal_stage_lifecycle_02.py',I/'finalize_actual_K3_jointLP02_terminal_cpu_01.py',
        R/'tools/w0_native_feedback_contract.py',R/'tools/w0_native_feedback_gpu.py',R/'tools/w0_native_feedback_hosted_entry.py',
        R/'tools/collect_w0_native_feedback.py',R/'tools/finalize_w0_native_feedback.py',watcher,
        R/'tools/intrinsic_filtered_wang_gpu.py',R/'tools/intrinsic_filtered_wang_native.py',R/'tools/intrinsic_filtered_wang_hosted_entry.py']
    reg=dict(schema='exact_W0_native_feedback_postprocessing_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        deployment=pin(D),ref=doc['job']['kernel_slug'],finalizer=pin(R/'tools/finalize_w0_native_feedback.py'),
        observer=str(O/'W0_native_feedback_observer_01/controller.json'),
        lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),repo=str(R),approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        expected_request=pin(O/'W0_native_feedback_request_01.json'),output=str(O/'W0_native_feedback_finalizer_01'),
        maximum_local_numerical_workers=2,threads_per_worker=1,bindings=[pin(p) for p in files],
        accepted=False,automatic_next_submission=False,scientific_intervention_declared_in_full_request=True,
        source_files_frozen_until_both_controllers_terminal=True,additional_prior_cost_ledger=read(study)['additional_prior_cost_ledger'])
    path=O/'W0_native_feedback_finalization_plan_01.json'
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(dict(registration=pin(path),watcher=pin(watcher),ref=reg['ref'])))
if __name__=='__main__':main()
