"""Repair only the demonstrated missing independent-review metadata field."""
import ast,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
P=Path(__file__).resolve().parent
O=B/'output/filtered_wang_fit_20261118_01'
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(path):return json.loads(Path(path).read_bytes())
def save(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def main():
    oldpath=P/'actual_result_review_registration_01.json';old=read(oldpath)
    runtime=O/'W0_sensory_variance_fixed_independent_native_review_01_operational_01/runtime.json'
    failed=read(runtime);assert failed['status']=='failure_preserved_no_retry'
    stage=failed['stages'][0]
    assert stage['worker_confirmed_exited'] and stage['launcher_confirmed_exited'] and stage['exit_code']==1
    log=Path(stage['log']['path']);assert "KeyError: 'approved_repo'" in log.read_text(encoding='utf8')
    source=Path(old['source']['path']);assert pin(source)==old['source']
    tree=ast.parse(source.read_text(encoding='utf8'))
    keys=sorted({node.slice.value for node in ast.walk(tree) if isinstance(node,ast.Subscript)
        and isinstance(node.value,ast.Name) and node.value.id=='reg'
        and isinstance(node.slice,ast.Constant) and isinstance(node.slice.value,str)})
    missing=[key for key in keys if key not in old];assert missing==['approved_repo'],missing
    plan=read(O/'W0_sensory_variance_fixed_finalization_plan_01.json')
    approved=Path(plan['approved_repo']).resolve();assert approved.is_dir()
    cause=dict(schema='W0_independent_review_metadata_intake_failure_v1',status='cause_verified',
        recorded_at=datetime.now(timezone.utc).isoformat(),failed_registration=pin(oldpath),
        failed_runtime=pin(runtime),failed_log=pin(log),unchanged_review_source=pin(source),
        reviewer_required_metadata_keys=keys,original_missing_metadata=missing,
        added_field_source=pin(O/'W0_sensory_variance_fixed_finalization_plan_01.json'),
        GPU_outputs_and_completed_bank_unchanged=True,new_native_run_needed=False,
        acceptance_scoring_and_guard_code_unchanged=True,failed_review_CPU_seconds_unknown=True,
        failure_wall_clock_receipt=stage['finished_at'],accepted=False)
    causepath=P/'independent_review_metadata_failure_01.json';save(causepath,cause)
    fixed=dict(old,approved_repo=str(approved),registered_at=datetime.now(timezone.utc).isoformat(),
        output=str(O/'W0_sensory_variance_fixed_independent_native_review_02'),
        demonstrated_metadata_repair=pin(causepath),registration_repair_source=pin(__file__))
    assert all(key in fixed for key in keys)
    assert {k:v for k,v in fixed.items() if k in old and k not in ('output','registered_at')}=={
        k:v for k,v in old.items() if k not in ('output','registered_at')}
    assert fixed['source']==old['source'] and fixed['pins']==old['pins']
    fixedpath=P/'actual_result_review_registration_02.json';save(fixedpath,fixed)
    save(P/'metadata_registration_AST_verification_01.json',dict(status='passed',
        required_keys=keys,old_missing=missing,new_missing=[],source_unchanged=True,
        scoring_performed=False,repair_registration=pin(fixedpath),accepted=False))
    print(json.dumps(dict(registration=pin(fixedpath),cause=pin(causepath),scoring_performed=False)))
if __name__=='__main__':main()
