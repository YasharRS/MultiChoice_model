"""Submit the single independently reviewed exact W0 GP request, never a grid."""
import hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy

BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
DEP=BASE/'work/W0_post_R3_GP_retry_n1/aahm18766/w0-intrinsic-e530d6155147/deployment.json'
QUOTE=10000
def pin(path):
    p=Path(path).resolve();b=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def require(ok,message):
    if not ok:raise ValueError(message)
def new_json(path,body):
    with Path(path).open('x',encoding='utf8') as f:json.dump(body,f,indent=2);f.write('\n')

def main():
    gp=IND/'W0_post_R3_GP_independent_review_01.json'
    package=IND/'W0_GP_known_GPU_retry_review_01.json'
    require(pin(gp)['sha256']=='8c0190c96abc9429f7af2e138a3b96c37a25639f1929cc5cde26a53ebb03ddbf','Exact GP review changed')
    require(pin(package)['sha256']=='1c42283f74c35d5f0af48b2eb94148b8dc339b94476284b4126c770d3043bc82','Concrete packet review changed')
    require(pin(DEP)['sha256']=='192ffbad8ea79aa30c64e2878b313d5e9f5b237135288daf010998f686c331f8','Prepared deployment changed: reconcile instead of resubmitting')
    sealed=json.loads(DEP.read_bytes());local=json.loads(DEP.with_name('local_preparation.json').read_bytes())
    forecast=local['future_execution_output_forecast_bytes']+local['storage']['active_remaining_forecast_bytes']+512*2**20
    free=shutil.disk_usage(DEP.parent).free
    require(free>=forecast,'Insufficient complete-output and recovery reserve')
    before=DEP.with_name('prepared_deployment_before_submission_01.json')
    with before.open('xb') as f:f.write(DEP.read_bytes())
    registration=dict(schema='single_actual_W0_post_R3_GP_native_execution_v1',recorded_at=datetime.now(timezone.utc).isoformat(),status='authorized_ready_for_unique_submission',deployment_before_submission=pin(before),GP_review=pin(gp),concrete_package_review=pin(package),proposal_report=pin(OUT/'W0_post_R3_GP_01/proposal_report.json'),next_request=pin(OUT/'W0_post_R3_GP_01/next_request.json'),history=pin(OUT/'W0_post_R3_GP_01/history.json'),source=pin(__file__),ref=sealed['job']['kernel_slug'],version=1,owner='aahm18766',fresh_DATA_batches=72,all_images=720,native_reference_candidate_paths=1440,repeat_ids=[0],private=True,quote_GPU_seconds=QUOTE,quote_is_actual_charge=False,storage_free_bytes=free,required_output_and_save_reserve_bytes=forecast,parameters=sealed['request']['trials'][1]['parameters'],fixed_head=True,GP_predictions_are_not_results=True,selection_guards_unchanged=True,raw_human_uploaded=False,target_values_uploaded=False,accepted=False)
    failure=IND/'W0_GP_no_GPU_failure_review_01.json'
    require(pin(failure)['sha256']=='840f12c8c1e5e57ce72b77395b2f2e0e9cbce6900a369f830b3656b0d25642de','Prior failure review changed')
    registration.update(prior_technical_failure=pin(failure),same_parameters_and_inputs=True,routing_only_corrective_run=True,original_terminal_status='ERROR')
    new_json(REPO/'research/W0_POST_R3_GP_RETRY_EXECUTION_20261118.json',registration)
    old=deploy.remote_preflight
    def exact_preflight(doc):
        result=old(doc)
        require(result['gpu_seconds_remaining']>=QUOTE,'Actual account quota is below conservative full-pair quote')
        return result
    deploy.remote_preflight=exact_preflight
    result=deploy.submit(DEP)
    status=result['submission']
    new_json(DEP.with_name('submitted_exact_v1_01.json'),dict(checked_at=datetime.now(timezone.utc).isoformat(),deployment=pin(DEP),submission=status,GP_review=pin(gp),concrete_package_review=pin(package),accepted=False))
    print(json.dumps(dict(ref=result['job']['kernel_slug'],status=status['status'],version=status['version_number'],deployment=pin(DEP))))

if __name__=='__main__':main()
