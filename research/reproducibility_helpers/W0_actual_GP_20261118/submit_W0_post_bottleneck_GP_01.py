"""Submit the single independently reviewed exact W0 GP request, never a grid."""
import hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy

BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
DEP=BASE/'work/W0_post_bottleneck_GP_n1/aahm18766/w0-intrinsic-c358f4261792/deployment.json'
QUOTE=7000
def pin(path):
    p=Path(path).resolve();b=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def require(ok,message):
    if not ok:raise ValueError(message)
def new_json(path,body):
    with Path(path).open('x',encoding='utf8') as f:json.dump(body,f,indent=2);f.write('\n')

def main():
    gp=IND/'W0_post_bottleneck_GP_independent_review_03.json'
    package=IND/'W0_post_bottleneck_GP_packet_review_01.json'
    require(pin(gp)['sha256']=='1a6b48523bced25623b4b700d2a4492c78cc819ac19b6fbd21669293c7908934','Exact GP review changed')
    require(pin(package)['sha256']=='287937c57ef4db9fa89e5cc17f477362a80e6481d687fb71715dea896cd094dc','Concrete packet review changed')
    require(pin(DEP)['sha256']=='6d6879907ea28c02c36f85a832fcd942a664cc612db38fd75e5f3b9679f304c3','Prepared deployment changed: reconcile instead of resubmitting')
    sealed=json.loads(DEP.read_bytes());local=json.loads(DEP.with_name('local_preparation.json').read_bytes())
    forecast=local['future_execution_output_forecast_bytes']+local['storage']['active_remaining_forecast_bytes']+512*2**20
    free=shutil.disk_usage(DEP.parent).free
    require(free>=forecast,'Insufficient complete-output and recovery reserve')
    before=DEP.with_name('prepared_deployment_before_submission_01.json')
    with before.open('xb') as f:f.write(DEP.read_bytes())
    registration=dict(schema='single_actual_W0_post_R3_GP_native_execution_v1',recorded_at=datetime.now(timezone.utc).isoformat(),status='authorized_ready_for_unique_submission',deployment_before_submission=pin(before),GP_review=pin(gp),concrete_package_review=pin(package),proposal_report=pin(OUT/'W0_post_bottleneck_GP_01/proposal_report.json'),next_request=pin(OUT/'W0_post_bottleneck_GP_01/next_request.json'),history=pin(OUT/'W0_post_bottleneck_GP_01/history.json'),source=pin(__file__),ref=sealed['job']['kernel_slug'],version=1,owner='aahm18766',fresh_DATA_batches=72,all_images=720,native_reference_candidate_paths=1440,repeat_ids=[0],private=True,quote_GPU_seconds=QUOTE,quote_is_actual_charge=False,storage_free_bytes=free,required_output_and_save_reserve_bytes=forecast,parameters=sealed['request']['trials'][1]['parameters'],fixed_head=True,GP_predictions_are_not_results=True,selection_guards_unchanged=True,raw_human_uploaded=False,target_values_uploaded=False,accepted=False)
    old_inventory=json.loads((OUT/'W0_post_R3_GP_retry_observer_01/terminal_inventory.json').read_bytes())
    old_deployment=json.loads((BASE/'work/W0_post_R3_GP_retry_n1/aahm18766/w0-intrinsic-e530d6155147/deployment.json').read_bytes())
    require(old_inventory['session_status']=='COMPLETE' and old_inventory['backup_complete'] is True,'Previous job must be terminal and preserved')
    elapsed_upper=(datetime.fromisoformat(old_inventory['terminal_status_checked_at'])-datetime.fromisoformat(old_deployment['submission']['submitted_at'])).total_seconds()
    require(2*elapsed_upper < QUOTE,'Quote must exceed twice the latest same-owner full-pair elapsed time including startup, controls and compilation')
    registration.update(policy=pin(REPO/'research/W0_POST_BOTTLENECK_GP_POLICY_20261118.json'),
        prior_actual_native_review=pin(IND/'actual_W0_post_R3_GP_R1_review_01.json'),
        completed_bottleneck_review=pin(OUT/'W0_GP_tradeoff_diagnostic_02/report.json'),
        repeat_noise_review=pin(IND/'W0_GP_actual_repeat_noise_review_01.json'),
        previous_exact_terminal_inventory=pin(OUT/'W0_post_R3_GP_retry_observer_01/terminal_inventory.json'),
        previous_same_owner_elapsed_upper_seconds=elapsed_upper,
        quota_quote_basis='7000 account-quota seconds exceeds 2x the measured last same-owner full R1 pair including all startup/control/compile phases. This is an operational admission forecast, not a scientific cap, device charge or guaranteed runtime.',
        actual_plateau_rounds_retained=2,one_additional_native_R1_after_completed_bottleneck_review=True,
        automatic_following_submission=False,scientific_cost_clock_head_bounds_and_guards_unchanged=True)
    new_json(REPO/'research/W0_POST_BOTTLENECK_GP_EXECUTION_20261118.json',registration)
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
