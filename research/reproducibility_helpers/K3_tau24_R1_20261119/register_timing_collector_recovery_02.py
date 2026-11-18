import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    old=O/'K3_half_tau24_finalizer_01';state=json.loads((old/'runtime.json').read_bytes())
    assert state['status']=='failure_preserved_no_retry' and 'failed' in state['error']
    reg=dict(schema='K3_timing_attestation_recovery_registration_v2',registered_at=datetime.now(timezone.utc).isoformat(),
        local_readonly_diagnostic_only=True,no_new_parameter_or_mapping_selection=True,
        source=pin(I/'run_timing_attestation_recovery_worker_02.py'),launcher=pin(I/'run_registered_readonly_diagnostic_01.py'),
        lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),collector_recovery=pin(I/'collect_timing_attestation_recovery_02.py'),
        deployment=pin(D),inventory=pin(old/'terminal_inventory.json'),new_official_attestation=pin(D.with_name('official_runtime_attestation_02.json')),
        prior_failed_runtime=pin(old/'runtime.json'),prior_failed_log=pin(old/'collect.log'),original_finalization_plan=pin(O/'K3_half_tau24_finalization_plan_01.json'),
        half_support=pin(I/'half_rank_one_preparation_01/half_rank_one_support_01.py'),
        approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),output=str(O/'K3_half_tau24_collector_recovery_02'),
        worker_acquires_numerical_slot=True,shared_slot_owner='Original strict collector, no nested lock in worker',maximum_global_single_thread_workers=2,
        threads_per_worker=1,worker_watchdog_seconds=180,numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),
        cause='Original server attestation serializer omitted enable_tpu. Local metadata already explicitly false. New exact official metadata receipt supplies false; no defaulting or gate relaxation.',
        accepted=False)
    reg['pins']=[reg[key] for key in ('collector_recovery','deployment','inventory','new_official_attestation','prior_failed_runtime','prior_failed_log','original_finalization_plan','half_support')]
    dest=I/'K3_timing_attestation_recovery_registration_02.json'
    with dest.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(dict(registration=pin(dest),output=reg['output'],new_native_runs=0)))
if __name__=='__main__':main()
