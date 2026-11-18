import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    reg=dict(schema='independent_actual_K3_tau24_R1_review_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        local_readonly_diagnostic_only=True,no_new_parameter_or_mapping_selection=True,
        source=pin(I/'review_actual_K3_half_tau24_R1_01.py'),launcher=pin(I/'run_registered_readonly_diagnostic_01.py'),
        lifecycle=pin(I/'cpu_terminal_stage_lifecycle_02.py'),scalar_helper=pin(I/'review_actual_shared_K3_half_R3_02.py'),
        collector_recovery=pin(I/'collect_timing_attestation_recovery_02.py'),half_support=pin(I/'half_rank_one_preparation_01/half_rank_one_support_01.py'),
        completed_collection=pin(O/'K3_half_tau24_collector_recovery_02/report.json'),
        approved_repo=str(R.parent/'Multichoice_goal38_approved_c119e37'),coordination_root=str(R.parent/'work/native_intrinsic_observer_coordination'),
        output=str(O/'K3_half_tau24_independent_review_01'),worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,worker_watchdog_seconds=180,
        numerical_python=str(R.parent/'work/vision_runtime/Scripts/python.exe'),accepted=False)
    reg['pins']=[reg[k] for k in ('scalar_helper','collector_recovery','half_support','completed_collection')]
    dest=I/'K3_half_tau24_independent_review_registration_01.json'
    with dest.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(dict(registration=pin(dest))))
if __name__=='__main__':main()
