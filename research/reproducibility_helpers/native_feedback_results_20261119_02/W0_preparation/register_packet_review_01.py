"""Bind the concrete no-upload packet and its last actual worker ancestry."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    receipt=json.loads((P/'native_preparation_receipt_02.json').read_bytes())
    deployment=pin(receipt['result']['deployment']['path'])
    study=P/'native_study_registration_02.json'
    oldbank=json.loads((O/'W0_post_bottleneck_GP_finalizer_01/native_review_01/verified_bank.json').read_bytes())
    prior=Path(oldbank['deployment']['path']).with_name('local_preparation.json')
    parent=json.loads((P/'registration_01.json').read_bytes())
    record=dict(schema='independent_concrete_W0_feedback_packet_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        source=pin(I/'review_W0_feedback_packet_01.py'),launcher=parent['launcher'],lifecycle=parent['lifecycle'],
        pins=[deployment,pin(study),pin(prior),pin(P/'native_preparation_receipt_02.json')],
        deployment=deployment,study=pin(study),prior_actual_preparation=pin(prior),
        output=str(O/'W0_native_feedback_packet_review_01'),coordination_root=parent['coordination_root'],numerical_python=parent['numerical_python'],
        local_readonly_diagnostic_only=True,worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,worker_watchdog_seconds=120,
        native_contract_tests_passed=9,accepted=False)
    path=P/'packet_review_registration_01.json'
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps(pin(path)))
if __name__=='__main__':main()
