"""Freeze the independent verification inputs, including completed process receipts."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def pin(p):
    p=Path(p).resolve();d=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    registration=P/'registration_01.json';producer=json.loads(registration.read_bytes())
    runtime=O/'W0_native_feedback_proposal_01_operational_01/runtime.json'
    assert json.loads(runtime.read_bytes())['status']=='readonly_diagnostic_complete'
    report=O/'W0_native_feedback_proposal_01/report.json'
    assert json.loads(report.read_bytes())['proposal_screen_passed'] is True
    result=dict(schema='independent_W0_native_feedback_proposal_review_registration_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),
        source=pin(I/'review_W0_native_feedback_01.py'),launcher=producer['launcher'],lifecycle=producer['lifecycle'],
        pins=[pin(registration),pin(report),pin(runtime),*producer['pins']],
        producer_registration=pin(registration),producer_report=pin(report),
        output=str(O/'W0_native_feedback_independent_review_01'),
        coordination_root=producer['coordination_root'],numerical_python=producer['numerical_python'],
        local_readonly_diagnostic_only=True,worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,worker_watchdog_seconds=120,
        no_reoptimization_of_candidate=True,dual_certificate_tolerance=1e-8,
        tests_passed=3,test_source=pin(P/'test_dual_review_01.py'),accepted=False)
    path=P/'independent_review_registration_01.json'
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(pin(path)))
if __name__=='__main__':main()
