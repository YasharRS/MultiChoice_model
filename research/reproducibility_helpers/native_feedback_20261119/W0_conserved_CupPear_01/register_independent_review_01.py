"""Freeze a one-shot no-fit independent arithmetic review before execution."""
from datetime import datetime, timezone
import hashlib,json
from pathlib import Path

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent

def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def main():
    source=I/'review_W0_conserved_CupPear_01.py'
    producer_registration=P/'registration_01.json'
    producer=json.loads(producer_registration.read_bytes())
    report=O/'W0_conserved_CupPear_control_01/report.json'
    runtime=O/'W0_conserved_CupPear_control_01_operational_01/runtime.json'
    r=json.loads(runtime.read_bytes())
    assert r['status']=='readonly_diagnostic_complete' and all(s['confirmed_exited'] for s in r['stages'])
    output=O/'W0_conserved_CupPear_independent_review_01'
    assert not output.exists() and not Path(str(output)+'_operational_01').exists()
    record=dict(schema='W0_conservative_link_independent_review_registration_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),source=pin(source),
        launcher=producer['launcher'],lifecycle=producer['lifecycle'],
        producer_registration=pin(producer_registration),producer_report=pin(report),
        pins=[pin(producer_registration),pin(report),pin(runtime),*producer['pins']],
        output=str(output),coordination_root=producer['coordination_root'],
        numerical_python=producer['numerical_python'],
        local_readonly_diagnostic_only=True,worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,
        worker_watchdog_seconds=120,absolute_tolerance=1e-12,
        prior_intake_reused_but_transfer_recomputed_by_independent_scalar_fsum=True,
        producer_transfer_function_not_imported=True,
        tests_passed=8,test_source=pin(P/'test_independent_conserved_review_01.py'),
        no_new_fit_or_native_run=True,accepted=False)
    path=P/'independent_review_registration_01.json'
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(record,stream,indent=2);stream.write('\n')
    print(json.dumps(pin(path)))

if __name__=='__main__':main()
