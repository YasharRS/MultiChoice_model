"""Correct the shared-slot API before any data/score replay; retain attempt01."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
def main():
    old=I/'review_actual_K3_half_tau24_R1_01.py';source=old.read_text(encoding='utf8')
    before="    with life.numerical_slot(life._lock_factory(),Path(reg['coordination_root'])):"
    after="    from tools.monitor_intrinsic_filtered_wang import numerical_slot\n    from tools.kaggle_parallel_vision import state_lock\n    with numerical_slot(state_lock,Path(reg['coordination_root'])):"
    assert source.count(before)==1
    source=source.replace(before,after,1);new=I/'review_actual_K3_half_tau24_R1_02.py'
    with new.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    compile(source,str(new),'exec')
    reg=json.loads((I/'K3_half_tau24_independent_review_registration_01.json').read_bytes())
    reg.update(registered_at=datetime.now(timezone.utc).isoformat(),source=pin(new),output=str(O/'K3_half_tau24_independent_review_02'))
    failure=dict(source=pin(old),runtime=pin(O/'K3_half_tau24_independent_review_01_operational_01/runtime.json'),
        log=pin(O/'K3_half_tau24_independent_review_01_operational_01/readonly_diagnostic.log'),
        cause='Lifecycle numerical_slot requires progress state arguments; data reviewer needs the existing two-argument shared-slot context. Attempt stopped at context construction, before raw/human/score replay.',
        scientific_acceptance_unchanged=True,new_native_runs=0)
    reg['preserved_failed_intake']=failure;reg['pins'] += [failure[k] for k in ('source','runtime','log')]
    dest=I/'K3_half_tau24_independent_review_registration_02.json';put(dest,reg)
    tests=(I/'test_review_actual_K3_half_tau24_R1_01.py').read_text(encoding='utf8').replace('review_actual_K3_half_tau24_R1_01.py','review_actual_K3_half_tau24_R1_02.py')
    with (I/'test_review_actual_K3_half_tau24_R1_02.py').open('x',encoding='utf8',newline='\n') as f:f.write(tests)
    print(json.dumps(dict(registration=pin(dest),failure_preserved=True,parameters_and_numerical_gates_changed=False)))
if __name__=='__main__':main()
