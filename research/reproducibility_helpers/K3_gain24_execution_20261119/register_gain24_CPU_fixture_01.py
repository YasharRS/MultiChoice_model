"""Prepare a six-case, eight-isolated-replica technical check; no DATA fitting."""
import copy,hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';OLD=B/'work/K3_half_timing_native_preparation_01';P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import shared_half_gain24_fixture as fixture
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    root=P/'CPU_fixture_source_01';root.mkdir()
    path=root/'sized_kinetic_validation.py'
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(fixture.overlay((R.parent/'Multichoice_goal38_approved_c119e37/decision/sized_kinetic_validation.py').read_bytes().decode()))
    worker=(OLD/'check_timing_CPU_fixture_01.py').read_text(encoding='utf8')
    a="{'default','mixed_ab','mixed_ba','target_tau24_ab','target_tau24_ba'}";assert worker.count(a)==1
    worker=worker.replace(a,"{'default','mixed_ab','mixed_ba','target_tau24_ab','target_tau24_ba','target_tau24_pair'}",1)
    a="('mixed_ab','target_tau24_ab','target_tau24_ba')";assert worker.count(a)==1
    worker=worker.replace(a,"('mixed_ab','target_tau24_ab','target_tau24_ba','target_tau24_pair')",1)
    worker=worker.replace('one_tau24_technical_CPU_fixture_receipt_v1','gain24_six_case_technical_CPU_fixture_receipt_v1')
    wp=P/'check_gain24_CPU_fixture_01.py'
    with wp.open('x',encoding='utf8',newline='\n') as f:f.write(worker)
    lp=P/'launch_gain24_CPU_fixture_01.py'
    with lp.open('xb') as f:f.write((OLD/'launch_timing_CPU_fixture_01.py').read_bytes())
    reg=copy.deepcopy(json.loads((OLD/'CPU_fixture_registration_01.json').read_bytes()))
    reg.update(schema='gain24_six_case_technical_CPU_fixture_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),worker=pin(wp),launcher=pin(lp),fixture=pin(path),
        output=str(O/'K3_gain24_CPU_fixture_01'),purpose='Retain original five cases plus simultaneous tau24/tau24 and eight isolated CPU replicas; no behavioral fit or DATA trajectories.')
    reg['pins']=[reg['worker'],reg['launcher'],reg['fixture'],reg['lifecycle'],
        pin(R/'tools/shared_half_gain24_fixture.py'),pin(R/'tools/fixed_half_head_timing_fixture.py'),
        pin(R/'decision/synaptic_precision_graph.py'),pin(R/'decision/synaptic_precision.py')]
    dest=P/'CPU_fixture_registration_01.json'
    with dest.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(dict(registration=pin(dest),cases=sorted(fixture.CASES),native_DATA_paths=0)))
if __name__=='__main__':main()
