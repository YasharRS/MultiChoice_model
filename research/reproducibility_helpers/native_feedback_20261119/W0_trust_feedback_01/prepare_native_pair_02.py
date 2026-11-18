"""Repair only a pre-package receipt encoding mismatch; no model/input change."""
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_approved_c119e37')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import w0_native_feedback_gpu as gpu
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2);f.write('\n')
    return pin(p)
def main():
    old=P/'native_study_registration_01.json';study=json.loads(old.read_bytes())
    assert not (B/'work/W0_native_feedback_R1_01').exists()
    failure=dict(schema='W0_prepackage_receipt_serialization_failure_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        registration=pin(old),source=pin(P/'prepare_native_pair_01.py'),
        reason='The registration used path/sha256/bytes receipts but the inherited builder uses path/sha256 receipts. Paths and SHA256 match exactly.',
        observed_host_command_wall_seconds=2.0368387,actual_failed_worker_CPU_seconds=None,
        no_package_created=True,no_remote_submission=True,no_native_or_behavioral_fit=True,
        bound_native_sources_unchanged=True)
    failurepin=put(P/'native_preparation_failure_01.json',failure)
    for k in ('prepared','request'):
        actual=gpu.pin(study[k]['path'])
        assert all(study[k][key]==value for key,value in actual.items())
        study[k]=actual
    study['prior_metadata_failure']=failurepin
    regpin=put(P/'native_study_registration_02.json',study)
    cpu,wall=time.process_time(),time.monotonic()
    try:
        result=gpu.prepare(A,Path(study['prepared']['path']),Path(study['request']['path']),Path(regpin['path']),
            B/'work/W0_native_feedback_R1_01','aahm18766',parent_banks=(),
            active_deployments=[B/'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'])
    except BaseException as error:
        put(P/'native_preparation_failure_02.json',dict(registration=regpin,error=repr(error),process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,submissions=0))
        raise
    receipt=dict(schema='W0_native_feedback_preparation_receipt_v1',registration=regpin,result=result,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,submissions=0,accepted=False)
    put(P/'native_preparation_receipt_02.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
