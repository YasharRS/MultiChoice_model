"""Reconcile the exact prior version before spending a fresh GPU session."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from tools import kaggle_parallel_vision as k
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
O=B/'output/filtered_wang_fit_20261118_01'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    dest=O/'K3_timing_prior_exact_status_at_resume_01.json';assert not dest.exists()
    doc=json.loads(D.read_bytes());assert doc['submission']['version_number']==1
    result=dict(schema='exact_prior_timing_status_at_resumption_v1',deployment=pin(D),ref=doc['job']['kernel_slug'],version=1,submissions=0)
    try:
        with k.account_client(doc['job'],timeout=(10,25)) as client:result.update(k.status_request(client,doc['job'],1))
    except Exception as error:result.update(status='observation_unavailable_not_terminal',error=k.error_info(error),checked_at=datetime.now(timezone.utc).isoformat())
    with dest.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
if __name__=='__main__':main()
