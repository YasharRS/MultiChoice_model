"""Add an immutable official enable_tpu observation; never edit the old receipt."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
from tools import kaggle_parallel_vision as k
from tools.deploy_sized_wang_hosted_resume import exact_kernel
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    dest=D.with_name('official_runtime_attestation_02.json');assert not dest.exists()
    doc=json.loads(D.read_bytes());old=D.with_name('official_start_attestation.json');result=json.loads(old.read_bytes())
    assert 'enable_tpu' not in result
    with k.account_client(doc['job'],timeout=(10,30)) as client:
        metadata,fp=exact_kernel(client,doc['job']['kernel_slug'],1)
        status=k.status_request(client,doc['job'],1)
    assert metadata.is_private is True and metadata.enable_gpu is True and metadata.enable_tpu is False
    assert metadata.machine_shape=='NvidiaTeslaT4' and fp==doc['source_fingerprint'] and status['status']=='COMPLETE'
    result.update(enable_tpu=metadata.enable_tpu,original_attestation_preserved=pin(old),
        official_exact_server_metadata_fetched=True,checked_at=datetime.now(timezone.utc).isoformat(),
        task_status=status['status'],attestation_fetch_source=pin(__file__),accepted=False)
    with dest.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(attestation=pin(dest),enable_gpu=True,enable_tpu=False,source_fingerprint=fp,status=status['status'])))
if __name__=='__main__':main()
