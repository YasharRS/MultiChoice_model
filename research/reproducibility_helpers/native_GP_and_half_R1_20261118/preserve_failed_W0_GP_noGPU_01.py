"""Preserve exact failed runtime before changing compute owner; never submit."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy
from tools.backup_vision_outputs import one
from tools.deploy_sized_wang_hosted_resume import exact_kernel
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
DEP=BASE/'work/W0_post_R3_GP_n1/mehrdaddolatabadi/w0-intrinsic-766c46f2a75a/deployment.json'
def pin(path):
    p=Path(path).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def save(path,doc):
    with Path(path).open('x',encoding='utf8') as f:json.dump(doc,f,indent=2);f.write('\n')
def main():
    doc=json.loads(DEP.read_bytes());job=doc['job']
    prior=DEP.parent/'artifact_inventory'/(job['job']+'.json')
    save(IND/'W0_GP_first_failure_prior_inventory_01.json',json.loads(prior.read_bytes()))
    with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
        metadata,fp=exact_kernel(client,job['kernel_slug'],1)
        status=deploy.kaggle.status_request(client,job,1)
    assert status['status']=='ERROR' and fp==doc['source_fingerprint']
    inv=one(job,dict(doc['submission'],**status),DEP.parent,recorded_terminal=True,canonical_outputs_only=False)
    logs=inv['log_backup'];assert pin(logs['local_path'])['sha256']==logs['sha256']
    events=json.loads(Path(logs['local_path']).read_bytes());text=''.join(e.get('data','') for e in events)
    assert "No such file or directory: 'nvidia-smi'" in text and 'prepare_kaggle_cuda' in text
    assert inv['downloaded_files']==inv['available_files'] and not inv.get('errors')
    for row in inv['files']:
        assert pin(row['local_path'])['sha256']==row['sha256']
    proof=dict(schema='native_W0_runtime_no_GPU_failure_review_v1',status='terminal_technical_failure_preserved',recorded_at=datetime.now(timezone.utc).isoformat(),deployment=pin(DEP),official_status=status,exact_server_source=dict(source_fingerprint=fp,is_private=metadata.is_private,enable_gpu=metadata.enable_gpu,enable_tpu=metadata.enable_tpu,machine_shape=metadata.machine_shape),inventory=pin(prior),published_file_count=inv['available_files'],preserved_file_count=inv['downloaded_files'],all_listed_files_rehashed=True,log=pin(logs['local_path']),notebook_source=doc['notebook'],demonstrated_cause='The requested private T4 runtime failed before CUDA setup at invocation of nvidia-smi: executable absent. Official exact metadata requested GPU; hardware access was not actually obtained. This is a compute environment failure, not a negative parameter fit.',runtime_GPU_access_confirmed=False,native_simulation_started=False,native_DATA_paths=0,objective_J=None,actual_GPU_device_seconds=None,authoritative_billed_wall_seconds=None,quote_GPU_seconds=10000,quote_is_charge=False,standing_technical_retry_applicable=True,repair='Migrate the identical numerical request to the previously successful registered GPU owner aahm18766 after fresh quota and private-capsule readback. Do not repeat on the failed owner or change model/parameters/acceptance.',prior_observer_PID=17700,prior_observer_stopped_after_exact_ERROR_reconciliation=True,raw_human_uploaded=False,accepted=False,source=pin(__file__))
    path=IND/'W0_GP_no_GPU_failure_review_01.json';save(path,proof)
    print(json.dumps(dict(review=pin(path),status=proof['status'],preserved_files=inv['downloaded_files'])))
if __name__=='__main__':main()
