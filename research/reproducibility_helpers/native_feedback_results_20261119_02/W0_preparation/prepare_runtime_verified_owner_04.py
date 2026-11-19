"""Cause-verified owner migration after a terminal, pre-native allocation failure."""
import hashlib,json,os,sys,time
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_approved_c119e37')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project');O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent;OWNER='yasharkhiabanian'
sys.path.insert(0,str(R))
from tools import w0_native_feedback_gpu as gpu
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2);f.write('\n')
    return pin(p)
def main():
    failure_path=O/'W0_native_feedback_failed_owner_review_01/report.json';failure=read(failure_path)
    assert failure['actual_terminal_status']=='ERROR' and failure['fresh_native_DATA_paths']==0
    assert failure['same_account_prior_run_has_same_missing_GPU_tool_failure'] is True
    private=read(P/'YPK_W0_private_input_01.json')
    assert private['status']=='verified_private_v1' and private['plan']['account']==OWNER
    assert private['plan']['file']['sha256']=='4cb272f465253c6ecc6d3bb7f6c6d269cb7aa165aa72f16ab895daff664892f3'
    healthy=read(O/'K3_gain24_independent_review_01/report.json')
    assert healthy['status']=='passed' and healthy['files_rehashed']==370
    assert read(healthy['verified_bank']['path'])['deployment']['path'].find(OWNER)>=0
    study=read(P/'native_study_registration_03.json');study.update(owner=OWNER,
        technical_retry_of_preserved_pre_native_failure=pin(failure_path),
        same_owner_runtime_GPU_success=pin(O/'K3_gain24_independent_review_01/report.json'),
        exact_private_input_route=pin(P/'YPK_W0_private_input_01.json'),
        new_owner_route_source=pin(__file__),physical_point_and_inputs_unchanged=True)
    registration=put(P/'native_study_registration_04.json',study)
    function,source=gpu.prepare_function()
    def identity(owner):
        assert owner==OWNER
        return dict(account=OWNER,profile=OWNER,credential_store='os_keychain')
    function.__globals__['account_identity']=identity
    cpu,wall=time.process_time(),time.monotonic()
    result=function(A,Path(study['prepared']['path']),Path(study['request']['path']),Path(registration['path']),
        B/'work/W0_native_feedback_R1_owner04',OWNER,parent_banks=(),active_deployments=[])
    old=read(P/'native_preparation_receipt_03.json')['result']
    assert result['physics_source_sha256']==old['physics_source_sha256']
    assert result['execution_binding']['fresh_data_batches']==72 and result['cache_parent_ancestry']==[]
    record=dict(schema='W0_feedback_runtime_verified_owner_preparation_v1',registration=registration,result=result,
        prior_failed_owner_preparation=pin(P/'native_preparation_receipt_03.json'),only_owner_route_changed=True,
        no_shared_credential_changes=True,process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
        submissions=0,accepted=False)
    receipt=put(P/'native_preparation_receipt_04.json',record)
    print(json.dumps(dict(receipt=receipt,deployment=result['deployment'],account=OWNER,submissions=0)))
if __name__=='__main__':main()
