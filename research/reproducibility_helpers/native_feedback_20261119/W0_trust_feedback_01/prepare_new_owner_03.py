"""Move an unsubmitted packet to a verified free owner; physics stays byte-exact."""
import hashlib,json,os,sys,time
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_approved_c119e37')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project');O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent;OWNER='mehrdaddolatabadi'
sys.path.insert(0,str(R))
from tools import w0_native_feedback_gpu as gpu
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2);f.write('\n')
    return pin(p)
def main():
    for n in ('01','02'):
        previous=read(O/('W0_native_feedback_dispatch_'+n)/'runtime.json')
        assert previous['submissions']==0 and previous['intent_exists'] is False
    quota=read(P/'alternative_quota_01.json')
    assert next(x for x in quota['rows'] if x['account']==OWNER)['unreserved_seconds']>=7000
    study=read(P/'native_study_registration_02.json');study.update(owner=OWNER,
        unsubmitted_owner_migration_from='aahm18766',new_owner_quota_probe=pin(P/'alternative_quota_01.json'),
        prior_readonly_admission_failures=[pin(O/('W0_native_feedback_dispatch_'+n)/'runtime.json') for n in ('01','02')],
        new_owner_route_source=pin(__file__),physical_point_and_inputs_unchanged=True)
    registration=put(P/'native_study_registration_03.json',study)
    function,source=gpu.prepare_function()
    def identity(owner):
        assert owner==OWNER
        return dict(account=OWNER,profile=OWNER,credential_store='os_keychain')
    function.__globals__['account_identity']=identity
    cpu,wall=time.process_time(),time.monotonic()
    result=function(A,Path(study['prepared']['path']),Path(study['request']['path']),Path(registration['path']),
        B/'work/W0_native_feedback_R1_owner03',OWNER,parent_banks=(),active_deployments=[])
    old=read(P/'native_preparation_receipt_02.json')['result']
    assert result['physics_source_sha256']==old['physics_source_sha256']
    assert result['execution_binding']['fresh_data_batches']==72 and result['cache_parent_ancestry']==[]
    record=dict(schema='W0_native_feedback_verified_free_owner_preparation_v1',registration=registration,result=result,
        original_unsubmitted_preparation=pin(P/'native_preparation_receipt_02.json'),only_owner_route_changed=True,
        no_shared_credential_changes=True,process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
        submissions=0,accepted=False)
    receipt=put(P/'native_preparation_receipt_03.json',record)
    print(json.dumps(dict(receipt=receipt,deployment=result['deployment'],account=OWNER,submissions=0)))
if __name__=='__main__':main()
