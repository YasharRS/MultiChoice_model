"""Read-only reconstruction of one exact native W0 GP package before submission."""
import hashlib, inspect, json, sys
from datetime import datetime, timezone
from pathlib import Path

REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
APPROVED=REPO.parent/'Multichoice_goal38_approved_c119e37'
sys.path.insert(0,str(REPO))
from tools import intrinsic_filtered_wang_gpu as frozen
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock

def pin(path):
    p=Path(path).resolve();b=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def read(path):return json.loads(Path(path).read_bytes())
def require(ok,message):
    if not ok:raise ValueError(message)

def main():
    deployment=BASE/'work/W0_post_R3_GP_n1/mehrdaddolatabadi/w0-intrinsic-766c46f2a75a/deployment.json'
    require(pin(deployment)['sha256']=='f02470a287e74e7c5200f13b24611ec1db48c70257a6c091aa9bf1323ce5eaa9','Prepared deployment changed')
    doc=read(deployment);local=read(deployment.with_name('local_preparation.json'))
    route=read(deployment.with_name('verified_compute_owner_route.json'))
    for receipt in (route['input_route'],route['GP_review'],local['prepared_run'],local['next_request'],local['history'],local['bridge_lock']):
        require(pin(receipt['path'])['sha256']==receipt['sha256'],'Pinned input changed')
    function,source=frozen.prepare_function()
    boundary='    run_dir = Path(output).resolve() / account / slug\n'
    require(source.count(boundary)==1,'Original preparation boundary changed')
    prefix=source.split(boundary)[0]
    prefix+='    return dict(overlays=overlays,capsule=capsule,ctx=ctx,binding=binding,deploy=deploy,slug=slug)\n'
    ns=dict(function.__globals__)
    ns['account_identity']=lambda account: (dict(account=account,profile=account,credential_store='os_keychain') if account=='mehrdaddolatabadi' else (_ for _ in ()).throw(ValueError('Foreign owner')))
    exec(compile(prefix,str(__file__)+':original_builder_read_only','exec'),ns)
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        expected=ns['prepare'](APPROVED,local['prepared_run']['path'],local['next_request']['path'],local['history']['path'],deployment.parents[2],'mehrdaddolatabadi',parent_banks=(),active_deployments=())
    audit=expected['deploy']
    from tools import review_wang_accuracy_dt_native as raw_review
    uploaded=raw_review.verified_uploaded_overlay(doc)
    require(uploaded==expected['overlays'],'Actual uploaded overlay differs from independently reconstructed frozen builder output')
    require(expected['binding']==local['execution_binding'] and expected['slug']==doc['job']['job'],'Native binding or slug differs')
    src=inspect.getsource(audit.notebook)
    marker='    with path.open("x", encoding="utf-8") as out:\n'
    require(src.count(marker)==1,'Notebook writer boundary changed')
    src=src.split(marker)[0]+'    return package, source\n'
    notebook_ns=dict(audit.__dict__)
    exec(compile(src,str(__file__)+':original_notebook_read_only','exec'),notebook_ns)
    package,code=notebook_ns['notebook'](deployment.with_name('fit.ipynb'),expected['capsule'],uploaded,'4class',expected['ctx']['base']['geometry'])
    book=read(doc['notebook']['path'])
    actual_code=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
    require(actual_code==[code] and package==doc['package_sha256'],'Hosted bootstrap differs outside frozen original code')
    metadata=read(deployment.with_name('kernel-metadata.json'))
    require(metadata['is_private'] is True and metadata['enable_gpu'] is True and metadata['enable_tpu'] is False,'Private T4 GPU job required')
    require(metadata['dataset_sources']==['mehrdaddolatabadi/w0-wang-v50-4cb272f46525'] and doc['job']['expected_input_versions']=={'w0-wang-v50-4cb272f46525':{'owner':'mehrdaddolatabadi','version':1}} and not metadata.get('kernel_sources') and not metadata.get('competition_sources') and not metadata.get('model_sources'),'Unexpected uploaded assets')
    require(doc['parents']==[] and local['execution_binding']['fresh_data_batches']==72 and local['execution_binding']['cached_data_batches']==0,'Full fresh reference/candidate pair required')
    request=json.loads(uploaded['accuracy_dt_native_request.json'])
    proposal=read(local['next_request']['path'])['native_request']
    require(request==doc['request'] and all(t['repeat_ids']==[0] for t in request['trials']) and len(request['trials'])==2,'Exact R1 request required')
    for a,b in zip(request['trials'],proposal['trials']):
        require(a==b,'Candidate/reference differs from independently verified GP request')
    require(local['target_values_uploaded'] is False and local['raw_human_uploaded'] is False and local['optimizer_diagnostics_uploaded'] is False,'Local behavioral targets must remain local')
    result=dict(schema='independent_concrete_W0_GP_packet_review_v1',recorded_at=datetime.now(timezone.utc).isoformat(),status='passed',deployment=pin(deployment),GP_review=route['GP_review'],request=local['next_request'],history=local['history'],source=pin(__file__),all_overlay_bytes_reconstructed=True,hosted_code_exact=True,frozen_physics_unchanged=True,fresh_DATA_batches=72,repeat_ids=[0],accepted=False,submissions=0,API_calls=0,private_same_owner_v1_only=True,method='Read-only replay of original package construction; compare all decoded overlay bytes and exact hosted source, never rerun a fit or native simulation.')
    target=IND/'W0_concrete_GP_packet_review_02.json'
    with target.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],review=pin(target))))

if __name__=='__main__':main()
