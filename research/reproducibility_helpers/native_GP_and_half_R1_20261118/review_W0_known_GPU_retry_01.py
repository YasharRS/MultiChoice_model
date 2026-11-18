"""Independently prove the corrective packet changes only compute routing."""
import hashlib,inspect,json,sys
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
APPROVED=REPO.parent/'Multichoice_goal38_approved_c119e37'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
sys.path.insert(0,str(APPROVED))
from tools import deploy_wang_accuracy_dt as deploy
from tools import review_wang_accuracy_dt_native as raw_review
def read(path):return json.loads(Path(path).read_bytes())
def pin(path):
    p=Path(path).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def main():
    old_path=BASE/'work/W0_post_R3_GP_n1/mehrdaddolatabadi/w0-intrinsic-766c46f2a75a/deployment.json'
    dep=BASE/'work/W0_post_R3_GP_retry_n1/aahm18766/w0-intrinsic-e530d6155147/deployment.json'
    assert pin(dep)['sha256']=='192ffbad8ea79aa30c64e2878b313d5e9f5b237135288daf010998f686c331f8'
    previous=IND/'W0_concrete_GP_packet_review_02.json';failure=IND/'W0_GP_no_GPU_failure_review_01.json'
    assert pin(previous)['sha256']=='e96c732e593c94c8fd1c48e4b2841bbaa39a813d3c2314631e39fb01197e7543'
    assert pin(failure)['sha256']=='840f12c8c1e5e57ce72b77395b2f2e0e9cbce6900a369f830b3656b0d25642de'
    a,b=read(old_path),read(dep);oa,ob=raw_review.verified_uploaded_overlay(a),raw_review.verified_uploaded_overlay(b)
    assert a['request']==b['request'] and a['plan']['sha256']==b['plan']['sha256'] and a['original_payload']==b['original_payload']
    assert set(oa)==set(ob)
    changed=[name for name in oa if oa[name]!=ob[name]]
    assert changed==['adaptive_execution_binding.json']
    ba,bb=map(json.loads,(oa[changed[0]],ob[changed[0]]));bb['ref']=ba['ref'];assert ba==bb
    assert b['parents']==[] and b['job']['account']=='aahm18766' and b['job']['kernel_slug']=='aahm18766/w0-intrinsic-e530d6155147'
    assert b['job']['expected_input_versions']=={'w0-wang-v50-4cb272f46525':{'owner':'aahm18766','version':1}}
    local=read(dep.with_name('local_preparation.json'));src=inspect.getsource(deploy.notebook)
    boundary='    with path.open("x", encoding="utf-8") as out:\n';assert src.count(boundary)==1
    ns=dict(deploy.__dict__);exec(compile(src.split(boundary)[0]+'    return package, source\n',str(__file__)+':read_only_notebook','exec'),ns)
    prepared=read(local['prepared_run']['path']);baseline=read(local['baseline_bank']['path'])
    # Geometry is fixed in the exact native job metadata, independent of owner.
    def assigned(source,target):
        import ast
        tree=ast.parse(source)
        return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==target for t in n.targets))
    book=read(b['notebook']['path']);code=''.join(next(c['source'] for c in book['cells'] if c['cell_type']=='code'))
    capsule=local['source_capsule'];package,reconstructed=ns['notebook'](dep.with_name('fit.ipynb'),capsule,ob,'4class',{'geometry_sha256':assigned(code,'GEOMETRY_SHA256')})
    assert reconstructed==code and package==b['package_sha256']
    meta=read(dep.with_name('kernel-metadata.json'));assert meta['enable_gpu'] is True and meta['enable_tpu'] is False and meta['is_private'] is True and meta['machine_shape']=='NvidiaTeslaT4'
    assert meta['dataset_sources']==['aahm18766/w0-wang-v50-4cb272f46525'] and meta['kernel_sources']==[] and meta['competition_sources']==[]
    for key in ('next_request','history','bridge_lock','target','prepared_run'):
        assert local[key]['sha256']==read(old_path.with_name('local_preparation.json'))[key]['sha256']
    result=dict(schema='independent_routing_only_W0_GPU_corrective_packet_review_v1',status='passed',recorded_at=datetime.now(timezone.utc).isoformat(),deployment=pin(dep),prior_concrete_review=pin(previous),prior_technical_failure=pin(failure),same_request_parameters_streams_inputs_physics=True,all_worker_bytes_identical=True,only_changed_overlay=changed[0],only_changed_binding_field='ref',hosted_code_reconstructed=True,owner='aahm18766',prior_successful_GPU_job='aahm18766/w0-intrinsic-667fe46cd669',private_same_owner_capsule=True,API_calls=0,submissions=0,accepted=False,source=pin(__file__))
    target=IND/'W0_GP_known_GPU_retry_review_01.json'
    with target.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='passed',review=pin(target))))
if __name__=='__main__':main()
