"""Grant the user's six accounts Viewer access to an explicit project inventory.

Use Kaggle's IAM service; never change code, notebook versions, visibility,
existing higher roles or resource ownership. Verify resource reads using each
account's isolated credentials and retain per-resource before/after evidence.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import account_client,write_json,error_info,now,notebook_fingerprint,normalize_kernel_ref

ALLOWED={'yasharrs','yasharrshahir','yshahir','thisisyrs','aahm18766','ibrainbytes'}
VIEWER='CANONICAL_ROLE_VIEWER'


def identity(member):
    for kind in ('user','group','organization'):
        value=member.get(kind)
        if value and value.get('id') is not None:return kind,value['id']
    return 'opaque',json.dumps(member,sort_keys=True)


def viewer_patch(policy,user_ids):
    """Only replace the Viewer binding; preserve groups and every existing role."""
    owner=identity(policy['owner']);present={identity(p) for b in policy['bindings'] for p in b['members']}
    viewers=[copy.deepcopy(p) for b in policy['bindings'] if b['role']==VIEWER for p in b['members']]
    missing=[i for i in sorted(set(user_ids)) if ('user',i)!=owner and ('user',i) not in present]
    viewers.extend({'user':{'id':i}} for i in missing)
    return dict(bindings=[dict(role=VIEWER,members=viewers)]),missing


def preserved(before,after,ids):
    if identity(before['owner'])!=identity(after['owner']):raise ValueError('Resource owner changed')
    old={(b['role'],identity(m)) for b in before['bindings'] for m in b['members']}
    new={(b['role'],identity(m)) for b in after['bindings'] for m in b['members']}
    if not old<=new:raise ValueError('Existing permissions were not preserved')
    accessible={member for role,member in new}|{identity(after['owner'])}
    if not {('user',i) for i in ids}<=accessible:raise ValueError('Some requested accounts still lack access')


def require_recipient(account,owner,expected_id):
    user=owner.get('user') or {};avatar=user.get('avatar') or {}
    name=user.get('userName') or avatar.get('userName')
    if user.get('id')!=expected_id or not isinstance(name,str) or name.lower()!=account.lower():
        raise ValueError('Recipient ID does not match the authenticated account owner')


def validate_principals(plan):
    """A label in an inventory cannot authorize access for a different user ID."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    from kagglesdk.security.types.iam_service import GetIamPolicyRequest
    from kagglesdk.security.types.security_types import KaggleResourceId,KaggleResourceType
    verified=[]
    for account,entry in plan['verified_account_principals'].items():
        ref=entry['identity_notebook']
        if not ref.startswith(account+'/'):raise ValueError('Identity notebook owner differs from recipient')
        with account_client(dict(account=account,profile=entry['profile']),timeout=(10,35)) as c:
            request=ApiGetKernelRequest();request.user_name,request.kernel_slug=ref.split('/',1)
            notebook=c.kernels.kernels_api_client.get_kernel(request)
            resource=KaggleResourceId();resource.id=notebook.metadata.id;resource.type=KaggleResourceType.KAGGLE_RESOURCE_TYPE_KERNELS
            q=GetIamPolicyRequest();q.resource_id=resource
            owner=c.security.iam_client.get_iam_policy(q).to_dict(ignore_defaults=False)['owner']
            require_recipient(account,owner,entry['id']);verified.append(dict(account=account,id=entry['id'],checked_at=now()))
    return verified


def resource_info(client,kind,ref):
    owner,slug=ref.split('/',1)
    if kind=='datasets':
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        q=ApiGetDatasetRequest();q.owner_slug,q.dataset_slug=owner,slug
        r=client.datasets.dataset_api_client.get_dataset(q)
        return dict(id=r.id,private=r.is_private,version=r.current_version_number)
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    q=ApiGetKernelRequest();q.user_name,q.kernel_slug=owner,slug;r=client.kernels.kernels_api_client.get_kernel(q)
    normalize_kernel_ref(r.metadata.ref,ref)
    return dict(id=r.metadata.id,private=r.metadata.is_private,version=r.metadata.current_version_number,
                source_fingerprint=notebook_fingerprint(r.blob.source))


def grant(kind,ref,plan,audit_root):
    from kagglesdk.security.types.iam_service import GetIamPolicyRequest,SetIamPolicyRequest,IamPolicy
    from kagglesdk.security.types.security_types import KaggleResourceId,KaggleResourceType
    owner=ref.split('/')[0];profiles=plan['verified_account_principals'];ids=[p['id'] for p in profiles.values()]
    path=audit_root/kind/(hashlib.sha256(ref.encode()).hexdigest()[:20]+'.json')
    record=dict(kind=kind,ref=ref,accounts=plan['accounts'],requested_role='VIEWER',started_at=now(),status='checking')
    if path.exists():
        original=path.read_bytes();digest=hashlib.sha256(original).hexdigest()
        history=path.parent/'history'/(path.stem+'_'+digest[:16]+'.json');history.parent.mkdir(parents=True,exist_ok=True)
        if not history.exists():history.write_bytes(original)
        record['prior_audit']=dict(path=str(history),sha256=digest)
    def stamp(**details):
        record.update(details);write_json(path,record)
    try:
        with account_client(dict(account=owner,profile=profiles[owner]['profile']),timeout=(10,35)) as c:
            before=resource_info(c,kind,ref);stamp(metadata_before=before)
            if before['private']:
                rid=KaggleResourceId();rid.id=before['id']
                rid.type=(KaggleResourceType.KAGGLE_RESOURCE_TYPE_DATASETS if kind=='datasets' else KaggleResourceType.KAGGLE_RESOURCE_TYPE_KERNELS)
                q=GetIamPolicyRequest();q.resource_id=rid
                policy=c.security.iam_client.get_iam_policy(q).to_dict(ignore_defaults=False)
                patch,missing=viewer_patch(policy,ids);stamp(policy_before=policy,accounts_to_add=missing)
                if missing:
                    request=SetIamPolicyRequest();request.resource_id=rid;request.policy=IamPolicy.from_dict(patch)
                    stamp(status='setting_viewers_once')
                    try:c.security.iam_client.set_iam_policy(request)
                    except Exception as exc:
                        # An unknown response never causes an automatic second
                        # write. Read the same policy to reconcile the outcome.
                        stamp(write_response_error=error_info(exc))
                after_policy=c.security.iam_client.get_iam_policy(q).to_dict(ignore_defaults=False)
                preserved(policy,after_policy,ids);stamp(policy_after=after_policy)
            else:stamp(public_resource_no_permission_change=True)
            after=resource_info(c,kind,ref)
            if after!=before:raise ValueError('Privacy, notebook code/version or dataset version changed')
            stamp(metadata_after=after,status='verifying_each_account')
        verification=[]
        for account in plan['accounts']:
            with account_client(dict(account=account,profile=profiles[account]['profile']),timeout=(10,35)) as c:
                info=resource_info(c,kind,ref)
                if info!=before:raise ValueError('Account read differs from the same owned resource')
                if kind=='datasets':
                    from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetFilesRequest
                    q=ApiListDatasetFilesRequest();q.owner_slug,q.dataset_slug=ref.split('/',1)
                    q.dataset_version_number=before['version'];q.page_size=1
                    c.datasets.dataset_api_client.list_dataset_files(q)
                verification.append(dict(account=account,read_verified=True,checked_at=now()))
                stamp(account_verification=verification)
        stamp(status='verified_all_accounts',privacy_preserved=True,versions_preserved=True,existing_roles_preserved=True,finished_at=now())
    except Exception as exc:stamp(status='needs_review',error=error_info(exc),finished_at=now())
    return record


def run(plan_path,audit_root,kind='all',limit=None):
    plan=json.loads(Path(plan_path).read_text());audit_root=Path(audit_root);audit_root.mkdir(parents=True,exist_ok=True)
    if set(plan['accounts'])!=ALLOWED or set(plan['verified_account_principals'])!=ALLOWED or plan['role']!='READER':
        raise ValueError('Only the six explicitly authorized project accounts may be added as Viewers')
    ids=[v['id'] for v in plan['verified_account_principals'].values()]
    if len(set(ids))!=6 or any(type(i) is not int or i<=0 for i in ids):raise ValueError('Six verified distinct Kaggle user identities required')
    write_json(audit_root/'recipient_verification.json',dict(status='verified',accounts=validate_principals(plan)))
    pairs=[(k,ref) for k in ('datasets','notebooks') if kind in ('all',k) for ref in plan[k]]
    if any(ref.count('/')!=1 or ref.split('/')[0] not in ALLOWED for k,ref in pairs):raise ValueError('Resource outside the owned project scope')
    if limit is not None:pairs=pairs[:limit]
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(grant,k,ref,plan,audit_root):(k,ref) for k,ref in pairs}
        for future in as_completed(pending):
            r=future.result();results.append(r)
            print(json.dumps({k:r.get(k) for k in ('kind','ref','status','error')}),flush=True)
    report=dict(status='verified' if all(r['status']=='verified_all_accounts' for r in results) else 'incomplete',
        scope=plan['scope'],accounts=plan['accounts'],resources=len(results),verified=sum(r['status']=='verified_all_accounts' for r in results),
        needs_review=[dict(kind=r['kind'],ref=r['ref'],error=r.get('error')) for r in results if r['status']!='verified_all_accounts'],
        checked_at=now(),raw_credentials_included=False)
    write_json(audit_root/('summary_'+kind+('_limited' if limit else '')+'.json'),report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--kind',choices=('all','datasets','notebooks'),default='all');p.add_argument('--limit',type=int)
    a=p.parse_args();r=run(a.plan,a.audit,a.kind,a.limit);print(json.dumps(r));raise SystemExit(0 if r['status']=='verified' else 2)
