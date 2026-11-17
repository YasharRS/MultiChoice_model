"""Back up all exact-version artifacts using isolated reusable HTTP sessions.

Authentication for listing stays in Kagitch's per-account SDK context. Signed
file downloads use a separate unauthenticated session per job, retaining TLS
connections while preserving the existing hashes, ranges, locks and receipts.
No notebook is launched, modified or retried by this tool.
"""
from __future__ import annotations
import argparse,json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import requests
from tools.vision_artifacts import inventory_job


class NoAccountAuth(requests.auth.AuthBase):
    def __call__(self,request):
        request.headers.pop('Authorization',None)
        return request


def download_session():
    session=requests.Session()
    session.trust_env=False
    session.auth=NoAccountAuth()
    return session


def one(job,saved,root,*,input_weights_root=None,session_factory=download_session,
        joint_publication=False,recorded_terminal=False,canonical_outputs_only=False,priority_names=()):
    with session_factory() as downloads:
        return inventory_job(job,saved,root,download=True,http_get=downloads.get,
            retain_live=not (joint_publication or recorded_terminal),input_weights_root=input_weights_root,
            joint_publication=joint_publication,recorded_terminal=recorded_terminal,
            canonical_outputs_only=canonical_outputs_only,priority_names=priority_names)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--input-weights-root',type=Path)
    p.add_argument('--joint-publication',action='store_true')
    a=p.parse_args(argv);manifest=json.loads(a.jobs.read_text(encoding='utf-8'))
    state=json.loads(a.state.read_text(encoding='utf-8'))
    if manifest['run_id']!=state['run_id']:raise ValueError('Exact submitted run must match')
    def backup(job):
        result=one(job,state['jobs'].get(job['job'],{}),a.state.parent,
            input_weights_root=a.input_weights_root,joint_publication=a.joint_publication)
        print(json.dumps({k:result.get(k) for k in ('job','status','session_status','available_files','downloaded_files','downloaded_bytes','error')}),flush=True)
        return result
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(backup,manifest['jobs']))
    return int(any(r['status'] in ('read_error','partial') for r in results))


if __name__=='__main__':raise SystemExit(main())
