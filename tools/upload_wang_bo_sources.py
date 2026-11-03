"""One isolated, journaled private base+code-patch transfer per account."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,copy,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.upload_private_wang_bundles import upload,validate
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.vision_artifacts import sha256_file

def source_jobs(job):
    result=[]
    for kind,path,spec in (('base',job['pilot_base_bundle_path'],job['bundle_input']),('patch',job['private_patch_path'],job['private_patch_input'])):
        item=copy.deepcopy(job);item.update(job=job['job']+'-'+kind,bundle_path=path,bundle_input=spec,bundle_sha256=spec['sha256'])
        validate(item);result.append(item)
    return result

def run(jobs,state,proof):
    jobs,state,proof=map(lambda p:Path(p).resolve(),(jobs,state,proof));root=state.parent
    manifest=json.loads(jobs.read_text());p=json.loads(proof.read_text())
    if p['status']!='verified_not_submitted' or p['jobs_manifest']!={'path':str(jobs),'sha256':sha256_file(jobs)}:raise ValueError('Independent assembled input preflight required')
    record=root/'source_upload_controller.json'
    if record.exists():raise FileExistsError('Reconcile existing uploader before any new attempt')
    folder=root/'private_sources';folder.mkdir();tick=time.monotonic();items=[s for j in manifest['jobs'] for s in source_jobs(j)]
    write_json(root/'source_inputs.json',dict(schema='private_source_transfer_inputs_v1',jobs=items,notebooks_submitted=False))
    value=dict(status='running',pid=os.getpid(),jobs_manifest=str(jobs),preflight_sha256=sha256_file(proof),results=[],notebook_submissions=0)
    def save(**fields):value.update(fields,wall_seconds=time.monotonic()-tick);write_json(record,value)
    def one(job):
        results=[]
        try:
            for artifact in source_jobs(job):
                journal=folder/(artifact['job']+'.json');r=upload(artifact,journal)
                # upload may return its record or write it as the authoritative journal.
                r=json.loads(journal.read_text());results.append(dict(ref=r['ref'],status=r['status'],journal=str(journal)))
                if r['status']!='ready_private_v1':raise ValueError('Private source not ready; reconcile before any repeat')
            return dict(account=job['account'],status='ready',sources=results)
        except Exception as exc:return dict(account=job['account'],status='needs_review',error=type(exc).__name__,sources=results)
    with state_lock(record):
        save()
        with ThreadPoolExecutor(max_workers=6) as pool:
            for r in pool.map(one,manifest['jobs']):value['results'].append(r);save();print(json.dumps(r),flush=True)
        save(status='ready' if all(x['status']=='ready' for x in value['results']) else 'needs_review')
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('jobs','state','proof'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=run(a.jobs,a.state,a.proof);raise SystemExit(0 if r['status']=='ready' else 2)
