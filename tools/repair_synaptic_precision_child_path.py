"""Fresh notebook identity for a proven child-path packaging failure only.

Reuse exact private binary datasets/source, physical parameters and all seeds.
The failed versions, payloads, charges and code are retained unchanged.
"""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import ast
import json
import os
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha256_file(p))


def repaired_bootstrap(original):
    old='import json,hashlib,zipfile,sys,subprocess,time,threading'
    needle='sys.path.insert(0,str(code))'
    if original.count(old)!=1 or original.count(needle)!=1 or "os.environ['PYTHONPATH']" in original:
        raise ValueError('Only the independently observed missing child path may be repaired')
    repaired=original.replace(old,old+',os').replace(needle,needle+"\nos.environ['PYTHONPATH']=str(code)")
    reverse=repaired.replace(needle+"\nos.environ['PYTHONPATH']=str(code)",needle).replace(old+',os',old)
    if ast.dump(ast.parse(reverse))!=ast.dump(ast.parse(original)):raise ValueError('Undeclared scientific/bootstrap change')
    return repaired


def build(prior_jobs,stamp):
    cpu,tick=time.process_time(),time.monotonic();prior_jobs=Path(prior_jobs).resolve()
    prior=json.loads(prior_jobs.read_text());old_work=ROOT.parent/'work/kaggle_parallel_vision'/prior['run_id']
    proof=old_work/'bootstrap_failure_review_01.json';failure=json.loads(proof.read_text())
    if failure['status']!='verified_technical_failure_preserved' or failure['jobs_manifest']!=bind(prior_jobs):
        raise ValueError('Independently demonstrated cause and fully preserved old outputs required')
    controller=json.loads((old_work/'synaptic_controller.json').read_text())
    if controller['status']!='technical_failure_preserved' or controller.get('child_pid'):
        raise ValueError('No duplicate controller/download or unknown old worker')
    run='goal30-synapse-path-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve prior corrective preparations')
    target.mkdir(parents=True);work.mkdir(parents=True)
    source=old_work/'source_portable';foreign=work/'cold_child_working';foreign.mkdir()
    probe="from pathlib import Path;import sys;import behavioral.research.synaptic_precision_nominal as w;import decision.synaptic_precision_validation as v;root=Path(sys.argv[1]).resolve();assert Path(w.__file__).resolve().is_relative_to(root);assert Path(v.__file__).resolve().is_relative_to(root);print('COLD_CHILD_IMMUTABLE_IMPORTS_PASS')"
    environment=dict(os.environ);environment.pop('PYTHONPATH',None)
    command=[str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-c',probe,str(source)]
    absent=subprocess.run(command,cwd=foreign,env=environment,capture_output=True,text=True,timeout=60)
    if absent.returncode==0:raise ValueError('Cold negative control unexpectedly imports source; investigate environment')
    (work/'unpatched_child_import.log').write_text(absent.stdout+absent.stderr,encoding='utf-8')
    environment['PYTHONPATH']=str(source)
    repaired=subprocess.run(command,cwd=foreign,env=environment,capture_output=True,text=True,timeout=60)
    (work/'repaired_child_import.log').write_text(repaired.stdout+repaired.stderr,encoding='utf-8')
    if repaired.returncode or 'COLD_CHILD_IMMUTABLE_IMPORTS_PASS' not in repaired.stdout:
        raise ValueError('Actual cold child import still fails; never submit an unchanged error')
    jobs=[]
    for old in prior['jobs']:
        ready=json.loads((old_work/'source_uploads'/(old['job']+'.json')).read_text())
        if ready['status']!='ready_private_v1' or ready['bundle_sha256']!=old['bundle_sha256']:
            raise ValueError('Identical ready private source must be reused')
        if sha256_file(old['bundle_path'])!=old['bundle_sha256']:raise ValueError('Original source ZIP changed')
        job=deepcopy(old);job.pop('notebook_sha256');directory=target/job['job'];directory.mkdir()
        job.update(directory=str(directory),run_id=run,kernel_slug=job['account']+'/'+job['job']+'-'+stamp+'-p1')
        metadata=json.loads((Path(old['directory'])/'kernel-metadata.json').read_text())
        notebook=json.loads((Path(old['directory'])/metadata['code_file']).read_text())
        body=notebook['cells'][1]['source'];body=''.join(body) if isinstance(body,list) else body
        first,bootstrap=body.split('\n',1)
        if not first.startswith('JOB_JSON = '):raise ValueError('Unknown fixed job serialization')
        notebook['cells'][1]['source']='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\n'+repaired_bootstrap(bootstrap)
        ast.parse(notebook['cells'][1]['source'])
        path=directory/metadata['code_file'];write_json(path,notebook);job['notebook_sha256']=sha256_file(path)
        metadata.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1])
        write_json(directory/'kernel-metadata.json',metadata);write_json(directory/'job-spec.json',job);jobs.append(job)
    manifest=target/'jobs_manifest.json';value=deepcopy(prior);value.update(run_id=run,jobs=jobs);write_json(manifest,value)
    result=dict(status='repaired_prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),
        state=str(work/'deployment.json'),prior_failed_jobs=bind(prior_jobs),failure_review=bind(proof),
        original_source_bundle_reused_exact=True,new_source_uploads=0,model_source_changes=0,
        cold_child_negative_and_repaired_positive=True,prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        new_human_fits=0,human_fit_accepted=False,protected_best_changed=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior-jobs',type=Path,required=True)
    p.add_argument('--stamp',required=True);a=p.parse_args();print(json.dumps(build(a.prior_jobs,a.stamp)))
