"""Fresh immutable notebook repair: propagate the checked capsule to childPython.

Reuse the exact ready private binary sources; do not recreate datasets, refit,
change any physical source, overwrite a failed notebook or erase failed charges.
"""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import ast
import json
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.build_nmda_charge_nominal_jobs_bin01 import BOOT
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha256_file(path))


def bootstrap():
    if BOOT.count('sys.path.insert(0,str(code))')!=1:raise ValueError('Unknown failed bootstrap source')
    value=BOOT.replace('import json,hashlib,zipfile,sys,subprocess,time,threading',
                       'import json,hashlib,zipfile,sys,subprocess,time,threading,os')
    value=value.replace('sys.path.insert(0,str(code))',
                        "sys.path.insert(0,str(code))\nos.environ['PYTHONPATH']=str(code)")
    reverse=value.replace("\nos.environ['PYTHONPATH']=str(code)",'').replace(
        'import json,hashlib,zipfile,sys,subprocess,time,threading,os',
        'import json,hashlib,zipfile,sys,subprocess,time,threading')
    if ast.dump(ast.parse(reverse))!=ast.dump(ast.parse(BOOT)):
        raise ValueError('Undeclared notebook repair')
    return value


def build(prior_jobs,stamp):
    tick,cpu=time.monotonic(),time.process_time();prior_jobs=Path(prior_jobs).resolve()
    prior=json.loads(prior_jobs.read_text());old_work=ROOT.parent/'work/kaggle_parallel_vision'/prior['run_id']
    failure=json.loads((old_work/'bootstrap_failure_review_01.json').read_text())
    if failure['status']!='verified_technical_failure_preserved':raise ValueError('Cause and all old outputs must be preserved first')
    run='20261031t201300z-nmda-charge-path-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve every corrective preparation')
    target.mkdir(parents=True);work.mkdir(parents=True)
    shutil.copytree(old_work/'source_portable',work/'source_portable')
    jobs=[]
    for old in prior['jobs']:
        ready=json.loads((old_work/'source_uploads'/(old['job']+'.json')).read_text())
        if (ready['status']!='ready_private_v1' or ready['ref']!=old['bundle_input']['ref']
                or ready['bundle_sha256']!=old['bundle_sha256']):raise ValueError('Exact ready private source must be reused')
        job=deepcopy(old);job.pop('notebook_sha256');directory=target/job['job'];directory.mkdir()
        job.update(directory=str(directory),run_id=run,kernel_slug=job['account']+'/'+job['job']+'-'+stamp+'-p1')
        # The source payload and every model/input/readout parameter remain
        # identical. Failed and corrective costs are linked outside the worker.
        cell='JOB_JSON = '+repr(json.dumps(job,separators=(',',':')))+'\n'+bootstrap()
        compile(cell,'corrected_physical_notebook','exec')
        old_meta=json.loads((Path(old['directory'])/'kernel-metadata.json').read_text())
        old_nb=json.loads((Path(old['directory'])/old_meta['code_file']).read_text())
        old_nb['cells'][1]['source']=cell
        notebook=directory/old_meta['code_file'];write_json(notebook,old_nb);job['notebook_sha256']=sha256_file(notebook)
        old_meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1])
        write_json(directory/'kernel-metadata.json',old_meta);write_json(directory/'job-spec.json',job);jobs.append(job)
    manifest=target/'jobs_manifest.json';value=deepcopy(prior);value.update(run_id=run,jobs=jobs);write_json(manifest,value)
    preparation=json.loads((old_work/'preparation.json').read_text())
    preparation.update(status='prepared_not_submitted',run_id=run,jobs=bind(manifest),state=str(work/'deployment.json'),
        prior_failed_jobs=bind(prior_jobs),cause_review=bind(old_work/'bootstrap_failure_review_01.json'),
        original_source_bundle_reused_exact=True,new_source_uploads=0,model_source_changes=0,
        corrective_builder_sha256=sha256_file(__file__),actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick)
    write_json(work/'preparation.json',preparation)
    return preparation


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prior-jobs',type=Path,required=True)
    parser.add_argument('--stamp',required=True);args=parser.parse_args();result=build(args.prior_jobs,args.stamp)
    print(json.dumps({k:result[k] for k in ('status','run_id','jobs','state','source_bundle','new_source_uploads')}))
