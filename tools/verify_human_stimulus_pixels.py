"""Compare saved MATLAB session frames with the frozen model input fingerprints.

Session arrays and human data stay local. A missing historical session is an
explicit limitation, never replaced with another subject's arrays as proof.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory
from behavioral.contract import PINNED_ANALYSIS_COMMIT


def verify(jobs,state,source_repo,human_root,output):
    jobs,state,source_repo,human_root,output=map(Path,(jobs,state,source_repo,human_root,output))
    if output.exists():raise FileExistsError('Keep every stimulus identity audit')
    job=read(jobs)['jobs'][0];saved=read(state)['jobs'][job['job']]
    if saved['status']!='COMPLETE' or saved['version_number']!=1:raise ValueError('Completed exact CPU audit required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
    p=inv.get('stimulus_audit/pixel_manifest.json');value=read(p)
    requested=job.get('source_request_kernel_slug',job['kernel_slug'])
    if (not inv.value['backup_complete'] or value['status']!='complete' or value['counts']!={'3class':540,'4class':720}
            or value['job']['kernel_slug']!=requested or value['job']['source_sha256']!=job['source_sha256']):
        raise ValueError('Complete preserved source-verified1260 model pixels required')
    if job.get('adopted_without_resubmission'):
        receipt=read(state.parent/'adoption.json')
        if receipt['canonical_ref']!=saved['ref'] or not receipt['source_identity_verified'] or receipt['new_submission_made']:
            raise ValueError('Canonical exact-source adoption receipt differs')
    commit=subprocess.run(['git','-C',str(source_repo),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    if commit!=PINNED_ANALYSIS_COMMIT:raise ValueError('Pinned historical analysis checkout required')
    lookup={(r['task'],r['file_name']):r for r in value['rows']}
    if len(lookup)!=1260:raise ValueError('Stimulus file names duplicated')
    cohort=read(human_root/'cohort.json');records=[];unavailable={}
    for task,expected in [('3class',540),('4class',720)]:
        people=cohort['tasks'][task]['development_subjects']+cohort['tasks'][task]['holdout_subjects'];unavailable[task]=[]
        for person in people:
            number=person.rsplit('subject',1)[1];paths=list((source_repo/'data').rglob(f'subject{number}_{task[0]}-class_session.mat'))
            if not paths:unavailable[task].append(person);continue
            if len(paths)!=1:raise ValueError('Ambiguous historical session pixel source')
            path=paths[0];relative=path.relative_to(source_repo).as_posix()
            committed=subprocess.run(['git','-C',str(source_repo),'rev-parse','HEAD:'+relative],capture_output=True,text=True,check=True).stdout.strip()
            current=subprocess.run(['git','hash-object',str(path)],capture_output=True,text=True,check=True).stdout.strip()
            if committed!=current:raise ValueError('Saved session differs from pinned Git content')
            fields=[f'block{i}_{suffix}' for i in range(1,4) for suffix in ('images','names')]
            mat=loadmat(path,variable_names=fields,simplify_cells=True);seen=set();matched=0;missing=[];different=[]
            for block in range(1,4):
                images,names=mat[f'block{block}_images'],mat[f'block{block}_names']
                if images.dtype!=np.uint8 or images.ndim!=3 or len(images)!=len(names):raise ValueError('Original uint8 stimulus arrays required; no imputation')
                for index,name in enumerate(names):
                    name=str(name)
                    if name in seen:raise ValueError('Duplicate image in one session')
                    seen.add(name);record=lookup.get((task,name))
                    if record is None:missing.append(name);continue
                    array=images[index];digest=hashlib.sha256(array.tobytes(order='C')).hexdigest()
                    if list(array.shape)==record['decoded_shape'] and digest==record['decoded_gray_sha256']:matched+=1
                    else:different.append(dict(file=name,session_pixel_sha256=digest,model_pixel_sha256=record['decoded_gray_sha256'],
                                               session_shape=list(array.shape),model_shape=record['decoded_shape']))
            if len(seen)!=expected:raise ValueError('Historical session image coverage differs')
            records.append(dict(task=task,subject=person,session_file=str(path.resolve()),session_sha256=sha(path),git_blob_sha1=current,
                                expected=expected,matched=matched,missing=missing,different=different))
            print(json.dumps(dict(task=task,subject=person,matched=matched,expected=expected,different=len(different),missing=len(missing))),flush=True)
    report=dict(schema='human_session_to_frozen_model_pixel_audit_v1',records=records,unavailable_sessions=unavailable,
        task_totals={task:dict(subject_sessions=sum(r['task']==task for r in records),matched=sum(r['matched'] for r in records if r['task']==task),
            compared=sum(r['expected'] for r in records if r['task']==task),different=sum(len(r['different']) for r in records if r['task']==task)) for task in ('3class','4class')},
        expected_dataset='yasharrs/eth-animal',expected_dataset_version=32,source_ref=job['kernel_slug'],source_version=1,
        pixel_manifest=str(p.resolve()),pixel_manifest_sha256=sha(p),source_inventory_sha256=sha(inv.path),
        source_notebook_sha256=job['notebook_sha256'],cohort_sha256=sha(human_root/'cohort.json'),human_raw_data_uploaded=False,
        source_commit=commit,historical_capture_commit_still_unknown=True,
        note='Direct uint8 pixel equality for available saved session arrays only. Missing historical session arrays are not inferred from name matches or another subject.')
    write(output,report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','source-repo','human-root','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=verify(a.jobs,a.state,a.source_repo,a.human_root,a.output);print(json.dumps(r['task_totals']))
