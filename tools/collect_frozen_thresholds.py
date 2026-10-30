"""Verify exact-version original-weight threshold summaries against old arrays."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from tools.collect_kaggle_wang_results import Inventory


def require(value,message):
    if not value:raise ValueError(message)


def collect(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output));manifest=read(jobs);deployment=read(state)
    if output.exists():raise FileExistsError('Keep threshold verification immutable')
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==1,'Wrong threshold deployment')
    job=manifest['jobs'][0];saved=deployment['jobs'][job['job']]
    require(saved.get('status')=='COMPLETE' and saved.get('version_number')==1 and saved.get('ref')==job['kernel_slug'],'Require completed exact version 1')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
    require(inv.value.get('backup_complete'),'Full published backup required')
    remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
    require(remote['job']==expected and remote['status']=='complete' and remote['snn_training'] is False and remote['human_data_uploaded'] is False,'Wrong scientific job/scope')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Immutable source ZIP changed')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        source=json.loads(archive.read('source_manifest.json'))
        for name,digest in source['files'].items():require(sha(inv.get('research_code/'+name))==digest,'Published source differs: '+name)
    vendor=Path(job['bundle_path']).parent/'vendor.zip'
    require(sha(vendor)==job['vendor_sha256'],'Pinned SpykeTorch archive changed')
    with zipfile.ZipFile(vendor) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):
                require(sha(inv.get('research_code/_vendor/'+name))==hashlib.sha256(archive.read(name)).hexdigest(),'Published SpykeTorch dependency differs: '+name)
    prefix='research_outputs/thresholds/';report=inv.json(prefix+'threshold_manifest.json')
    require(report['status']=='complete' and report['job']==expected and report['snn_training'] is False and report['human_data_used'] is False,'Incomplete threshold worker or wrong provenance')
    require(report['geometry']==[30,400,15,15] and report['thresholds']==[.5,1.,2.,4.] and report['profile']=='v31_reference','Wrong geometry/preprocessing/thresholds')
    for name,spec in report['files'].items():inv.bound(prefix+name,spec)
    result=dict(schema='verified_frozen_thresholds_v1',status='verified',run_id=manifest['run_id'],ref=job['kernel_slug'],version=1,
        inventory_path=str(inv.path.resolve()),inventory_sha256=sha(inv.path),source_bundle_sha256=job['bundle_sha256'],
        thresholds=report['thresholds'],tasks={},snn_training=False,human_fitting=False)
    for task in ('3class','4class'):
        old,_,provenance=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task);record=report['tasks'][task]
        require(record['classes']==old['classes'],'Class order differs')
        require(record['weights_unchanged'] and record['parameter_sha256']==old['provenance']['parameter_sha256'] and record['checkpoint']['checkpoint_sha256']==provenance['checkpoint_sha256'],'Original SNN parameters changed')
        task_result=dict(classes=record['classes'],checkpoint_sha256=provenance['checkpoint_sha256'],parameter_sha256=record['parameter_sha256'],splits={})
        for split,spec in record['splits'].items():
            rows=json.loads(inv.get(prefix+task+'/'+split+'/samples.json').read_text());reference=old['samples'][split]
            require(len(rows)==len(reference)==spec['n'],'Sample coverage differs')
            for actual,prior in zip(rows,reference):
                require(all(actual[key]==prior[key] for key in ('relative_path','label','source_id','noise_level')),'Image/class/noise ordering differs')
            offset=0;activity={f'{t:g}':dict(zero_images=0,events=0) for t in report['thresholds']};chunks=[];diagnostics=[]
            for chunk in spec['chunks']:
                require(chunk['start']==offset and offset<chunk['stop']<=len(rows),'Missing/overlapping chunk coverage')
                path=inv.bound(prefix+chunk['path'],chunk);n=chunk['stop']-offset
                with np.load(path,allow_pickle=False) as arrays:
                    previous=None
                    for t in report['thresholds']:
                        key=f'{t:g}';stem='t'+key.replace('.','p')+'_';regional=arrays[stem+'regional_sum'];global_sum=arrays[stem+'global_sum']
                        require(regional.shape==(n,30,400,3,3) and regional.dtype==np.uint8 and global_sum.shape==(n,30,400) and global_sum.dtype==np.uint16,'Wrong summary shape/dtype')
                        require(not np.any(regional.sum(axis=1)>25) and np.array_equal(regional.sum(axis=(-2,-1)),global_sum),'Repeated events or spatial partition mismatch')
                        accumulated=regional.sum(axis=1)
                        if previous is not None:require(np.all(accumulated<=previous),'Increasing threshold created additional spatial events')
                        previous=accumulated
                        if t==2:
                            require(np.array_equal(global_sum,old['arrays']['global_sum'][split][offset:chunk['stop']]) and np.array_equal(regional,old['arrays']['regional_sum'][split][offset:chunk['stop']]),'Reference threshold differs from archived features')
                        totals=global_sum.sum(axis=(1,2));activity[key]['events']+=int(totals.sum());activity[key]['zero_images']+=int(np.count_nonzero(totals==0))
                        for i,count in enumerate(totals):diagnostics.append(dict(index=offset+i,threshold=t,events=int(count)))
                chunks.append(dict(chunk,local_path=str(path.resolve())));offset=chunk['stop']
            require(offset==len(rows) and activity==spec['activity'],'Incomplete coverage or inconsistent activity summary')
            task_result['splits'][split]=dict(n=len(rows),samples_path=str(inv.get(prefix+task+'/'+split+'/samples.json').resolve()),
                samples_sha256=sha(inv.get(prefix+task+'/'+split+'/samples.json')),chunks=chunks,activity=activity,image_diagnostics=diagnostics,reference_exact=True)
        require(set(task_result['splits'])=={'train_clean','test_clean','test_noisy'},'Missing data split')
        result['tasks'][task]=task_result
    output.mkdir(parents=True);write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output);print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']))))
