"""Verify original TEST pixels and frozen activation summaries; no model fitting."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_layer_audit import require
from vision.threshold_sweep import sample_identity


def collect(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output));job=read(jobs)['jobs'][0];saved=read(state)['jobs'][job['job']]
    if output.exists():raise FileExistsError('TEST verification is immutable')
    require(saved['status']=='COMPLETE' and saved['ref']==job['kernel_slug'] and saved['version_number']==1,'Exact complete version required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent);require(inv.value['backup_complete'],'Full published backup required')
    expected=dict(job);expected.pop('notebook_sha256',None);remote=inv.json('remote_job_manifest.json')
    require(remote['job']==expected and remote['snn_training'] is False and remote['human_data_uploaded'] is False,'Remote scientific scope differs')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Submitted bundle changed')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        for name,digest in json.loads(archive.read('source_manifest.json'))['files'].items():require(sha(inv.get('research_code/'+name))==digest,'Published source differs')
    vendor=jobs.parent/'vendor.zip';require(sha(vendor)==job['vendor_sha256'],'Pinned vendor changed')
    with zipfile.ZipFile(vendor) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):require(sha(inv.get('research_code/_vendor/'+name))==hashlib.sha256(archive.read(name)).hexdigest(),'Published dependencies differ')
    prefix='research_outputs/test_activation/';batch=inv.json(prefix+'manifest.json');require(batch['schema']=='activation_test_feature_cache_v1' and batch['status']=='complete' and not batch['snn_training'],'TEST worker incomplete')
    output.mkdir(parents=True);result=dict(schema='verified_activation_test_features_v1',status='verified',tasks={},jobs_manifest_sha256=sha(jobs),inventory_sha256=sha(inv.path),
        verifier_code_sha256=sha(__file__),snn_training=False,test_used_for_selection=False,human_data_used=False)
    for task in job['tasks']:
        path=prefix+task+'/';report=inv.json(path+'cache_manifest.json');threshold=job['thresholds_by_task'][task][0]
        require(report['status']=='complete' and report['weights_unchanged'] and not report['snn_training'] and not report['human_data_used'] and not report['test_used_for_selection'],'Frozen TEST scope differs')
        require(report['profile']=='gray_background' and report['activation_settings']==job['activation_settings'][task] and report['thresholds']==[threshold] and report['gray_blank_events']==0,'Activation profile differs')
        require(report['checkpoint']['checkpoint_sha256']==job['expected_checkpoint_sha256'][task] and report['parameter_sha256']==job['training_audit']['tasks'][task]['parameter_sha256'],'Original convolution weights differ')
        locked=job['locked_train_models'][task];model=Path(locked['model_path'])
        require(sha(model)==locked['model_sha256'] and sha(model.with_suffix('.json'))==locked['metadata_sha256'],'Locked TRAIN mapping changed during TEST extraction')
        target=dict(status='verified',classes=report['classes'],checkpoint_sha256=report['checkpoint']['checkpoint_sha256'],parameter_sha256=report['parameter_sha256'],profile=report['profile'],
            activation_settings=report['activation_settings'],threshold=threshold,locked_train_model=locked,splits={});result['tasks'][task]=target
        for split in ('test_clean','test_noisy'):
            record=report['splits'][split];spec=job['expected_test'][task][split];samples=inv.get(path+split+'/samples.json');rows=read(samples)
            require(len(rows)==record['n']==spec['n'] and sample_identity(rows)==spec['sample_order_sha256'] and record['image_sha256']==spec['image_sha256'],'Original TEST pixels/identity order differ')
            require(all(r['split']==split and r['class_name']==report['classes'][r['label']] for r in rows),'TEST labels/split differ')
            chunks=[];activity=[];offset=0
            for chunk in record['chunks']:
                require(chunk['start']==offset and offset<chunk['stop']<=len(rows),'TEST chunk gap');p=inv.bound(path+chunk['path'],chunk);n=chunk['stop']-offset
                with np.load(p,allow_pickle=False) as a:
                    g,r=a['global_sum'],a['regional_sum'];require(g.shape==(n,30,400) and r.shape==(n,30,400,3,3) and g.dtype==np.uint16 and r.dtype==np.uint8,'TEST event geometry/type differs')
                    require(np.array_equal(r.sum(axis=(-2,-1)),g) and np.all(r.sum(axis=1)<=25) and np.all(g.sum(axis=1)<=225),'TEST first-event/spatial partition differs')
                    activity.extend(g.sum(axis=(1,2)).tolist())
                chunks.append(dict(chunk,local_path=str(p.resolve())));offset=chunk['stop']
            require(offset==len(rows),'TEST coverage incomplete')
            target['splits'][split]=dict(n=len(rows),samples_path=str(samples.resolve()),samples_sha256=sha(samples),chunks=chunks,activity=activity,image_hashes_match_original=True)
        require(report['completed_rows']==job['cache_expected_rows'][task],'Missing TEST rows')
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output);print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']))))
