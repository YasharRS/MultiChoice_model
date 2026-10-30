"""Verify TRAIN layer-event summaries and save sparse diagnostic designs."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import csr_matrix,vstack,save_npz
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory


def require(v,message):
    if not v:raise ValueError(message)


def collisions(rows,hashes,k):
    counts={}
    for row,digest in zip(rows,hashes):counts.setdefault(digest,np.zeros(k,dtype=int))[row['label']]+=1
    return dict(n=len(rows),unique_first_event_codes=len(counts),observed_code_classification_bound=float(sum(x.max() for x in counts.values())/len(rows)),
        scope='Same-sample optimistic bound for exact first-event codes; not a decoder, universal SNN bound or generalization claim')


def collect(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output));manifest=read(jobs);deployment=read(state);job=manifest['jobs'][0];saved=deployment['jobs'][job['job']]
    if output.exists():raise FileExistsError('Layer-audit verification is immutable')
    require(saved['status']=='COMPLETE' and saved['ref']==job['kernel_slug'] and saved['version_number']==1,'Completed exact version required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent);require(inv.value['backup_complete'],'Complete published backup required')
    remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
    require(remote['job']==expected and remote['snn_training'] is False and remote['human_data_uploaded'] is False,'Remote source/scope differs')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        require(sha(job['bundle_path'])==job['bundle_sha256'],'Code bundle changed')
        for name,digest in json.loads(archive.read('source_manifest.json'))['files'].items():require(sha(inv.get('research_code/'+name))==digest,'Published code differs')
    vendor=Path(job['bundle_path']).parent/'vendor.zip';require(sha(vendor)==job['vendor_sha256'],'Pinned dependency bundle changed')
    with zipfile.ZipFile(vendor) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):require(sha(inv.get('research_code/_vendor/'+name))==hashlib.sha256(archive.read(name)).hexdigest(),'Published dependency differs')
    root='research_outputs/layers/';batch=inv.json(root+'manifest.json');require(batch['status']=='complete' and batch['snn_training'] is False,'Layer batch incomplete')
    output.mkdir(parents=True);result=dict(schema='verified_frozen_layer_train_audit_v1',status='verified',tasks={},jobs_manifest_sha256=sha(jobs),inventory_sha256=sha(inv.path),
        verifier_code_sha256=sha(__file__),snn_training=False,human_data_used=False,test_data_used=False)
    for task in job['tasks']:
        p=root+task+'/';report=inv.json(p+'report.json');k=int(task[0]);selected=job['selected_sources'][task];audit=job['training_audit']['tasks'][task]
        require(report['status']=='complete' and report['weights_unchanged'] and report['parameter_sha256']==audit['parameter_sha256'] and
            report['checkpoint']['checkpoint_sha256']==job['expected_checkpoint_sha256'][task],'Frozen layer weights or coverage differ')
        require(report['classes']==audit['classes'],'Layer class order differs')
        expected_rows=[(r['source_id'],r['label'],r['source_index'],n) for r in selected for n in (0.,*audit['noise_levels'])]
        target=dict(classes=report['classes'],profiles={},checkpoint_sha256=report['checkpoint']['checkpoint_sha256']);result['tasks'][task]=target
        for profile,record in report['profiles'].items():
            rows=[];blocks={};totals={};hashes={str(layer):[] for layer in (1,2,3)};offset=0
            digest={key:hashlib.sha256() for key in job['reference_selected_arrays'][task]}
            for chunk in record['chunks']:
                require(chunk['start']==offset,'Layer chunk gap');path=inv.get(p+profile+'/'+chunk['array']);metadata=inv.get(p+profile+'/'+chunk['rows'])
                require(sha(path)==chunk['sha256'] and sha(metadata)==chunk['rows_sha256'],'Layer chunk changed')
                part=read(metadata);n=len(part);require(n==chunk['n'],'Layer metadata/feature rows differ')
                with np.load(path,allow_pickle=False) as a:
                    for name,channels,side in (('l1',4,262),('l2',400,30),('l3',400,15),('l3low',400,15)):
                        r=a[name+'_regional_sum'];g=a[name+'_global_sum']
                        require(r.shape==(n,30,channels,3,3) and g.shape==(n,30,channels) and r.dtype.kind in 'ui' and g.dtype.kind in 'ui','Layer summary shape/type differs')
                        require(np.array_equal(r.sum(axis=(-2,-1)),g) and np.all(g.sum(axis=1)<=side*side),'Layer partition or first-event bound differs')
                        blocks.setdefault(name,[]).append(csr_matrix(r.reshape(n,-1),dtype=np.uint16));totals.setdefault(name,[]).extend(g.sum(axis=(1,2)).tolist())
                    for i,row in enumerate(part):
                        require(row['split']=='train_augmented' and row['source_id'] not in audit['forbidden_source_ids'],'TEST leakage in layer diagnostic')
                        for layer,channels,side in ((1,4,262),(2,400,30),(3,400,15)):
                            info=row['layers'][str(layer)];require(info['shape']==[30,channels,side,side],'Full layer geometry differs')
                            hashes[str(layer)].append(info['full_first_event_sha256'])
                            require(info['total_events']==totals['l'+str(layer)][offset+i],'Full-code and pooled activity differ')
                        if profile=='v31_reference' and row['noise_level']==0:
                            for t,name in ((.5,'l3low'),(2.,'l3')):
                                for kind,dtype in (('global_sum',np.uint16),('regional_sum',np.uint8)):
                                    digest[f't{t:g}_'+kind].update(np.ascontiguousarray(a[name+'_'+kind][i],dtype=dtype).tobytes())
                rows.extend(part);offset+=n
            require([(r['source_id'],r['label'],r['source_index'],r['noise_level']) for r in rows]==expected_rows,'Layer TRAIN source/class/noise order differs')
            require(offset==record['n']==len(expected_rows),'Layer coverage differs')
            if profile=='v31_reference':require(all(h.hexdigest()==job['reference_selected_arrays'][task][key] for key,h in digest.items()),'Layer path does not reproduce archived clean Conv3')
            if profile=='gray_background':require(all(v['total_events']==0 for v in record['synthetic_gray_frame_control'].values()),'Gray-background blank creates false activity')
            folder=output/task/profile;folder.mkdir(parents=True);samples=folder/'samples.json'
            write(samples,[{key:r[key] for key in ('source_id','label','noise_level','split')} for r in rows]);designs={}
            for name,values in blocks.items():
                x=vstack(values,format='csr');path=folder/(name+'.npz');save_npz(path,x)
                designs[name]=dict(path=str(path.resolve()),sha256=sha(path),shape=list(x.shape),nnz=int(x.nnz))
            activity=[]
            for level in (0.,*audit['noise_levels']):
                ids=[i for i,r in enumerate(rows) if r['noise_level']==level];subset=[rows[i] for i in ids]
                for layer in (1,2,3):
                    values=np.array(totals['l'+str(layer)])[ids]
                    activity.append(dict(layer=layer,noise=level,mean_events=float(values.mean()),zero_images=int(np.sum(values==0)),
                        **collisions(subset,[hashes[str(layer)][i] for i in ids],k)))
            target['profiles'][profile]=dict(n=len(rows),samples_path=str(samples.resolve()),samples_sha256=sha(samples),designs=designs,
                activity=activity,synthetic_gray_frame_control=record['synthetic_gray_frame_control'])
        require(set(target['profiles'])==set(job['profiles']),'A preprocessing profile is missing')
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output);print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']))))
