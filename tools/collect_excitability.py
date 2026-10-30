"""Independently verify the published fixed-weight TRAIN excitability sweep."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import csr_matrix,vstack,save_npz
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory
from tools.collect_layer_audit import require
from vision.excitability import case_id


def collect(jobs,state,output,representation='global_sum'):
    jobs,state,output=map(Path,(jobs,state,output));job=read(jobs)['jobs'][0];saved=read(state)['jobs'][job['job']]
    if output.exists():raise FileExistsError('Keep completed verification immutable')
    require(representation in ('global_sum','regional_sum'),'Unknown spatial summary')
    require(saved['status']=='COMPLETE' and saved['ref']==job['kernel_slug'] and saved['version_number']==1,'Exact completed version required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent);require(inv.value['backup_complete'],'Published backup incomplete')
    expected=dict(job);expected.pop('notebook_sha256',None);remote=inv.json('remote_job_manifest.json')
    require(remote['job']==expected and remote['snn_training'] is False and remote['human_data_uploaded'] is False,'Remote scope differs')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Submitted source bundle changed')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        for name,digest in json.loads(archive.read('source_manifest.json'))['files'].items():require(sha(inv.get('research_code/'+name))==digest,'Published source differs')
    vendor=jobs.parent/'vendor.zip';require(sha(vendor)==job['vendor_sha256'],'Pinned vendor differs')
    with zipfile.ZipFile(vendor) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):require(sha(inv.get('research_code/_vendor/'+name))==hashlib.sha256(archive.read(name)).hexdigest(),'Published dependency differs')
    parent=ROOT.parent/'work/kaggle_parallel_vision'/(job['round_id']+'-layers');parent_jobs=read(ROOT/'dist/kaggle_parallel_vision'/(job['round_id']+'-layers')/'jobs_manifest.json');oldjob=parent_jobs['jobs'][0]
    require(sha(parent/'verified/comparison.json')==job['parent_layer_proof_sha256'],'Parent layer proof changed')
    old=Inventory(parent/'artifact_inventory'/(oldjob['job']+'.json'),oldjob,read(parent/'deployment.json')['jobs'][oldjob['job']],parent)
    root='research_outputs/excitability/';batch=inv.json(root+'manifest.json');require(batch['status']=='complete' and not batch['snn_training'],'Threshold batch incomplete')
    output.mkdir(parents=True);result=dict(schema='verified_frozen_excitability_train_audit_v1',status='verified',tasks={},representation=representation,
        jobs_manifest_sha256=sha(jobs),inventory_sha256=sha(inv.path),verifier_code_sha256=sha(__file__),snn_training=False,human_data_used=False,test_data_used=False)
    for task in job['tasks']:
        prefix=root+task+'/';report=inv.json(prefix+'report.json');audit=job['training_audit']['tasks'][task];grid=job['threshold_grid']
        cases={case_id(a,b,c):dict(conv1_t=a,conv2_t=b,conv3_t=c) for a in grid['conv1'] for b in grid['conv2'] for c in grid['conv3']}
        require(report['status']=='complete' and report['weights_unchanged'] and report['default_forward_exact'] and report['cases']==cases,'Frozen sweep status/grid differs')
        require(report['checkpoint']['checkpoint_sha256']==job['expected_checkpoint_sha256'][task] and report['parameter_sha256']==audit['parameter_sha256'],'SNN weight identity differs')
        require(report['classes']==audit['classes'] and report['profile']=='gray_background','Class order/preprocessing differs')
        require(set(report['synthetic_gray_blank_events'])==set(cases) and not any(report['synthetic_gray_blank_events'].values()),'Blank image creates spikes')
        oldprefix='research_outputs/layers/'+task+'/';oldreport=old.json(oldprefix+'report.json');oldrows=[]
        for chunk in oldreport['profiles']['gray_background']['chunks']:
            path=old.get(oldprefix+'gray_background/'+chunk['rows']);require(sha(path)==chunk['rows_sha256'],'Parent input metadata changed');oldrows.extend(read(path))
        expected_rows=[(r['source_id'],r['label'],r['source_index'],n) for r in job['selected_sources'][task] for n in (0.,*audit['noise_levels'])]
        rows=[];blocks={name:[] for name in cases};totals={name:[] for name in cases};digest={key:hashlib.sha256() for key in job['default_gray_arrays'][task]};offset=0
        for chunk in report['chunks']:
            require(chunk['start']==offset,'Chunk gap');path=inv.get(prefix+chunk['array']);metadata=inv.get(prefix+chunk['rows'])
            require(sha(path)==chunk['sha256'] and sha(metadata)==chunk['rows_sha256'],'Published threshold features changed')
            part=read(metadata);n=len(part);require(n==chunk['n'],'Feature/metadata count differs')
            with np.load(path,allow_pickle=False) as arrays:
                for name,setting in cases.items():
                    g=arrays[name+'_global_sum'];r=arrays[name+'_regional_sum']
                    require(g.shape==(n,30,400) and r.shape==(n,30,400,3,3) and g.dtype==np.uint16 and r.dtype==np.uint8,'Spatial/time/type alignment differs')
                    require(np.array_equal(r.sum(axis=(-2,-1)),g) and np.all(g.sum(axis=1)<=225) and np.all(r.sum(axis=1)<=25),'Partition/first-event spatial bound differs')
                    blocks[name].append(csr_matrix((g if representation=='global_sum' else r).reshape(n,-1)))
                    totals[name].extend(g.sum(axis=(1,2)).tolist())
                    if setting['conv1_t']==10 and setting['conv2_t']==60 and setting['conv3_t'] in (.5,2.):
                        digest[f"t{setting['conv3_t']:g}_global_sum"].update(np.ascontiguousarray(g).tobytes());digest[f"t{setting['conv3_t']:g}_regional_sum"].update(np.ascontiguousarray(r).tobytes())
                for a in grid['conv1']:
                    for b in grid['conv2']:
                        for low,high in zip(grid['conv3'],grid['conv3'][1:]):
                            require(np.all(arrays[case_id(a,b,low)+'_global_sum'].sum(axis=1)>=arrays[case_id(a,b,high)+'_global_sum'].sum(axis=1)),'Higher threshold creates additional first-event locations')
            for i,row in enumerate(part):
                oldrow=oldrows[offset+i]
                require(row['split']=='train_augmented' and row['source_id'] not in audit['forbidden_source_ids'],'TEST leakage')
                require(all(row[key]==oldrow[key] for key in ('source_id','label','source_index','noise_level','split','input')),'Images/noise masks changed from the prior layer audit')
            rows.extend(part);offset+=n
        require([(r['source_id'],r['label'],r['source_index'],r['noise_level']) for r in rows]==expected_rows and offset==report['completed_rows']==report['planned_rows'],'Incomplete TRAIN coverage')
        require(all(h.hexdigest()==job['default_gray_arrays'][task][key] for key,h in digest.items()),'Independent default-threshold reproduction failed')
        folder=output/task/'gray_background';folder.mkdir(parents=True);samples=folder/'samples.json';write(samples,[{key:r[key] for key in ('source_id','label','noise_level','split')} for r in rows]);designs={}
        for name,values in blocks.items():
            x=vstack(values,format='csr');p=folder/(name+'.npz');save_npz(p,x);designs[name]=dict(path=str(p.resolve()),sha256=sha(p),shape=list(x.shape),nnz=int(x.nnz))
        activity=[]
        for name in cases:
            values=np.array(totals[name])
            for noise in (0.,*audit['noise_levels']):
                for label in range(int(task[0])):
                    ids=[i for i,r in enumerate(rows) if r['noise_level']==noise and r['label']==label];v=values[ids]
                    activity.append(dict(setting=name,noise=noise,label=label,n=len(ids),mean_events=float(v.mean()),zero_images=int(np.sum(v==0))))
        result['tasks'][task]=dict(classes=report['classes'],checkpoint_sha256=report['checkpoint']['checkpoint_sha256'],profiles=dict(gray_background=dict(n=len(rows),
            samples_path=str(samples.resolve()),samples_sha256=sha(samples),designs=designs,setting_specs={name:dict(s,representation=representation) for name,s in cases.items()},
            activity=activity,synthetic_gray_frame_control=report['synthetic_gray_blank_events'])))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--representation',choices=('global_sum','regional_sum'),default='global_sum');a=p.parse_args();r=collect(a.jobs,a.state,a.output,a.representation)
    print(json.dumps(dict(status=r['status'],tasks=list(r['tasks']),representation=a.representation)))
