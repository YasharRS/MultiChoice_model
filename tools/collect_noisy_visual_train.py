"""Verify TRAIN-only augmented caches and materialize sparse CPU designs."""
from __future__ import annotations
import argparse,json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,vstack,save_npz
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from tools.collect_kaggle_wang_results import Inventory
from bridge.threshold_data import load_threshold_cache
from vision.gray_noise import GrayNoise,stable_seed
from vision.data import source_image_id,parse_noise_level
from vision.noisy_train_cache import extraction_settings


def require(value,message):
    if not value:raise ValueError(message)


def verify_task(inv,job,task,output):
    prefix='research_outputs/noisy_train/'+task+'/'
    summary=dict(status='invalid',task=task,errors=[])
    try:
        report=inv.json(prefix+'cache_manifest.json');audit=job['training_audit']['tasks'][task]
        require(report['status']=='complete' and report['snn_training'] is False and report['human_data_used'] is False,'Task cache incomplete or wrong scope')
        old,template,source=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        profile,activation,thresholds,reference_kind=extraction_settings(job,task);changed=reference_kind=='selected_train_activation_audit'
        require(report['classes']==old['classes'] and report['thresholds']==thresholds and report['profile']==profile,'Class order or settings differ')
        if changed:require(report['activation_settings']==activation and report['gray_blank_events']==0 and report['reference_audit_exact'],'Changed frozen activation settings/blank reference differ')
        require(report['weights_unchanged'] and report['parameter_sha256']==old['provenance']['parameter_sha256'] and report['checkpoint']['checkpoint_sha256']==source['checkpoint_sha256'],'Original SNN weights changed')
        groups=json.loads(inv.get(prefix+'source_groups.json').read_text());clean=old['samples']['train_clean']
        require([g['source_id'] for g in groups]==[s['source_id'] for s in clean]==audit['source_ids'],'TRAIN source identities differ')
        digest=hashlib.sha256(json.dumps([[g['source_id'],g['label'],g['source_sha256'],g['mask_sha256']] for g in groups],sort_keys=True).encode()).hexdigest()
        require(digest==audit['canonical_source_digest'],'Canonical TRAIN source/mask provenance differs')
        forbidden={r['source_id'] for split in ('test_clean','test_noisy') for r in old['samples'][split]}
        require(not forbidden.intersection(g['source_id'] for g in groups),'Visual TEST leaked into augmented TRAIN')
        reference_low=None if changed else load_threshold_cache(ROOT.parent/'work/kaggle_parallel_vision'/(job['round_id']+'-vision-thresholds')/'verified/comparison.json',task,.5,'train_clean')
        representation='global_sum' if changed else template.representation;features=3600 if representation=='regional_sum' else 400
        time_blocks={str(float(t)):[] for t in thresholds};total_blocks={str(float(t)):[] for t in thresholds};rows=[];offset=0
        selected_hashes={name:hashlib.sha256() for name in ('global_sum','regional_sum')};previous_inputs={}
        if changed:
            activation_proof=ROOT.parent/'work/kaggle_parallel_vision'/(job['round_id']+'-excitability')/'verified/comparison.json'
            require(sha(activation_proof)==job['parent_activation_proof_sha256'],'Prior frozen activation proof changed')
            prior_root=ROOT.parent/'work/kaggle_parallel_vision'/(job['source_round_id']+'-noisy-train')
            parent_job=read(ROOT/'dist/kaggle_parallel_vision'/(job['source_round_id']+'-noisy-train')/'jobs_manifest.json')['jobs'][0]
            prior=Inventory(prior_root/'artifact_inventory'/(parent_job['job']+'.json'),parent_job,read(prior_root/'deployment.json')['jobs'][parent_job['job']],prior_root)
            parent_report=prior.json(prefix+'cache_manifest.json')
            for chunk in parent_report['chunks']:
                metadata=prior.get(prefix+chunk['rows']);require(sha(metadata)==chunk['rows_sha256'],'Prior complete TRAIN metadata changed')
                for row in read(metadata):previous_inputs[row['source_id'],row['noise_level']]=row['input']
        for chunk in report['chunks']:
            require(chunk['start']==offset and offset<chunk['stop']<=audit['training_rows'],'Missing/overlapping TRAIN chunk')
            path=inv.bound(prefix+chunk['array'],chunk);metadata=inv.get(prefix+chunk['rows'])
            require(sha(metadata)==chunk['rows_sha256'],'TRAIN row metadata changed')
            part=json.loads(metadata.read_text());n=chunk['stop']-offset
            require(len(part)==n,'TRAIN feature/label row count mismatch')
            for r in part:
                index=r['source_index'];prior=clean[index]
                require(r['training_data'] is True and r['split']=='train_augmented' and r['source_id']==prior['source_id'] and r['label']==prior['label'],'Augmented source/label alignment differs')
                require(r['source_id'] not in forbidden and r['noise_level'] in (0.,*audit['noise_levels']),'Forbidden source/noise in TRAIN')
                if r['noise_level']>0 and task=='3class':
                    a=r['input'];spec=GrayNoise(r['noise_level'],mode=audit['generator']['mode'],seed=audit['generator']['seed'],gray=127,jpeg_quality=95)
                    require(a['kind']=='generated_noisy_TRAIN' and a['source_id']==r['source_id'] and a['spec']==dict(level=spec.level,mode=spec.mode,seed=spec.seed,gray=spec.gray,jpeg_quality=spec.jpeg_quality),'Generated TRAIN noise protocol differs')
                    require(a['derived_seed']==stable_seed(r['source_id'],spec) and a['selected_pixels']==int(np.floor(a['visible_pixels']*spec.level)),'TRAIN seed/pixel count differs')
                elif r['noise_level']>0:
                    require(r['input']['kind']=='existing_noisy_TRAIN' and '/train_noisy/' in r['input']['path'],'Wrong existing noisy TRAIN source')
                    p=Path(r['input']['path'])
                    require(source_image_id(p.name,p.parent.name)==r['source_id'] and parse_noise_level(p.name)==r['noise_level'],'Existing noisy TRAIN filename is misaligned')
                else:require(r['input']['kind']=='original_clean_TRAIN','Clean reference row is not original TRAIN')
                if changed:require(r['input']==previous_inputs[r['source_id'],r['noise_level']],'Image/noise generation differs from the original frozen TRAIN cache')
            with np.load(path,allow_pickle=False) as a:
                previous=None
                for t in thresholds:
                    stem='t'+f'{t:g}'.replace('.','p')+'_';regions=a[stem+'regional_sum'];global_sum=a[stem+'global_sum']
                    require(regions.shape==(n,30,400,3,3) and global_sum.shape==(n,30,400),'TRAIN event shape differs')
                    require(regions.dtype==np.uint8 and global_sum.dtype==np.uint16 and not np.any(regions.sum(axis=1)>25),'TRAIN first-event constraint/dtype differs')
                    require(np.array_equal(regions.sum(axis=(-2,-1)),global_sum),'Regional/global TRAIN mismatch')
                    if previous is not None:require(np.all(regions.sum(axis=1)<=previous),'Higher threshold added spatial events')
                    previous=regions.sum(axis=1)
                    for i,r in enumerate(part):
                        if changed and r['source_id'] in job['reference_source_ids'][task]:
                            selected_hashes['global_sum'].update(np.ascontiguousarray(global_sum[i]).tobytes());selected_hashes['regional_sum'].update(np.ascontiguousarray(regions[i]).tobytes())
                        if not changed and r['noise_level']==0:
                            idx=r['source_index'];ref=reference_low['arrays'] if t==.5 else {name:values['train_clean'] for name,values in old['arrays'].items()}
                            require(np.array_equal(regions[i],ref['regional_sum'][idx]) and np.array_equal(global_sum[i],ref['global_sum'][idx]),'Clean TRAIN cache no longer reproduces reference')
                    values=regions.reshape(n,30,3600) if features==3600 else global_sum
                    if representation=='global_presence':values=(values>0).astype(np.uint8)
                    time_blocks[str(float(t))].append(csr_matrix(values.reshape(n*30,features),dtype=np.uint16))
                    total_blocks[str(float(t))].append(csr_matrix(values.sum(axis=1),dtype=np.uint16))
            rows.extend(part);offset=chunk['stop']
        require(offset==audit['training_rows']==report['completed_rows'],'Incomplete augmented TRAIN coverage')
        expected=[(s['source_id'],level) for s in clean for level in (0.,*audit['noise_levels'])]
        require([(r['source_id'],r['noise_level']) for r in rows]==expected,'TRAIN source/noise order differs')
        if changed:require(all(h.hexdigest()==job['reference_arrays'][task][name+'_sha256'] for name,h in selected_hashes.items()),'Independent selected-source activation reproduction failed')
        destination=output/task;destination.mkdir()
        metadata=destination/'samples.json';write(metadata,[{key:r[key] for key in ('source_id','source_index','label','noise_level','split')} for r in rows])
        designs={}
        for t in thresholds:
            paths={}
            for name,blocks in (('times',time_blocks[str(float(t))]),('totals',total_blocks[str(float(t))])):
                matrix=vstack(blocks,format='csr');path=destination/f't{t:g}_{name}.npz';save_npz(path,matrix)
                paths[name]=dict(path=str(path.resolve()),sha256=sha(path),shape=list(matrix.shape),nnz=int(matrix.nnz))
            designs[str(float(t))]=paths
        summary.update(status='verified',classes=old['classes'],n=len(rows),source_count=len(clean),representation=representation,temporal=False,
            source_origin=audit['noisy_origin'],samples_path=str(metadata.resolve()),samples_sha256=sha(metadata),designs=designs,
            checkpoint_sha256=source['checkpoint_sha256'],parameter_sha256=report['parameter_sha256'],clean_reference_exact=not changed,source_report_sha256=sha(inv.get(prefix+'cache_manifest.json')))
        if changed:summary.update(profile=profile,activation_settings=activation,reference_kind=reference_kind,selected_reference_exact=True,activation_selection_sha256=job['activation_selection_sha256'])
    except (ValueError,KeyError,OSError,IndexError) as exc:summary['errors']=[type(exc).__name__+': '+str(exc)]
    return summary


def collect(jobs,state,output):
    jobs,state,output=map(Path,(jobs,state,output))
    if output.exists():raise FileExistsError(output)
    manifest=read(jobs);deployment=read(state);job=manifest['jobs'][0];saved=deployment['jobs'][job['job']]
    require(saved['status'] in ('COMPLETE','ERROR') and saved['version_number']==1 and saved['ref']==job['kernel_slug'],'Terminal exact version required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent);require(inv.value['backup_complete'],'Full published backup required')
    remote=inv.json('remote_job_manifest.json');expected=dict(job);expected.pop('notebook_sha256',None)
    require(remote['job']==expected and remote['snn_training'] is False and remote['human_data_uploaded'] is False,'Remote source/scope differs')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Source ZIP changed')
    with zipfile.ZipFile(job['bundle_path']) as archive:
        for name,digest in json.loads(archive.read('source_manifest.json'))['files'].items():require(sha(inv.get('research_code/'+name))==digest,'Published source differs')
    vendor=Path(job['bundle_path']).parent/'vendor.zip';require(sha(vendor)==job['vendor_sha256'],'Pinned dependency ZIP changed')
    with zipfile.ZipFile(vendor) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):require(sha(inv.get('research_code/_vendor/'+name))==hashlib.sha256(archive.read(name)).hexdigest(),'Published dependency differs')
    output.mkdir(parents=True)
    result=dict(schema='verified_augmented_train_csr_v1',run_id=manifest['run_id'],tasks={},inventory_sha256=sha(inv.path),
        source_bundle_sha256=job['bundle_sha256'],verifier_code_sha256=sha(__file__),human_data_used=False,snn_training=False,test_training=False)
    for task in job['tasks']:result['tasks'][task]=verify_task(inv,job,task,output)
    result['status']='verified' if all(t['status']=='verified' for t in result['tasks'].values()) else 'partial_or_invalid'
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output);print(json.dumps(dict(status=r['status'],tasks={k:dict(status=v['status'],errors=v['errors']) for k,v in r['tasks'].items()})))
