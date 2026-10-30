"""Lock a TRAIN-screened activation variant before full visual TRAIN extraction.

This is a separate frozen-weight vision branch. It never changes sensory
inputs of already submitted Wang searches and reads no human responses or TEST.
"""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import nbformat
from behavioral.pilot.common import read,write,sha,artifact
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS
from tools.build_research_vision_jobs import SMOKE,supervised_body
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_t4_vision_retry import GPU_IMAGE


def build(round_id,source_round):
    sweep=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-excitability');proof=sweep/'verified/comparison.json';verified=read(proof)
    if verified['status']!='verified' or verified['representation']!='global_sum':raise ValueError('Require independently verified global TRAIN activation sweep')
    parent=read(ROOT/'dist/kaggle_parallel_vision'/(source_round+'-noisy-train')/'jobs_manifest.json')['jobs'][0]
    used,attempts=previous_costs(round_id,'yshahir')
    if used+3600>14400:raise ValueError('Third-account cumulative round budget would be exceeded')
    run_id=round_id+'-activation-train';prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError('Inspect existing immutable preparation')
    selections={};thresholds={};activation={};reference={};source_ids={};inventory=sweep/'artifact_inventory/frozen-excitability.json'
    for task in ('3class','4class'):
        report_path=ROOT.parent/'work/iterative_human_fit'/round_id/'excitability_probes'/task/'comparison.json';report=read(report_path)
        if report['status']!='complete' or report['binding']['proof_sha256']!=sha(proof) or report['binding']['prefixes']!=[30]:raise ValueError('Completed source-fold TRAIN screen required')
        valid=[r for r in report['cases'] if r['status']=='valid' and r['noisy_balanced_accuracy']>1/int(task[0]) and np.all(np.mean([r['by_noise'][str(n)]['recall'] for n in (.68,.74,.8,.86,.92)],axis=0)>0)]
        if not valid:raise ValueError('No informative all-class TRAIN activation candidate')
        best=max(valid,key=lambda r:(r['noisy_balanced_accuracy'],-sum(r['setting_spec'][key]!=value for key,value in (('conv1_t',10),('conv2_t',60),('conv3_t',2))),r['setting_spec']['conv3_t']))
        name=best['layer'];setting=best['setting_spec'];activation[task]={key:setting[key] for key in ('conv1_t','conv2_t')};thresholds[task]=[setting['conv3_t']]
        selections[task]=dict(setting=name,activation=setting,noisy_balanced_accuracy=best['noisy_balanced_accuracy'],source_cv_sha256=sha(report_path),preliminary_screen_not_independent_generalization=True)
        prefix='research_outputs/excitability/'+task+'/';raw_report=read(artifact(inventory,prefix+'report.json'));records=[]
        for chunk in raw_report['chunks']:
            p=artifact(inventory,prefix+chunk['array']);m=artifact(inventory,prefix+chunk['rows'])
            if sha(p)!=chunk['sha256'] or sha(m)!=chunk['rows_sha256']:raise ValueError('Published reference arrays changed')
            rows=read(m)
            with np.load(p,allow_pickle=False) as arrays:
                g=arrays[name+'_global_sum'];r=arrays[name+'_regional_sum']
                records.extend((row['source_index'],row['noise_level'],row['source_id'],g[i].tobytes(),r[i].tobytes()) for i,row in enumerate(rows))
        records.sort(key=lambda r:(r[0],r[1]));source_ids[task]=list(dict.fromkeys(r[2] for r in records));digests=[hashlib.sha256(),hashlib.sha256()]
        for row in records:digests[0].update(row[3]);digests[1].update(row[4])
        reference[task]=dict(global_sum_sha256=digests[0].hexdigest(),regional_sum_sha256=digests[1].hexdigest())
    prepared.mkdir(parents=True);write(prepared/'train_activation_selection.json',dict(schema='train_only_activation_selection_v1',selection=selections,proof_sha256=sha(proof),test_used=False,human_used=False))
    vendor,vendor_info=vendor_bundle(DEFAULT_VENDOR_ROOT);stream=io.BytesIO();files={}
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted((ROOT/'vision').glob('*.py')):
            raw=p.read_bytes();name='vision/'+p.name;archive.writestr(name,raw);files[name]=hashlib.sha256(raw).hexdigest()
        archive.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False)))
    raw=stream.getvalue();(prepared/'source.zip').write_bytes(raw);(prepared/'vendor.zip').write_bytes(vendor)
    name='frozen-activation-train';folder=prepared/name;folder.mkdir();slug='yshahir/'+name+'-'+round_id
    job=dict(parent,job=name,round_id=round_id,source_round_id=source_round,run_id=run_id,stage='research_activation_train',role='frozen_activation_train_cache',operation='activation_train_cache',
        family='Frozen original SNN / TRAIN-selected early firing thresholds / gray profile',directory=str(folder.resolve()),kernel_slug=slug,
        profiles=['gray_background'],preprocessing='gray_background',activation_settings=activation,thresholds_by_task=thresholds,thresholds=[],
        reference_kind='selected_train_activation_audit',reference_source_ids=source_ids,reference_arrays=reference,activation_selection=selections,
        activation_selection_sha256=sha(prepared/'train_activation_selection.json'),parent_activation_proof_sha256=sha(proof),
        bundle_path=str((prepared/'source.zip').resolve()),bundle_sha256=sha(prepared/'source.zip'),vendor_sha256=sha(prepared/'vendor.zip'),
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,snn_training=False,human_data_uploaded=False)
    job.pop('notebook_sha256',None)
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    body=supervised_body('train').replace('from vision.research_training import run','from vision.noisy_train_cache import run').replace("out/'learning'","out/'noisy_train'").replace("out/'learning/progress.json'","out/'noisy_train/progress.json'")
    source='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(raw).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'+SMOKE[:start]+body+SMOKE[end:];ast.parse(source)
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen SNN: full TRAIN activation confirmation\nA distinct gray-background/positive-firing-threshold branch, selected by source-grouped visual TRAIN screening only. No human or TEST training. Original convolution weights remain frozen. The preceding small audit must reproduce exactly; current Wang searches stay unchanged.'),
        nbformat.v4.new_code_cell(source)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    p=folder/'activation_train.ipynb';nbformat.write(notebook,p)
    if p.stat().st_size>950000:raise ValueError('Notebook source cap exceeded')
    job['notebook_sha256']=sha(p);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=p.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaP100',dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],
        kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_activation_train',round_id=round_id,run_id=run_id,jobs=[job],vendor_provenance=vendor_info))
    return dict(jobs=str(manifest.resolve()),state=str((ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--source-round',required=True);a=p.parse_args();print(json.dumps(build(a.round_id,a.source_round)))
