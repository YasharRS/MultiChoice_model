"""Extract original TEST only after both activation mappings pass visual TRAIN CV."""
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
    parent=read(ROOT/'dist/kaggle_parallel_vision'/(round_id+'-activation-train')/'jobs_manifest.json')['jobs'][0]
    proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-activation-train')/'verified/comparison.json';train=read(proof)
    if train['status']!='verified':raise ValueError('Full validated TRAIN cache required')
    oldroot=ROOT.parent/'work/kaggle_parallel_vision'/(source_round+'-vision-thresholds');oldproof=read(oldroot/'verified/comparison.json')
    if oldproof['status']!='verified':raise ValueError('Original TEST image provenance proof required')
    inv=oldroot/'artifact_inventory/frozen-thresholds.json';prefix='research_outputs/thresholds/';oldreport=read(artifact(inv,prefix+'threshold_manifest.json'));expected={};locked={}
    for task in ('3class','4class'):
        path=ROOT.parent/'work/iterative_human_fit'/round_id/'activation_connectors'/task/'comparison.json';cv=read(path);selected=cv['selected']
        if cv['status']!='complete' or cv['test_data_used_for_selection'] or cv['human_data_used'] or not selected or not selected['eligible_visual_train_gate'] or cv['binding']['proof_sha256']!=sha(proof):raise ValueError('Both converged TRAIN-only maps must be locked before TEST')
        model=Path(selected['model_path']);meta=read(model.with_suffix('.json'));provenance=meta['fit_manifest']['provenance']
        if sha(model)!=selected['model_sha256'] or sha(model.with_suffix('.json'))!=selected['metadata_sha256'] or meta['npz_sha256']!=sha(model):raise ValueError('Selected mapping changed')
        if meta['classes']!=train['tasks'][task]['classes'] or provenance['checkpoint_sha256']!=parent['expected_checkpoint_sha256'][task] or provenance['profile']!='gray_background' or provenance['activation_settings']!=parent['activation_settings'][task] or provenance['threshold']!=parent['thresholds_by_task'][task][0]:raise ValueError('Selected activation mapping/configuration differs')
        locked[task]=dict(model_path=str(model.resolve()),model_sha256=sha(model),metadata_sha256=sha(model.with_suffix('.json')),cv_report_sha256=sha(path),training_proof_sha256=sha(proof))
        expected[task]={}
        for split in ('test_clean','test_noisy'):
            name=task+'/'+split+'/input_diagnostics.json';p=artifact(inv,prefix+name)
            if sha(p)!=oldreport['files'][name]['sha256']:raise ValueError('Original TEST image hashes changed')
            images=read(p)['image_sha256'];spec=oldreport['tasks'][task]['splits'][split]
            if len(images)!=spec['n']:raise ValueError('Original TEST image coverage differs')
            expected[task][split]=dict(n=spec['n'],sample_order_sha256=spec['sample_order_sha256'],image_sha256=images)
    used,attempts=previous_costs(round_id,'yshahir')
    if used+3600>14400:raise ValueError('Third-account four-hour round budget exceeded')
    run_id=round_id+'-activation-test';prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError('Inspect existing immutable TEST preparation')
    prepared.mkdir(parents=True);vendor,vendor_info=vendor_bundle(DEFAULT_VENDOR_ROOT);files={};stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted((ROOT/'vision').glob('*.py')):
            value=p.read_bytes();name='vision/'+p.name;archive.writestr(name,value);files[name]=hashlib.sha256(value).hexdigest()
        archive.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False)))
    raw=stream.getvalue();(prepared/'source.zip').write_bytes(raw);(prepared/'vendor.zip').write_bytes(vendor);name='frozen-activation-test';folder=prepared/name;folder.mkdir();slug='yshahir/'+name+'-'+round_id
    job=dict(parent,job=name,run_id=run_id,stage='research_activation_test',operation='activation_test_cache',family='Frozen activation / original clean+noisy TEST features; no fitting',
        directory=str(folder.resolve()),kernel_slug=slug,bundle_path=str((prepared/'source.zip').resolve()),bundle_sha256=sha(prepared/'source.zip'),vendor_sha256=sha(prepared/'vendor.zip'),
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,expected_test=expected,locked_train_models=locked,
        cache_expected_rows={task:sum(s['n'] for s in values.values()) for task,values in expected.items()},cache_progress_phase='activation_test_extraction',cache_kind='activation_test_feature_cache_v1',
        source_train_proof_sha256=sha(proof),source_test_proof_sha256=sha(oldroot/'verified/comparison.json'),test_used_for_selection=False)
    job.pop('notebook_sha256',None)
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    body=supervised_body('train').replace('from vision.research_training import run','from vision.activation_test_cache import run').replace("out/'learning'","out/'test_activation'").replace("out/'learning/progress.json'","out/'test_activation/progress.json'")
    source='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(raw).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'+SMOKE[:start]+body+SMOKE[end:];ast.parse(source)
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen activation TEST features\nBoth visual TRAIN source-CV mappings are already locked. Original TEST image hashes/order must match the historical extraction. Original convolution weights stay frozen. This worker extracts features only; no human fitting, parameter selection or classifier fitting.'),
        nbformat.v4.new_code_cell(source)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    p=folder/'activation_test.ipynb';nbformat.write(notebook,p)
    if p.stat().st_size>950000:raise ValueError('Notebook source cap exceeded')
    job['notebook_sha256']=sha(p);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=p.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaP100',dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_activation_test',run_id=run_id,round_id=round_id,jobs=[job],vendor_provenance=vendor_info))
    return dict(jobs=str(manifest.resolve()),state=str((ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--source-round',required=True);a=p.parse_args();print(json.dumps(build(a.round_id,a.source_round)))
