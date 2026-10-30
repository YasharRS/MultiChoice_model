"""Prepare a private frozen layer-information audit on the third GPU account."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
import nbformat
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,artifact,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from bridge.threshold_data import load_threshold_cache
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS,EXPECTED_CHECKPOINTS
from tools.build_research_vision_jobs import SMOKE,supervised_body
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_t4_vision_retry import GPU_IMAGE


def build(round_id,source_round,sources_per_class=20):
    used,attempts=previous_costs(round_id,'yshahir')
    if used+3600>14400:raise ValueError('Third-account round budget exceeded')
    prior=ROOT/'dist/kaggle_parallel_vision'/(source_round+'-noisy-train')/'jobs_manifest.json';prior_job=read(prior)['jobs'][0]
    state_root=ROOT.parent/'work/kaggle_parallel_vision'/(source_round+'-noisy-train');proof=read(state_root/'verified/comparison.json')
    if proof['status']!='verified':raise ValueError('Audited original TRAIN sources are required')
    inventory=state_root/'artifact_inventory'/(prior_job['job']+'.json');selected={};reference={}
    for task in ('3class','4class'):
        data,model,origin=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        canonical=read(artifact(inventory,'research_outputs/noisy_train/'+task+'/source_groups.json'));lookup={r['source_id']:r for r in canonical}
        candidates=[]
        for label in range(len(data['classes'])):
            group=[(i,r) for i,r in enumerate(data['samples']['train_clean']) if r['label']==label]
            group.sort(key=lambda item:hashlib.sha256(('0|layer-audit|'+item[1]['source_id']).encode()).hexdigest())
            for index,row in group[:sources_per_class]:
                raw=lookup[row['source_id']];candidates.append(dict(source_index=index,source_id=row['source_id'],label=label,
                    source_sha256=raw['source_sha256'],mask_sha256=raw['mask_sha256']))
        if len(candidates)!=sources_per_class*len(data['classes']):raise ValueError('Incomplete balanced TRAIN sample')
        selected[task]=candidates;reference[task]={};indices=[c['source_index'] for c in candidates]
        low=load_threshold_cache(ROOT.parent/'work/kaggle_parallel_vision'/(source_round+'-vision-thresholds')/'verified/comparison.json',task,.5,'train_clean')
        for t,arrays in ((.5,low['arrays']),(2.,{n:a['train_clean'] for n,a in data['arrays'].items()})):
            for name,dtype in (('global_sum',np.uint16),('regional_sum',np.uint8)):
                reference[task][f't{t:g}_'+name]=hashlib.sha256(np.ascontiguousarray(arrays[name][indices],dtype=dtype).tobytes()).hexdigest()
    run_id=round_id+'-layers';prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError('Layer audit preparation already exists')
    vendor,vendor_info=vendor_bundle(DEFAULT_VENDOR_ROOT);files={};stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT/'vision').glob('*.py')):
            name='vision/'+path.name;raw=path.read_bytes();archive.writestr(name,raw);files[name]=hashlib.sha256(raw).hexdigest()
        archive.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False)))
    raw=stream.getvalue();prepared.mkdir(parents=True);(prepared/'source.zip').write_bytes(raw);(prepared/'vendor.zip').write_bytes(vendor)
    name='frozen-layer-audit';folder=prepared/name;folder.mkdir();slug='yshahir/'+name+'-'+round_id
    job=dict(job=name,account='yshahir',profile='yshahir',tasks=['3class','4class'],profiles=['v31_reference','gray_background'],round_id=round_id,run_id=run_id,
        source_round_id=source_round,stage='research_layer_audit',operation='layer_audit',family='Frozen SNN layer information on TRAIN; no training',
        directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions=INPUTS,expected_checkpoint_sha256=EXPECTED_CHECKPOINTS,
        bundle_path=str((prepared/'source.zip').resolve()),bundle_sha256=sha(prepared/'source.zip'),vendor_sha256=sha(prepared/'vendor.zip'),
        requested_machine_shape='NvidiaTeslaP100',gpu_required=True,wall_seconds=3600,round_account_budget_seconds=14400,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        human_data_uploaded=False,snn_training=False,no_test_training=True,training_audit=prior_job['training_audit'],selected_sources=selected,
        reference_selected_arrays=reference,source_audit_proof_sha256=sha(state_root/'verified/comparison.json'),sources_per_class=sources_per_class,
        scientific_preflight=dict(eligible=True))
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    body=supervised_body('train').replace('from vision.research_training import run','from vision.layer_audit import run').replace("out/'learning'","out/'layers'").replace("out/'learning/progress.json'","out/'layers/progress.json'")
    execution=SMOKE[:start]+body+SMOKE[end:];header='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(raw).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'
    ast.parse(header+execution)
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen layer-information diagnostic\nBalanced visual TRAIN sources only. Original weights; reference and gray-background preprocessing. Layer event summaries and full-response hashes, not behavioral fitting or SNN training.'),
        nbformat.v4.new_code_cell(header+execution)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    p=folder/'layers.ipynb';nbformat.write(notebook,p)
    if p.stat().st_size>950000:raise ValueError('Layer notebook source cap exceeded')
    job['notebook_sha256']=sha(p);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=p.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaP100',dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],
        kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_layer_audit',run_id=run_id,round_id=round_id,jobs=[job],vendor_provenance=vendor_info))
    return dict(jobs=str(manifest.resolve()),state=str((ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--source-round',required=True)
    p.add_argument('--sources-per-class',type=int,default=20);a=p.parse_args();print(json.dumps(build(a.round_id,a.source_round,a.sources_per_class)))
