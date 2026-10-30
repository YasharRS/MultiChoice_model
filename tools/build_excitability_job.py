"""Prepare bounded, fixed-weight activation-threshold screening on visual TRAIN."""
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


def build(round_id):
    parent=ROOT/'dist/kaggle_parallel_vision'/(round_id+'-layers')/'jobs_manifest.json';layer_job=read(parent)['jobs'][0]
    layer_root=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-layers');proof=read(layer_root/'verified/comparison.json')
    if proof['status']!='verified':raise ValueError('A verified layer audit is required before threshold screening')
    used,attempts=previous_costs(round_id,'yshahir')
    if used+3600>14400:raise ValueError('Third-account round budget exceeded')
    inventory=layer_root/'artifact_inventory'/(layer_job['job']+'.json');reference={}
    for task in layer_job['tasks']:
        prefix='research_outputs/layers/'+task+'/';report=read(artifact(inventory,prefix+'report.json'));digest={}
        for t,name in ((.5,'l3low'),(2.,'l3')):
            for kind in ('global_sum','regional_sum'):digest[f't{t:g}_'+kind]=hashlib.sha256()
        for chunk in report['profiles']['gray_background']['chunks']:
            path=artifact(inventory,prefix+'gray_background/'+chunk['array'])
            if sha(path)!=chunk['sha256']:raise ValueError('Parent layer chunk changed')
            with np.load(path,allow_pickle=False) as a:
                for t,name in ((.5,'l3low'),(2.,'l3')):
                    for kind,dtype in (('global_sum',np.uint16),('regional_sum',np.uint8)):
                        digest[f't{t:g}_'+kind].update(np.ascontiguousarray(a[name+'_'+kind],dtype=dtype).tobytes())
        reference[task]={key:h.hexdigest() for key,h in digest.items()}
    run_id=round_id+'-excitability';prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError('Threshold preparation already exists')
    vendor,vendor_info=vendor_bundle(DEFAULT_VENDOR_ROOT);files={};stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted((ROOT/'vision').glob('*.py')):
            raw=p.read_bytes();name='vision/'+p.name;archive.writestr(name,raw);files[name]=hashlib.sha256(raw).hexdigest()
        archive.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False)))
    raw=stream.getvalue();prepared.mkdir(parents=True);(prepared/'source.zip').write_bytes(raw);(prepared/'vendor.zip').write_bytes(vendor)
    name='frozen-excitability';folder=prepared/name;folder.mkdir();slug='yshahir/'+name+'-'+round_id
    job=dict(layer_job,job=name,run_id=run_id,stage='research_excitability',operation='excitability',family='Frozen SNN: 24 activation settings/task on TRAIN',
        profiles=['gray_background'],directory=str(folder.resolve()),kernel_slug=slug,bundle_path=str((prepared/'source.zip').resolve()),
        bundle_sha256=sha(prepared/'source.zip'),vendor_sha256=sha(prepared/'vendor.zip'),prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        threshold_grid=dict(conv1=[5,10],conv2=[5,15,60],conv3=[.5,2,10,30]),default_gray_arrays=reference,
        parent_layer_proof_sha256=sha(layer_root/'verified/comparison.json'),snn_training=False,human_data_uploaded=False)
    job.pop('notebook_sha256',None);job.pop('reference_selected_arrays',None)
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    body=supervised_body('train').replace('from vision.research_training import run','from vision.excitability import run').replace("out/'learning'","out/'excitability'").replace("out/'learning/progress.json'","out/'excitability/progress.json'")
    source='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(raw).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'+SMOKE[:start]+body+SMOKE[end:]
    ast.parse(source);notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen SNN excitability\nGray padding removes the synthetic frame. Positive activation thresholds are varied on disjoint visual TRAIN sources; all convolution weights remain original. No artificial spikes or human/TEST training. Existing gray-profile defaults must reproduce the archived audit.'),
        nbformat.v4.new_code_cell(source)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    p=folder/'excitability.ipynb';nbformat.write(notebook,p)
    if p.stat().st_size>950000:raise ValueError('Notebook source cap exceeded')
    job['notebook_sha256']=sha(p);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=p.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaP100',dataset_sources=[f"{v['owner']}/{n}" for n,v in INPUTS.items()],
        kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_excitability',run_id=run_id,round_id=round_id,jobs=[job],vendor_provenance=vendor_info))
    return dict(jobs=str(manifest.resolve()),state=str((ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);a=p.parse_args();print(json.dumps(build(a.round_id)))
