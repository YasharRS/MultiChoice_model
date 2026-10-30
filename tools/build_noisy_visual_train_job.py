"""Prepare a private multi-GPU frozen-SNN noisy VISUAL TRAIN cache."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS,EXPECTED_CHECKPOINTS
from tools.build_research_vision_jobs import SMOKE,supervised_body
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_t4_vision_retry import GPU_IMAGE


def build(round_id,audit):
    audit=Path(audit);training=read(audit)
    if training['human_data_read'] or training['test_images_used_for_training']:raise ValueError('Source audit scope differs')
    used,attempts=previous_costs(round_id,'yshahir')
    if used+3600>14400:raise ValueError('Third-account round budget would be exceeded')
    original=read(ROOT/'dist/kaggle_parallel_vision'/(round_id+'-vision-thresholds')/'frozen-thresholds/job-spec.json')
    run_id=round_id+'-noisy-train';prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError(prepared)
    vendor,vendor_provenance=vendor_bundle(DEFAULT_VENDOR_ROOT);memory=io.BytesIO();files={}
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT/'vision').glob('*.py')):
            name='vision/'+path.name;value=path.read_bytes();archive.writestr(name,value);files[name]=hashlib.sha256(value).hexdigest()
        archive.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False)))
    prepared.mkdir(parents=True);bundle=memory.getvalue();(prepared/'source.zip').write_bytes(bundle);(prepared/'vendor.zip').write_bytes(vendor)
    name='frozen-noisy-train';directory=prepared/name;directory.mkdir();slug='yshahir/'+name+'-'+round_id
    reference={task:original['reference_arrays'][task]['splits']['train_clean'] for task in ('3class','4class')}
    job=dict(job=name,account='yshahir',profile='yshahir',tasks=['3class','4class'],profiles=['v31_reference'],round_id=round_id,run_id=run_id,
        stage='research_noisy_train',role='frozen_noisy_train_cache',operation='noisy_train_cache',family='Frozen SNN noisy TRAIN cache; up to two GPUs',
        directory=str(directory.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions=INPUTS,expected_checkpoint_sha256=EXPECTED_CHECKPOINTS,
        bundle_path=str((prepared/'source.zip').resolve()),bundle_sha256=hashlib.sha256(bundle).hexdigest(),vendor_sha256=hashlib.sha256(vendor).hexdigest(),
        requested_machine_shape='NvidiaTeslaP100',gpu_required=True,wall_seconds=3600,round_account_budget_seconds=14400,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        human_data_uploaded=False,snn_training=False,preprocessing='v31_reference',thresholds=[.5,2.],training_audit=training,training_audit_sha256=sha(audit),
        reference_arrays=reference,source_grouped_validation_required=True,scientific_preflight=dict(eligible=True),no_test_training=True)
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    body=supervised_body('train').replace('from vision.research_training import run','from vision.noisy_train_cache import run').replace("out/'learning'","out/'noisy_train'").replace("out/'learning/progress.json'","out/'noisy_train/progress.json'")
    execution=SMOKE[:start]+body+SMOKE[end:]
    header='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(bundle).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'
    ast.parse(header+execution)
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen SNN: noisy visual TRAIN\nNo human rows or visual TEST images enter the cache. Both original SNN checkpoints stay frozen. Separate processes use two GPUs when available; a single GPU processes tasks sequentially.'),nbformat.v4.new_code_cell(header+execution)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=directory/'noisy_train.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    if path.stat().st_size>950000:raise ValueError('Notebook exceeds source cap')
    write(directory/'job-spec.json',job)
    write(directory/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaP100',dataset_sources=[f"{p['owner']}/{n}" for n,p in INPUTS.items()],kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_noisy_train',run_id=run_id,round_id=round_id,jobs=[job],vendor_provenance=vendor_provenance))
    return dict(jobs=str(manifest.resolve()),state=str((ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--audit',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.round_id,a.audit)))
