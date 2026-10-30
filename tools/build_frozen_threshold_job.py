"""Prepare one private third-account cache of original-weight firing thresholds."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from tools.build_parallel_vision_jobs import vendor_bundle,DEFAULT_VENDOR_ROOT,INPUTS,EXPECTED_CHECKPOINTS
from tools.build_research_vision_jobs import SMOKE,supervised_body
from tools.prepare_t4_vision_retry import GPU_IMAGE
from vision.threshold_sweep import sample_identity


def build(round_id):
    run_id=round_id+'-vision-thresholds';prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError(prepared)
    expected={}
    for task in ('3class','4class'):
        data,model,provenance=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        if provenance['checkpoint_sha256']!=EXPECTED_CHECKPOINTS[task]:raise ValueError('Original SNN source differs')
        expected[task]=dict(parameter_sha256=data['provenance']['parameter_sha256'],splits={})
        for split in ('train_clean','test_clean','test_noisy'):
            record=dict(sample_order_sha256=sample_identity(data['samples'][split]))
            for representation,dtype in (('global_sum',np.uint16),('regional_sum',np.uint8)):
                array=data['arrays'][representation][split];digest=hashlib.sha256()
                for row in array:digest.update(np.ascontiguousarray(row,dtype=dtype).tobytes())
                record[representation+'_sha256']=digest.hexdigest()
            expected[task]['splits'][split]=record
    vendor,vendor_provenance=vendor_bundle(DEFAULT_VENDOR_ROOT);memory=io.BytesIO();files={}
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT/'vision').glob('*.py')):
            value=path.read_bytes();name='vision/'+path.name;archive.writestr(name,value);files[name]=hashlib.sha256(value).hexdigest()
        archive.writestr('source_manifest.json',json.dumps(dict(files=files,human_data_included=False)))
    bundle=memory.getvalue();prepared.mkdir(parents=True)
    (prepared/'source.zip').write_bytes(bundle);(prepared/'vendor.zip').write_bytes(vendor)
    name='frozen-thresholds';slug='yshahir/vision-thresholds-'+round_id;directory=prepared/name;directory.mkdir()
    job=dict(job=name,account='yshahir',profile='yshahir',tasks=['3class','4class'],profiles=['v31_reference'],round_id=round_id,run_id=run_id,
        stage='research_thresholds',role='original_weight_threshold_cache',family='Frozen SNN threshold cache (no training)',
        operation='thresholds',directory=str(directory.resolve()),kernel_slug=slug,expected_version_number=1,
        expected_input_versions=INPUTS,expected_checkpoint_sha256=EXPECTED_CHECKPOINTS,
        bundle_path=str((prepared/'source.zip').resolve()),bundle_sha256=hashlib.sha256(bundle).hexdigest(),vendor_sha256=hashlib.sha256(vendor).hexdigest(),
        requested_machine_shape='NvidiaTeslaP100',gpu_required=True,wall_seconds=3600,round_account_budget_seconds=14400,
        human_data_uploaded=False,snn_training=False,preprocessing='v31_reference',thresholds=[.5,1.,2.,4.],reference_arrays=expected,
        threshold_selection=False,noisy_decoder_training=False,scientific_preflight=dict(eligible=True))
    start=SMOKE.index('    data,weights=resolve_roots()');end=SMOKE.index('\nexcept Exception as exc:',start)
    body=supervised_body('train').replace('from vision.research_training import run','from vision.threshold_sweep import run').replace("out/'learning'","out/'thresholds'").replace("out/'learning/progress.json'","out/'thresholds/progress.json'")
    execution=SMOKE[:start]+body+SMOKE[end:]
    header='JOB='+repr(job)+'\nSOURCE='+repr(base64.b64encode(bundle).decode())+'\nVENDOR='+repr(base64.b64encode(vendor).decode())+'\n'
    ast.parse(header+execution)
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Frozen SNN firing-threshold cache\nOriginal Conv1–3 and reference preprocessing. No SNN training or human-data upload. Threshold 2 must exactly reproduce the archived arrays.'),nbformat.v4.new_code_cell(header+execution)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=directory/'thresholds.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    if path.stat().st_size>950000:raise ValueError('Notebook exceeds source cap')
    write(directory/'job-spec.json',job)
    write(directory/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
        enable_gpu=True,enable_tpu=False,enable_internet=True,machine_shape='NvidiaTeslaP100',dataset_sources=[f"{p['owner']}/{n}" for n,p in INPUTS.items()],kernel_sources=[],competition_sources=[],docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    manifest=prepared/'jobs_manifest.json';write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_thresholds',run_id=run_id,round_id=round_id,jobs=[job],vendor_provenance=vendor_provenance))
    return dict(jobs=str(manifest.resolve()),state=str((ROOT.parent/'work/kaggle_parallel_vision'/run_id/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);a=p.parse_args();print(json.dumps(build(a.round_id)))
